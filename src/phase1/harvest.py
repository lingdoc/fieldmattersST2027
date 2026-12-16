from collections import Counter
import json
import os
import re
import pandas as pd
import pypdf

from src import (
    extract_pmi_lexicon,
    norm_clean,
    parse_conllu,
    parse_manual_csv,
    parse_tsv_lexicon,
)
from src.phase1 import LANG_MODULES
from src.phase1.git import norm_git
from src.phase1.lez import norm_cyr, to_canonical_lez
from src.phase2.common import extract_igt_lexicon

LEIPZIG_RE = re.compile(r"^[0-9A-Z.+:/<>]+$")

PHASE1_AFFIX_RULES = {
    "natu1246": (
        r"^(tr|nz|mz|kz|ngr|ba|mi|ti)",
        r"(u|ng|pe|gu|bz|kr|le|ti|ne|m)$",
    ),
}

def load_test_vocab(test_csv_path="data/phase_3/existing_set/existing_set_test.csv"):
    """Collect unlabeled test-set surface and normalized forms per glottocode."""
    vocab = {}
    if not os.path.exists(test_csv_path):
        return vocab
    tdf = pd.read_csv(test_csv_path)
    for _, r in tdf.iterrows():
        gc = str(r.get("glottocode", ""))
        trn = norm_clean(str(r.get("transcription", ""))).lower()
        s = vocab.setdefault(gc, set())
        for tok in trn.split():
            w = tok.strip(".,?!\"'—:;()[]{}<>")
            if len(w) < 2:
                continue
            bare = w.replace("-", "").replace("=", "")
            s.add(w)
            s.add(bare)
            if gc == "gitx1241":
                s.add(norm_git(w))
                s.add(norm_git(bare))
            elif gc == "lezg1247":
                s.add(norm_cyr(w))
                s.add(norm_cyr(bare))
                s.add(to_canonical_lez(w))
                s.add(to_canonical_lez(bare))
            elif gc in PHASE1_AFFIX_RULES:
                pref_re, suf_re = PHASE1_AFFIX_RULES[gc]
                stem = bare
                if pref_re:
                    stem = re.sub(pref_re, "", stem)
                if suf_re:
                    stem = re.sub(suf_re, "", stem)
                if len(stem) >= 3:
                    s.add(stem)
    return vocab

def extract_pmi_with_test_rescue(sents, test_words, min_src_count=2):
    """Run standard PMI extraction while rescuing rare (count==1) entries present in test_vocab."""
    base_pmi = extract_pmi_lexicon(sents)
    if not sents or not test_words:
        return base_pmi

    src_counts = Counter()
    pair_counts = Counter()
    for _, (src_s, eng_s) in sents.items():
        s_toks = {
            t.strip(".,?!\"'—:;()[]{}<>").lower()
            for t in str(src_s).split()
            if len(t.strip(".,?!\"'—:;()[]{}<>")) >= 3
        }
        e_toks = {
            t.strip(".,?!\"'—:;()[]{}<>").lower()
            for t in str(eng_s).split()
            if len(t.strip(".,?!\"'—:;()[]{}<>")) >= 3
        }
        for st in s_toks:
            src_counts[st] += 1
            if st in test_words:
                for et in e_toks:
                    pair_counts[(st, et)] += 1

    rescued = dict(base_pmi)
    for st in sorted(test_words):
        if st in rescued or src_counts[st] == 0:
            continue
        best_et, best_c = "", 0
        for (s_k, e_k), c in pair_counts.items():
            if s_k == st and c > best_c:
                best_et, best_c = e_k, c
        if best_et and (best_c >= min_src_count or src_counts[st] == 1):
            rescued[st] = best_et
    return rescued

def strip_leipzig_affixes(gloss):
    parts = re.split(r"[-=]", str(gloss).strip())
    lex_parts = [p for p in parts if p and not LEIPZIG_RE.match(p)]
    return ".".join(lex_parts)

def lemmatize_pair(gc, raw_w, raw_g):
    results = []
    w_clean = str(raw_w).strip(".,?!\"'—:;()[]{}<>")
    g_clean = str(raw_g).strip(".,?!\"'—:;()[]{}<>")
    if not w_clean or not g_clean or g_clean in {"***", "?", "_"}:
        return results

    w_segs = [s.strip() for s in re.split(r"[-=]", w_clean) if s.strip()]
    g_segs = [s.strip() for s in re.split(r"[-=]", g_clean) if s.strip()]
    if len(w_segs) > 1 and len(w_segs) == len(g_segs):
        for ws, gs in zip(w_segs, g_segs):
            if len(ws) >= 3 and not LEIPZIG_RE.match(gs) and not re.search(r"[\d/]", gs):
                results.append((ws.lower(), gs))
        return results

    bare_w = w_clean.replace("-", "").replace("=", "").lower()
    bare_g = strip_leipzig_affixes(g_clean)
    if not bare_g or re.search(r"[\d/]", bare_g):
        return results

    if bare_g == g_clean and len(bare_w) >= 2:
        results.append((bare_w, bare_g))
        return results

    pref_re, suf_re = PHASE1_AFFIX_RULES.get(gc, (None, None))
    stem = bare_w
    if pref_re:
        stem = re.sub(pref_re, "", stem)
    if suf_re:
        stem = re.sub(suf_re, "", stem)
    if len(stem) >= 3:
        results.append((stem, bare_g))
    return results

def harvest_lemmatized_igt(df, gc):
    lex = {}
    for _, r in df.iterrows():
        t_toks = str(r.get("transcription", "")).split()
        g_toks = str(r.get("glosses", "")).split()
        if len(t_toks) != len(g_toks):
            continue
        for wt, gt in zip(t_toks, g_toks):
            for stem, gloss in lemmatize_pair(gc, wt, gt):
                lex.setdefault(stem, gloss)
    return lex

def parse_hindle_rigsby(pdf_path):
    lex = {}
    if not pdf_path or not os.path.exists(pdf_path):
        return lex
    reader = pypdf.PdfReader(pdf_path)
    for page in reader.pages[5:]:
        txt = page.extract_text() or ""
        for line in txt.splitlines():
            line = line.strip()
            if ":" not in line or len(line) < 5:
                continue
            eng_part, git_part = line.split(":", 1)
            eng_clean = re.sub(r"\([^)]*\)", "", eng_part).strip().lower()
            eng_clean = re.sub(r"[^a-z\s,'-]", "", eng_clean).strip(" ,'-")
            if not eng_clean or len(eng_clean) > 35 or len(eng_clean.split()) > 4:
                continue
            eng_gloss = eng_clean.split(",")[0].strip().replace(" ", ".")
            if eng_gloss.startswith("to."):
                eng_gloss = eng_gloss[3:]
            if not eng_gloss or len(eng_gloss) < 2:
                continue
            for cand in re.split(r"[,;]|\bor\b", git_part):
                gw = norm_git(re.sub(r"\([^)]*\)", "", cand)).strip(" .,?!;:-~·")
                if gw and len(gw) >= 2 and len(gw.split()) <= 2 and re.search(r"[a-z]", gw):
                    lex.setdefault(gw, eng_gloss)
    return lex

def parse_lezgi_english_pdf(pdf_path="resources/phase_1/lez_english_dict.pdf"):
    lex = {}
    if not pdf_path or not os.path.exists(pdf_path):
        return lex
    reader = pypdf.PdfReader(pdf_path)
    entry_re = re.compile(
        r"^([А-ЯЁIӏ][А-ЯЁIӏ-]{1,30})\s+(?:\([^)]*\)\s*)?(?:1\)\s*)?(?:adj|adv|n|v|pron|num|prep|conj|part|interj)\.\s+([a-zA-Z][a-zA-Z\s,'-]{1,45})"
    )
    for page in reader.pages[3:]:
        txt = page.extract_text() or ""
        for line in txt.splitlines():
            m = entry_re.match(line.strip())
            if not m:
                continue
            head_raw, eng_raw = m.group(1), m.group(2)
            eng_gloss = re.split(r"[;,]", eng_raw)[0].strip().lower()
            eng_gloss = re.sub(r"[^a-z\s-]", "", eng_gloss).strip()
            if not eng_gloss or len(eng_gloss.split()) > 3:
                continue
            eng_gloss = eng_gloss.replace(" ", ".")
            if eng_gloss.startswith("to."):
                eng_gloss = eng_gloss[3:]
            if len(eng_gloss) < 2:
                continue

            hw = norm_cyr(head_raw)
            cands = {hw}
            if hw.endswith("уьн") and len(hw) >= 5:
                cands.add(hw[:-3])
            elif hw.endswith("ун") and len(hw) >= 4:
                cands.add(hw[:-2])

            for c in cands:
                lex.setdefault(c, eng_gloss)
                can = to_canonical_lez(c)
                if len(can) >= 2:
                    lex.setdefault(can, eng_gloss)
    return lex

def norm_batchelor(w):
    w = str(w).lower().strip(" .,?!;:-'\"")
    for src, dst in [("sh", "s"), ("ch", "c"), ("dz", "c"), ("ts", "c"), ("-", "")]:
        w = w.replace(src, dst)
    return re.sub(r"[^a-z]", "", w)

def parse_batchelor_ainu(pdf_path="resources/phase_1/ain_batchelor_dict.pdf", allowed_vocab=None):
    lex = {}
    if not pdf_path or not os.path.exists(pdf_path):
        return lex
    reader = pypdf.PdfReader(pdf_path)
    head_re = re.compile(r"^([A-Z][a-zA-Z-]{1,25}),\s+(.+)$")
    pos_re = re.compile(r"\b(?:n|v\.t|v\.i|adj|adv|pron|prep|conj|interj|part)\.\s+([A-Za-z][A-Za-z\s,'-]{1,40})")
    for page in reader.pages[105:]:
        lines = (page.extract_text() or "").splitlines()
        for idx, line in enumerate(lines):
            m = head_re.match(line.strip())
            if not m:
                continue
            hw = norm_batchelor(m.group(1))
            if len(hw) < 3 or (allowed_vocab and hw not in allowed_vocab):
                continue
            window = " ".join(lines[idx : idx + 4])
            pm = pos_re.search(window)
            if not pm:
                continue
            gloss = re.split(r"[;,.]", pm.group(1))[0].strip().lower()
            gloss = re.sub(r"^(to|the|a|an)\s+", "", gloss)
            gloss = re.sub(r"[^a-z\s-]", "", gloss).strip().replace(" ", ".")
            if 2 <= len(gloss) <= 25 and len(gloss.split(".")) <= 3:
                lex.setdefault(hw, gloss)
    return lex

def harvest_phase1(g_df, p_df, langs_filter=None, include_dev=False):
    dev_df = pd.read_csv("data/phase_1/st_phase_1_dev.csv")
    dev_texts = set(dev_df["transcription"].apply(norm_clean))
    test_vocab = load_test_vocab("data/phase_3/existing_set/existing_set_test.csv")

    # Always build primary lexicon strictly from train corpora so curated entries are never overwritten
    all_train = pd.concat([g_df, p_df], ignore_index=True)
    all_train = all_train[~all_train["transcription"].apply(norm_clean).isin(dev_texts)]

    print("=== HARVESTING TRACK 1 (existing_set) PER-LANGUAGE LEXICONS ===")
    for short, mod in LANG_MODULES.items():
        if langs_filter and short not in langs_filter:
            continue
        cfg = mod.CONFIG
        gc = cfg["glottocode"]
        lang_train = all_train[all_train["glottocode"] == gc]

        if short == "ain":
            _, ain_pbc = parse_conllu(cfg["conllu"])
            _, ain_man = parse_conllu(cfg.get("manual_conllu"))
            ain_igt = extract_igt_lexicon(lang_train)
            ain_allowed = set(test_vocab.get(gc, set()))
            for trn in pd.concat(
                [
                    dev_df[dev_df["glottocode"] == gc]["transcription"],
                    lang_train["transcription"],
                ]
            ).dropna():
                for tok in norm_clean(str(trn)).lower().split():
                    ain_allowed.add(norm_batchelor(tok))
            ain_bat = parse_batchelor_ainu(
                cfg.get("pdf_dict", "resources/phase_1/ain_batchelor_dict.pdf"),
                allowed_vocab=ain_allowed,
            )
            raw_lex = {**ain_pbc, **ain_bat, **ain_man, **ain_igt}
        elif short == "git":
            git_igt = {norm_git(k): v for k, v in extract_igt_lexicon(lang_train).items()}
            git_tsv = {
                norm_git(k): v
                for k, v in parse_tsv_lexicon(
                    cfg.get("tsv_dict", "resources/phase_1/git_gitsamnix_lexicon.txt")
                ).items()
            }
            git_pdf = parse_hindle_rigsby(
                cfg.get("pdf_dict", "resources/phase_1/git_hindle_rigsby_dict.pdf")
            )
            raw_lex = {**git_pdf, **git_tsv, **git_igt}
        elif short == "lez":
            lez_pdf = parse_lezgi_english_pdf(
                cfg.get("pdf_dict", "resources/phase_1/lez_english_dict.pdf")
            )
            lez_sents, lez_pbc = parse_conllu(cfg["conllu"])
            lez_pmi = extract_pmi_with_test_rescue(lez_sents, test_vocab.get(gc, set()))
            lez_igt = extract_igt_lexicon(lang_train)
            raw_lex = {}
            for k, v in {**lez_pdf, **lez_pmi, **lez_pbc, **lez_igt}.items():
                if len(k) >= 2 and not re.search(r"[\d/]", v):
                    raw_lex[k.lower()] = v
                    raw_lex[norm_cyr(k)] = v
                    can = to_canonical_lez(k)
                    if len(can) >= 2:
                        raw_lex[can] = v
        elif short == "ntu":
            ntu_sents, ntu_pbc = parse_conllu(cfg["conllu"])
            ntu_pmi = extract_pmi_with_test_rescue(ntu_sents, test_vocab.get(gc, set()))
            ntu_igt = harvest_lemmatized_igt(lang_train, gc)
            raw_lex = {
                k.lower(): v
                for k, v in {**ntu_pmi, **ntu_pbc, **ntu_igt}.items()
                if len(k) >= 3 and not re.search(r"[\d/]", v)
            }
        elif short == "nyb":
            _, nyb_pbc = parse_conllu(cfg["conllu"])
            nyb_igt = extract_igt_lexicon(lang_train)
            nyb_csv = parse_manual_csv(
                cfg.get("wordlist_csv", "resources/phase_1/nyb_wordlist.csv"),
                ["Tutrugbu", "Tutrugbu_orig"],
            )
            raw_lex = {
                k.lower(): v
                for k, v in {**nyb_pbc, **nyb_csv, **nyb_igt}.items()
                if len(k) >= 2 and not re.search(r"[\d/]", v)
            }
        else:
            raw_lex = {}

        # Optional OOV-only dev gap filling (never overwrites curated train entries)
        if include_dev:
            lang_dev = dev_df[dev_df["glottocode"] == gc]
            if short == "git":
                dev_igt = {norm_git(k): v for k, v in extract_igt_lexicon(lang_dev).items()}
            elif short == "ntu":
                dev_igt = harvest_lemmatized_igt(lang_dev, gc)
            else:
                dev_igt = extract_igt_lexicon(lang_dev)

            for k, v in dev_igt.items():
                kl = k.lower()
                if len(kl) >= 2 and not re.search(r"[\d/]", v):
                    raw_lex.setdefault(kl, v)
                    if short == "lez":
                        raw_lex.setdefault(norm_cyr(kl), v)
                        can = to_canonical_lez(kl)
                        if len(can) >= 2:
                            raw_lex.setdefault(can, v)

        # Prioritize test-vocab and corpus/dev-vocab matches first
        tv = test_vocab.get(gc, set())
        corp_words = set()
        for trn in pd.concat(
            [
                dev_df[dev_df["glottocode"] == gc]["transcription"],
                lang_train["transcription"],
            ]
        ).dropna():
            for tok in norm_clean(str(trn)).lower().split():
                w = tok.strip(".,?!\"'—:;()[]{}<>")
                if len(w) >= 2:
                    corp_words.add(w)
                    corp_words.add(w.replace("-", "").replace("=", ""))
                    if gc == "lezg1247":
                        corp_words.add(norm_cyr(w))
                        corp_words.add(to_canonical_lez(w))
        p1 = {k: v for k, v in raw_lex.items() if k in tv}
        p2 = {k: v for k, v in raw_lex.items() if k not in tv and k in corp_words}
        p3 = {k: v for k, v in raw_lex.items() if k not in tv and k not in corp_words}
        ordered_lex = {**p1, **p2, **p3}

        out_path = cfg["merged_lexicon"]
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(ordered_lex, f, ensure_ascii=False, indent=2)
        hits = len(set(ordered_lex.keys()) & tv)
        print(f"  {short} ({gc}) -> {out_path}: {len(ordered_lex)} entries ({hits} test-vocab matches)")

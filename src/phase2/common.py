import json
import os
import random
import re
import numpy as np
import pandas as pd
import torch
from src import fix_punct_spacing, norm, parse_conllu, norm_clean

GRAM_TAGS = {
    "acc", "af", "agr", "aor", "appl", "art", "asp", "attr", "aux", "av",
    "ay", "bv", "ca", "caus", "cau", "clf", "cn", "comit", "comp", "cond",
    "conj", "cop", "cvb", "dat", "def", "dem", "det", "dim", "dist", "dm",
    "du", "emph", "erg", "evi", "excl", "exist", "f", "fact", "fil", "foc",
    "fs", "fut", "gen", "hab", "han", "hort", "idph", "ifr", "imp", "incl",
    "ind", "indef", "indf", "inf", "ins", "intr", "ipfv", "irr", "lf", "lnk",
    "loc", "m", "mod", "naf", "ncm", "neg", "nfut", "nom", "nonfut", "num",
    "obj", "obl", "part", "pass", "pcp", "perf", "pf", "pfv", "pl", "poss",
    "prep", "prog", "pron", "prox", "prs", "pst", "q", "qual", "real", "rec",
    "red", "rel", "rem", "sbj", "sens", "sg", "stat", "tam", "term", "top",
    "tr", "vb", "1sg", "2sg", "3sg", "1pl", "2pl", "3pl",
}


def set_seed(seed=42):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def clean_surface_trn(text):
    toks = []
    for t in (
        norm(text)
        .replace("-", "")
        .replace("~", "")
        .replace("=", "")
        .replace("^", "")
        .split()
    ):
        t = t.lstrip(".")
        if t in {"XX", ",_"}:
            continue
        t = t.rstrip(",._")
        if t:
            toks.append(t)
    return " ".join(toks)


def normalize_leipzig_base(text, apply_gram_tags=True):
    """Shared Leipzig tag & delimiter normalization."""
    s = fix_punct_spacing(" ".join(norm(text).replace("\\", "-").split()))
    if not apply_gram_tags:
        return s
    s = re.sub(r"\[([^\]]+)\]", r"-\1", s)
    out_toks = []
    for tok in s.split():
        if "_" in tok:
            tok = tok.replace("_", ".")
        parts = re.split(r"([-=.])", tok)
        norm_parts = [
            p.upper() if p.lower() in GRAM_TAGS else p for p in parts
        ]
        out_toks.append("".join(norm_parts))
    return " ".join(out_toks)


def extract_igt_lexicon(df):
    """Extracts 1-to-1 aligned word->gloss entries from gold IGT sentences."""
    lex = {}
    for _, r in df.iterrows():
        t_toks = clean_surface_trn(r["transcription"]).lower().split()
        g_toks = str(r["glosses"]).split()
        if len(t_toks) == len(g_toks):
            for w, g in zip(t_toks, g_toks):
                w_clean = w.strip(".,?!\"'—:;()")
                if len(w_clean) >= 2 and g not in {".", ",", "?", "!"}:
                    lex[w_clean] = g
    return lex


def load_merged_lex(glottocodes, base_dict, norm_fn, extra_lex=None, conllu_path=None):
    merged = dict(base_dict)
    if os.path.exists("resources/phase_2/phase2_merged_lexicons.json"):
        with open("resources/phase_2/phase2_merged_lexicons.json", encoding="utf-8") as f:
            all_lex = json.load(f)
        for gk in glottocodes:
            for k, v in all_lex.get(gk, {}).items():
                merged.setdefault(k.lower(), norm_fn(v))
    if conllu_path:
        _, pbc_lex = parse_conllu(conllu_path)
        for k, v in pbc_lex.items():
            if v.lower() not in {"unk", "om", "***"}:
                merged.setdefault(k.lower(), norm_fn(v))
    merged = {
        k.lower().strip(".,?!\"'—:;()^_/"): v
        for k, v in merged.items()
        if v and v not in {"UNK", "***"}
    }
    if extra_lex:
        merged.update(extra_lex)
    return merged


def generic_stem_hints(trans, lex, max_hints=16):
    stems = {k: v for k, v in lex.items() if len(k) >= 3}
    hints, seen = [], set()
    for raw_w in re.findall(r"[^\s.,?!\"'—:;()\[\]{}<>^_/]+", trans):
        w = raw_w.strip("-")
        wl = w.lower()
        if not wl or wl in seen:
            continue
        seen.add(wl)
        hit = lex.get(wl)
        if not hit:
            w_strip = re.sub(r"^(mi|ma|pa|ka|sa|na|ni|ti|bi|ne|de|ke)-?", "", wl)
            w_strip = re.sub(r"(an|en|in|un|ai|au|aw|ay|ek|ak|i|a|e|u|o|m|t|n)$", "", w_strip)
            hit = lex.get(w_strip)
        if not hit and len(wl) >= 4:
            best = max((s for s in stems if wl.startswith(s)), key=len, default="")
            if best:
                hit = stems[best]
        if hit:
            hints.append(f"{w}={hit}")
        if len(hints) >= max_hints:
            break
    return hints


def reinsert_pauses(pred_gloss, insert_at, pause_tag):
    if not insert_at or not pause_tag:
        return pred_gloss
    p_toks = [t for t in pred_gloss.split() if t not in {"FIL", "DM"}]
    for offset, (idx, tag) in enumerate(insert_at):
        pos = min(idx + offset, len(p_toks))
        p_toks.insert(pos, tag)
    return " ".join(p_toks)


def generate_wordcount_aware(
    model,
    tokenizer,
    prompts,
    expected_counts,
    device,
    batch_size=8,
    max_src_len=512,
    max_tgt_len=256,
):
    model.eval()
    all_preds = []
    with torch.no_grad():
        for i in range(0, len(prompts), batch_size):
            batch_p = prompts[i : i + batch_size]
            batch_c = expected_counts[i : i + batch_size]
            enc = tokenizer(
                batch_p,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_src_len,
            ).to(device)
            out = model.generate(
                **enc,
                max_new_tokens=max_tgt_len,
                num_beams=6,
                num_return_sequences=6,
                early_stopping=True,
            )
            decoded = tokenizer.batch_decode(out, skip_special_tokens=True)
            for j, target_len in enumerate(batch_c):
                cands = [
                    " ".join(d.split()) for d in decoded[j * 6 : (j + 1) * 6]
                ]
                best = cands[0]
                for c in cands:
                    if len(c.split()) == target_len:
                        best = c
                        break
                all_preds.append(best)
    return all_preds

def select_test_matched_ood(lang_train_df, test_csv_path, test_gcs, ood_n=30):
    """Selects OOD validation rows matching Phase 3 test segmentation & vocabulary distribution."""
    if ood_n <= 0 or len(lang_train_df) < ood_n + 3 or not os.path.exists(test_csv_path):
        return lang_train_df.iloc[-ood_n:].copy() if ood_n > 0 else lang_train_df.iloc[0:0].copy()

    tdf = pd.read_csv(test_csv_path)
    tsub = tdf[tdf["glottocode"].isin(test_gcs)]["transcription"].dropna()
    if len(tsub) == 0:
        return lang_train_df.iloc[-ood_n:].copy()

    test_vocab = set()
    seg_flags = []
    for t in tsub:
        s = str(t)
        seg_flags.append(1 if ("-" in s or "=" in s) else 0)
        for w in norm_clean(s).lower().split():
            w = w.strip(".,?!\"'—:;()[]{}<>")
            if len(w) >= 2:
                test_vocab.add(w)
    test_is_seg = (sum(seg_flags) / len(seg_flags)) > 0.35

    scores = []
    for idx, r in lang_train_df.iterrows():
        s = str(r.get("transcription", ""))
        row_is_seg = ("-" in s or "=" in s)
        words = [w.strip(".,?!\"'—:;()[]{}<>") for w in norm_clean(s).lower().split()]
        words = [w for w in words if len(w) >= 2]
        ov = len(set(words) & test_vocab) / max(1, len(words))
        seg_bonus = 0.5 if (row_is_seg == test_is_seg) else 0.0
        scores.append((ov + seg_bonus, idx))

    scores.sort(key=lambda x: (-x[0], x[1]))
    chosen_idx = sorted([idx for _, idx in scores[:ood_n]])
    return lang_train_df.loc[chosen_idx].copy()

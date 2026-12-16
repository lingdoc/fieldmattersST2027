import random
import re
import unicodedata

CONFIG = {
    "glottocode": "gitx1241",
    "lang_name": "Gitxsan",
    "short": "git",
    "corpus_mode": "union",
    "conllu": None,
    "ood_n": 8,
    "holdout_in_final": True,
    "hint_dropout": 0.0,
    "pretrain_mode": "morph",
    "epochs": 7,
    "strip_hyphens": True,
    "save_dir": "models/glosslm_git_v2",
    "merged_lexicon": "resources/phase_1/git_merged_lexicon.json",
}


def norm_git(s):
    s = unicodedata.normalize("NFC", str(s)).lower().strip()
    return s.replace("\u0332", "\u0331").replace("’", "'").replace("‘", "'")


def lookup_hints(trans, lex, max_hints=14):
    hints, seen = [], set()
    stems = {k: v for k, v in lex.items() if len(k) >= 3}
    for raw_tok in re.findall(r"[^\s.,?!\"'—:;()\[\]{}<>]+", str(trans)):
        tok = raw_tok.strip("-")
        if not tok:
            continue
        tl = tok.lower()
        if tl in seen:
            continue
        gn = norm_git(tok)
        hit = None
        if gn in {"surveyors", "surveyor", "reserve", "indian", "agent", "government"}:
            hit = tok if tok[0].isupper() else gn
        elif gn in lex:
            hit = lex[gn]
        elif gn.endswith("hl") and len(gn) >= 4:
            base = gn[:-2].rstrip("'")
            if base in lex:
                hit = f"{lex[base]}=CN"
        if not hit and len(gn) >= 4:
            base_m = re.sub(r"(diit|t'uhl|hl|txw|xw|xw'|\'y|\'n|\'m)$", "", gn)
            if len(base_m) >= 3 and base_m in lex:
                hit = lex[base_m]
        if not hit and len(tl) >= 5:
            best = max((s for s in stems if tl.startswith(s)), key=len, default="")
            if best:
                hit = stems[best]
        if hit:
            hints.append(f"{tok}={hit}")
            seen.add(tl)
        if len(hints) >= max_hints:
            break
    return hints


def build_pretrain(lex, pbc_sents, max_items=3500):
    pairs = []
    suffixes = [
        ("hl", "=CN"),
        ("t", "-3.II"),
        ("'y", "-1SG.II"),
        ("'n", "-2SG.II"),
        ("diit", "-3PL.II"),
    ]
    clean_entries = []
    for k, v in lex.items():
        g = str(v).strip()
        if not g or len(g.split()) > 3 or len(k) < 2:
            continue
        leipzig_g = ".".join(re.findall(r"[A-Za-z0-9'.-]+", g))
        if not leipzig_g:
            continue
        clean_entries.append((k, leipzig_g))
        pairs.append((
            f"Provide the glosses for the following transcription in Gitxsan: {k} | Dict: {k}={leipzig_g}",
            leipzig_g,
        ))
    random.shuffle(clean_entries)
    for stem, gloss in clean_entries[:800]:
        if len(stem) >= 3 and not any(ch in gloss for ch in ("-", "=")):
            suf, s_gloss = random.choice(suffixes)
            form = f"{stem}{suf}"
            pairs.append((
                f"Provide the glosses for the following transcription in Gitxsan: {form} | Dict: {form}={gloss}{s_gloss}",
                f"{gloss}{s_gloss}",
            ))
    random.shuffle(pairs)
    pairs = pairs[:max_items]
    return ([p[0] for p in pairs], [p[1] for p in pairs]), 4e-5, 1

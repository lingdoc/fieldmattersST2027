import re
from .common import strip_diacritics

CONFIG = {
    "glottocode": "nyan1302",
    "lang_name": "Nyangbo",
    "short": "nyb",
    "corpus_mode": "union",
    "conllu": "resources/phase_1/nyb_pbc_bible.conllu",
    "ood_n": 30,
    "holdout_in_final": True,
    "hint_dropout": 0.2,
    "pretrain_mode": "pbc_lex",
    "epochs": 5,
    "strip_hyphens": False,
    "save_dir": "models/glosslm_nyb_v2",
    "merged_lexicon": "resources/phase_1/nyb_merged_lexicon.json",
}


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
        hit = lex.get(tl) or lex.get(strip_diacritics(tl))
        if not hit and len(tl) >= 4:
            stem = re.sub(r"^(a|ba|ka|ki|kɛ|ɔ|o|bu|tɛ|mɛ|bi|be|ɛ|e)", "", tl)
            if len(stem) >= 3:
                hit = lex.get(stem) or lex.get(strip_diacritics(stem))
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

import re

CONFIG = {
    "glottocode": "natu1246",
    "lang_name": "Natügu",
    "short": "ntu",
    "corpus_mode": "union",
    "conllu": "resources/phase_1/ntu_pbc_bible.conllu",
    "ood_n": 30,
    "holdout_in_final": True,
    "hint_dropout": 0.0,
    "pretrain_mode": "pbc_lex",
    "epochs": 6,
    "strip_hyphens": True,
    "save_dir": "models/glosslm_ntu_v2",
    "merged_lexicon": "resources/phase_1/ntu_merged_lexicon.json",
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
        hit = lex.get(tl)
        if not hit and len(tl) >= 5:
            stem = re.sub(r"^(tr|nz|mz|kz|ngr|ba|mi|ti)", "", tl)
            stem = re.sub(r"(u|ng|pe|gu|bz|kr|le|ti|ne|m)$", "", stem)
            if len(stem) >= 3:
                hit = lex.get(stem)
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

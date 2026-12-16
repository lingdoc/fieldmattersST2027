import re

CONFIG = {
    "glottocode": "ainu1240",
    "lang_name": "Hokkaido Ainu",
    "short": "ain",
    "corpus_mode": "union",
    "conllu": "resources/phase_1/ain_pbc_bible.conllu",
    "manual_conllu": "resources/phase_1/ain_21_verses.conllu",
    "ood_n": 30,
    "holdout_in_final": True,
    "hint_dropout": 0.35,
    "pretrain_mode": "pbc_lex",
    "epochs": 8,
    "strip_hyphens": False,
    "save_dir": "models/glosslm_ain_v2",
    "merged_lexicon": "resources/phase_1/ain_merged_lexicon.json",
}


def lookup_hints(trans, lex, max_hints=24):
    hints, seen = [], set()
    stems = {k: v for k, v in lex.items() if len(k) >= 3}
    for raw_tok in re.findall(r"[^\s.,?!\"'—:;()\[\]{}<>]+", str(trans)):
        tok = raw_tok.strip("-")
        if not tok:
            continue
        tl = tok.lower()
        if tl in seen:
            continue
        tl_clean = tl.replace("_", "")
        hit = lex.get(tl) or lex.get(tl_clean) or lex.get(tl_clean.strip("="))
        if not hit and ("=" in tl or "-" in tl):
            parts = [p for p in re.split(r"[=-]", tl) if len(p) >= 2]
            part_glosses = [lex[p] for p in parts if p in lex]
            if part_glosses:
                hit = "-".join(part_glosses)
        if not hit and len(tl_clean) >= 4:
            stem = re.sub(r"^(eci|yay|a|ci|ku|ko|o|u|e|en|un|i)=?", "", tl_clean)
            stem = re.sub(r"=?(kosanu|an|as|kor|wa|no|hike|hi|pa|pe|p|tek|yar)$", "", stem)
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


def postprocess(raw_t, pred):
    t_toks, p_toks = str(raw_t).split(), pred.split()
    if len(t_toks) == len(p_toks):
        p_toks = [
            f"RFN{m.group(1)}" if (m := re.fullmatch(r"v(\d+)", tt)) else pt
            for tt, pt in zip(t_toks, p_toks)
        ]
        return " ".join(p_toks)
    return pred

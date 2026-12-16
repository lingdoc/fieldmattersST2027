import re
import unicodedata

CONFIG = {
    "glottocode": "lezg1247",
    "lang_name": "Lezgian",
    "short": "lez",
    "corpus_mode": "union",
    "conllu": "resources/phase_1/lez_pbc_bible.conllu",
    "ood_n": 30,
    "holdout_in_final": True,
    "hint_dropout": 0.35,
    "pretrain_mode": "pbc_lex",
    "epochs": 12,
    "strip_hyphens": False,
    "save_dir": "models/glosslm_lez_v2",
    "merged_lexicon": "resources/phase_1/lez_merged_lexicon.json",
}

CYR_TO_LAT = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "yo",
    "ж": "ž", "з": "z", "и": "i", "й": "y", "к": "k", "л": "l", "м": "m",
    "н": "n", "о": "o", "п": "p", "р": "r", "с": "s", "т": "t", "у": "u",
    "ф": "f", "х": "x", "ц": "c", "ч": "č", "ш": "š", "щ": "šč",
    "ъ": "", "ы": "i", "ь": "", "э": "e", "ю": "yu", "я": "ya", "ӏ": "'",
}


def norm_cyr(s):
    s = unicodedata.normalize("NFC", str(s)).lower().strip()
    return re.sub(r"(?<=[гкпстхцчӏ])[1il]|(?<![a-z0-9])[1il](?=[аеёиоуыэюя])", "ӏ", s)


def to_canonical_lez(s):
    """Map both Cyrillic and variant Latin Lezgian into one shared lookup key."""
    cn = norm_cyr(s)
    if re.search(r"[а-яёӏ]", cn):
        for src, dst in [
            ("гъ", "ğ"), ("гь", "h"), ("къ", "q"), ("кь", "q'"), ("кӏ", "k'"),
            ("пӏ", "p'"), ("тӏ", "t'"), ("цӏ", "c'"), ("чӏ", "č'"), ("хъ", "qh"),
            ("хь", "xh"), ("уь", "ü"), ("аь", "ä"),
        ]:
            cn = cn.replace(src, dst)
        lat = "".join(CYR_TO_LAT.get(ch, ch) for ch in cn)
    else:
        lat = cn
        for src, dst in [
            ("gh", "ğ"), ("sh", "š"), ("zh", "ž"), ("ch", "č"), ("ts", "c"),
            ("u'", "ü"), ("a'", "ä"), ("1", "'"),
        ]:
            lat = lat.replace(src, dst)
    return re.sub(r"[^a-z'ğčšžüä-]", "", lat).strip("-")


def lookup_hints(trans, lex, max_hints=24):
    hints, seen = [], set()
    stems = {k: v for k, v in lex.items() if len(k) >= 3}
    for raw_tok in re.findall(r"[^\s.,?!\"'—:;()\[\]{}<>«»„“”]+", str(trans)):
        tok = raw_tok.strip("-")
        if not tok:
            continue
        tl = tok.lower()
        if tl in seen:
            continue
        cn = norm_cyr(tok)
        can = to_canonical_lez(tok)
        hit = lex.get(tl) or lex.get(cn) or lex.get(can)
        if not hit and len(cn) >= 4:
            cur_c = cn
            for _ in range(3):
                nxt_c = re.sub(
                    r"(ни|вай|звай|нвай|лай|дилай|див|диз|дик|дил|дин|дихъ|ди|ав|аз|ай|ак|ал|ам|ан|ар|ас|ат|ахъ|ац|ер|из|ик|ил|ин|ихъ|на|нва|да|дай|зва|мир|рай|чи|вил)$",
                    "",
                    cur_c,
                )
                if len(nxt_c) >= 3 and nxt_c != cur_c:
                    cur_c = nxt_c
                    hit = lex.get(cur_c) or lex.get(to_canonical_lez(cur_c))
                    if hit:
                        break
                else:
                    break
        if not hit and len(can) >= 4:
            stem_l = re.sub(
                r"(di|diz|dik|dil|din|diqh|aj|az|ak|al|am|an|ar|as|at|aqh|er|iz|ik|il|in|iqh|na|nwa|da|daj|zwa|zwaj|mir|raj|či|ni)$",
                "",
                can,
            )
            if len(stem_l) >= 3:
                hit = lex.get(stem_l)
        if not hit and len(tl) >= 5:
            best = max((s for s in stems if tl.startswith(s) or can.startswith(s)), key=len, default="")
            if best:
                hit = stems[best]
        if hit:
            hints.append(f"{tok}={hit}")
            seen.add(tl)
        if len(hints) >= max_hints:
            break
    return hints

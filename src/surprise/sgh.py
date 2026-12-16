import re

CONFIG = {
    "glottocode": "shug1248",
    "lang_name": "Shughni",
    "short": "sgh",
    "dev_path": "data/surprise/dev_shughni.csv",
    "test_path": "data/surprise/shughni_test.csv",
    "corpus_clean": "resources/surprise/sgh_corpus_clean.csv",
    "save_dir": "models/glosslm_sgh_v2",
    "merged_lexicon": "resources/surprise/sgh_merged_lexicon.json",
}

SHUGHNI_EXTRA_LEX = {
    "wuz": "PRN.1SG", "mu": "PRN.1SG.O", "maš": "PRN.1PL", "tu": "PRN.2SG",
    "tama": "PRN.2PL", "yu": "D3.M.SG", "yā": "D3.F.SG", "wi": "D3.M.SG.O",
    "wam": "D3.F.SG.O", "wāδ": "D3.PL", "wev": "D3.PL.O", "yam": "D1.M.SG",
    "yid": "D1.F.SG", "di": "D2.M.SG.O", "xu": "COORD1", "at": "COORD2",
    "idi": "COMPL", "amo": "but", "yi": "INDEF", "na": "NEG", "ta": "FUT",
    "ar": "DOWN", "tar": "EQ", "pi": "UP", "az": "ABL", "dīd": "see.PST",
    "lůvd": "say.PST", "δod": "give.PST", "yat": "come.PST", "sut": "become.PST",
    "vud": "be.M.SG.PST", "vad": "be.F.SG.PST", "vadand": "be.PL.PST",
    "yast": "EXIST", "nīst": "NEG.EXIST", "nān": "mother", "pid": "father",
    "čīz": "thing", "lap": "much", "daraw": "INC", "xuδoy": "God",
}


def clean_shughni_corpus_trn(raw_trn):
    s = re.sub(r"\{\{([^}]*)\}\}", r"\1", str(raw_trn))
    s = re.sub(r"\[[^\]]*\]", "", s)
    return " ".join(s.split()).strip()


def lookup_hints(trans, lex, max_hints=18):
    hints, seen = [], set()
    clitic_re = re.compile(r"(oward|en|ard|ti|ta|ga|xu|yat|yi|rd|and|qati|di)$")
    affix_re = re.compile(r"(ām|et|en|ow|d|t|ǰ|č|c)$")
    for raw_w in re.findall(r"[^\s.,?!\"'«»—:;()\[\]{}<>^_/]+", str(trans)):
        w = raw_w.strip("-")
        wl = w.lower()
        if not wl or wl in seen:
            continue
        seen.add(wl)
        hit = lex.get(wl)
        if not hit and wl.startswith("na") and len(wl) >= 5:
            stem = wl[2:]
            if stem in lex:
                hit = f"NEG-{lex[stem]}"
        if not hit and len(wl) >= 4:
            stem = clitic_re.sub("", wl)
            if stem != wl and len(stem) >= 2 and stem in lex:
                hit = lex[stem]
            if not hit:
                stem2 = affix_re.sub("", stem)
                if stem2 != stem and len(stem2) >= 2 and stem2 in lex:
                    hit = lex[stem2]
        if hit:
            hints.append(f"{w}={hit}")
        if len(hints) >= max_hints:
            break
    return hints


def make_src(row, lex, drop_p=0.0, rng=None):
    trn = str(row["transcription"]).strip()
    trans = str(row.get("translation", "")).strip()
    hint_items = lookup_hints(trn, lex)
    if hint_items and drop_p > 0.0 and rng is not None:
        hint_items = [h for h in hint_items if rng.random() >= drop_p]
    src = f"Provide the glosses for the following transcription in Shughni: {trn}"
    if trans and trans.lower() != "nan":
        src += f" | Translation: {trans}"
    if hint_items:
        src += f" | Dict: {' | '.join(hint_items[:35])}"
    return src


def postprocess(s):
    s = re.sub(r"\b(PRN\.[123](?:SG|PL))=DAT\b", r"\1-DAT", s)
    return " ".join(s.split()).strip()

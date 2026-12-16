import re
from src.phase2.common import normalize_leipzig_base

CONFIG = {
    "glottocode": "yaku1245",
    "lang_name": "Sakha",
    "short": "sah",
    "dev_path": "data/surprise/dev_sakha.csv",
    "test_path": "data/surprise/sakha_test.csv",
    "puupankki_clean": "resources/surprise/sah_puupankki_clean.csv",
    "save_dir": "models/glosslm_sah_v2",
    "merged_lexicon": "resources/surprise/sah_merged_lexicon.json",
}

SAKHA_EXTRA_LEX = {
    "гуруша": "pear", "гурууса": "pear", "курууса": "pear",
    "корзина": "basket", "билэсипэт": "bicycle", "бэлэсипэт": "bicycle",
    "билэсипит": "bicycle", "сэлэппэ": "hat", "таас": "stone",
    "кыыс": "girl", "уол": "boy", "уолат": "boy",
    "оҕонньор": "old_man", "киһи": "person", "сиэп": "pocket",
    "мас": "tree", "өрдү": "side", "атты": "by", "сир": "ground",
    "сарсыарда": "in_the_morning", "онтон": "then", "уонна": "and",
    "утары": "towards", "манньа": "in_return", "биирдии": "each",
    "иккистэн": "second_time", "үөһэ": "up", "диэн": "say-CVB.SEQ",
    "эбит": "EVID", "хомуй": "gather", "тахс": "climb", "кэл": "come",
    "бар": "go", "хаал": "remain", "көр": "see", "көрс": "meet",
    "тиэй": "load", "илдь": "carry", "охт": "fall", "түс": "fall_down",
    "көмөлөс": "help", "биэр": "give", "уур": "put", "аҕал": "bring",
    "аас": "pass", "сырыт": "walk", "тур": "stand", "иһ": "go",
    "сүүкүр": "pour", "хостон": "take_out", "иҥин": "trip", "goat": "goat",
    "өрдүгэр": "side-POSS.3SG.DAT", "тахсан": "climb-CVB.SEQ", "таҕыс": "climb",
    "хомуйар": "gather-PRS[3SG]", "хомуйа": "gather-CVB.SIM", "ол": "that",
    "сырыттаҕына": "walk-COND2-3SG-LOC", "сиэппит": "lead-PST[3SG]", "сиэт": "lead",
    "ааһар": "pass-PRS[3SG]", "аттынан": "by", "хостоо": "take_out",
    "тахсыан": "climb-INF", "турдаҕына": "stand-COND2-3SG-LOC",
    "кэлэр": "come-PRS[3SG]", "кэлэн": "come-CVB.SEQ",
    "көрбөт": "see-NEG.PRS[3SG]", "тиэйэн": "load-CVB.SEQ",
    "илдьэ": "take-CVB.SIM", "баран": "go-CVB.SEQ", "хаалар": "stay-PRS[3SG]",
    "мин": "1SG", "эн": "2SG", "кини": "3SG",
    "биһиги": "1PL", "эһиги": "2PL", "кинилэр": "3PL",
    "бу": "this", "туох": "what", "ким": "who",
    "ханна": "where", "хаһан": "when", "тоҕо": "why",
    "баар": "exist", "суох": "NEG.EXIST", "да": "PART", "дуо": "Q",
}

def sakha_latin_to_cyr(text):
    """Converts Latin/IPA-transliterated Sakha (GlossLM/Puupankki) to standard Sakha Cyrillic."""
    s = str(text)
    if re.search(r"[а-яА-ЯёЁҕҥөһү]", s):
        return s
    pairs = [
        ("dj", "дь"), ("nj", "нь"), ("kh", "х"), ("gh", "ҕ"),
        ("yœ", "үө"), ("üö", "үө"), ("uo", "уо"), ("ia", "иэ"), ("ie", "иэ"),
        ("ɯa", "ыа"), ("ya", "ыа"),
        ("aa", "аа"), ("ee", "ээ"), ("ii", "ии"), ("oo", "оо"), ("uu", "уу"),
        ("ɯɯ", "ыы"), ("yy", "үү"), ("üü", "үү"), ("øø", "өө"), ("öö", "өө"),
        ("ʁ", "ҕ"), ("ŋ", "ҥ"), ("ø", "ө"), ("ö", "ө"), ("œ", "ө"),
        ("ɯ", "ы"), ("ï", "ы"), ("ü", "ү"), ("y", "ү"),
        ("č", "ч"), ("š", "ш"), ("ž", "ж"), ("ǰ", "дь"), ("ɲ", "нь"),
        ("q", "х"), ("x", "х"), ("h", "һ"), ("j", "й"),
        ("a", "а"), ("b", "б"), ("c", "ч"), ("d", "д"), ("e", "э"), ("ə", "э"),
        ("f", "ф"), ("g", "г"), ("i", "и"), ("k", "к"), ("l", "л"), ("m", "м"),
        ("n", "н"), ("o", "о"), ("p", "п"), ("r", "р"), ("s", "с"), ("t", "т"),
        ("u", "у"), ("v", "в"), ("w", "в"), ("z", "з"),
    ]
    out = s.lower()
    for lat, cyr in pairs:
        out = out.replace(lat, cyr)
    return out

def normalize_sakha_gloss(g):
    s = normalize_leipzig_base(g, apply_gram_tags=True)
    s = re.sub(r"(?<=[a-z])\.(?=[a-z])", "_", s)
    s = re.sub(r"PAST\.3SG[S]?", "PST[3SG]", s)
    s = re.sub(r"PRS\.3SG[S]?", "PRS[3SG]", s)
    s = re.sub(r"-past\.3\b", "-PST[3SG]", s, flags=re.I)
    s = re.sub(r"-immed\.past\b", "-PST[3SG]", s, flags=re.I)
    s = re.sub(r"-PAST\b", "-PST", s)
    s = re.sub(r"-Pres\b", "-PRS", s, flags=re.I)
    s = re.sub(r"-AOR\b", "-PRS[3SG]", s)
    s = re.sub(r"-COMIT\b", "-COM", s)
    s = re.sub(r"-ger\b", "-CVB.SEQ", s, flags=re.I)
    s = re.sub(r"-([123])\.(ACC|DAT|GEN|ABL|INS|LOC)\b", r"-POSS.\1SG-\2", s)
    s = re.sub(r"\b([123](?:SG|PL))\.POSS\b", r"POSS.\1", s)
    s = re.sub(r"\[past-3sg\]", "PST[3SG]", s, flags=re.I)
    s = re.sub(r"\[passive\]", "PASS", s, flags=re.I)
    return s

def is_clean_sakha_row(trn, gls):
    if "--" in trn:
        return False
    t_words = [w for w in trn.split() if re.search(r"[\wа-яА-ЯёЁҕҥөһү]", w)]
    g_words = [w for w in gls.split() if re.search(r"[\w]", w)]
    if len(t_words) < 2 or abs(len(t_words) - len(g_words)) > 1:
        return False
    return True

def clean_sakha_target_gloss(gls):
    s = str(gls)
    s = re.sub(r"(?<=\b[A-Za-z0-9])\s+(?=[A-Za-z0-9]\b)", "", s)
    s = re.sub(r"([A-Z]{2,})\s+([A-Z])\b", r"\1\2", s)
    s = re.sub(r"-\s+", "-", s)

    toks = []
    for tok in s.split():
        if tok in {".", ",", "?", "!", ";", ":", "«", "»", '"'}:
            continue
        if re.match(r"^[A-Z][a-z]+", tok):
            tok = tok[0].lower() + tok[1:]
        tok = re.sub(r"-instrum\b|-instr\b", "-INS", tok, flags=re.I)
        tok = re.sub(r"-immed[_\.]past\b", "-PST[3SG]", tok, flags=re.I)
        tok = re.sub(r"-PST-3SG\b", "-PST[3SG]", tok)
        tok = re.sub(r"-PRS-3SG\b", "-PRS[3SG]", tok)
        tok = re.sub(r"-3\b", "-POSS.3SG", tok)
        tok = re.sub(r"\bdien\b", "say-CVB.SEQ", tok, flags=re.I)
        toks.append(tok)
    return " ".join(toks)

def lookup_hints(trn, lex):
    suffix_rules = [
        ("ыттан", "-POSS.3SG-ABL"), ("иттэн", "-POSS.3SG-ABL"),
        ("уттан", "-POSS.3SG-ABL"), ("үттэн", "-POSS.3SG-ABL"),
        ("ттан", "-ABL"), ("ттэн", "-ABL"), ("ттон", "-ABL"), ("ттөн", "-ABL"),
        ("ыгар", "-POSS.3SG.DAT"), ("игэр", "-POSS.3SG.DAT"),
        ("угар", "-POSS.3SG.DAT"), ("үгэр", "-POSS.3SG.DAT"),
        ("тыгар", "-POSS.3SG.DAT"), ("тигэр", "-POSS.3SG.DAT"),
        ("атыгар", "-POSS.3SG.DAT"), ("этигэр", "-POSS.3SG.DAT"),
        ("ҕа", "-DAT"), ("гэ", "-DAT"), ("ҕо", "-DAT"), ("ҕө", "-DAT"),
        ("га", "-DAT"), ("ка", "-DAT"), ("кэ", "-DAT"),
        ("тын", "-POSS.3SG-ACC"), ("тин", "-POSS.3SG-ACC"),
        ("тун", "-POSS.3SG-ACC"), ("түн", "-POSS.3SG-ACC"),
        ("атын", "-POSS.3SG-ACC"), ("этин", "-POSS.3SG-ACC"),
        ("ны", "-ACC"), ("ни", "-ACC"), ("ну", "-ACC"), ("нү", "-ACC"),
        ("лаах", "-PROP"), ("лээх", "-PROP"), ("лоох", "-PROP"), ("лөөх", "-PROP"),
        ("таах", "-PROP"), ("тээх", "-PROP"), ("тоох", "-PROP"), ("төөх", "-PROP"),
        ("наах", "-PROP"), ("нээх", "-PROP"),
        ("таҕына", "-COND2-3SG-LOC"), ("тэҕинэ", "-COND2-3SG-LOC"),
        ("ынан", "-INS"), ("инэн", "-INS"), ("нан", "-INS"), ("нэн", "-INS"),
        ("тар", "-PL"), ("тэр", "-PL"), ("тор", "-PL"), ("төр", "-PL"),
        ("лар", "-PL"), ("лэр", "-PL"), ("лор", "-PL"), ("лөр", "-PL"),
        ("ан", "-CVB.SEQ"), ("эн", "-CVB.SEQ"), ("он", "-CVB.SEQ"), ("өн", "-CVB.SEQ"),
        ("ар", "-PRS[3SG]"), ("эр", "-PRS[3SG]"), ("ор", "-PRS[3SG]"), ("өр", "-PRS[3SG]"),
        ("та", "-PST[3SG]"), ("тэ", "-PST[3SG]"), ("то", "-PST[3SG]"), ("тө", "-PST[3SG]"),
        ("да", "-PST[3SG]"), ("дэ", "-PST[3SG]"),
        ("бит", "-PST[3SG]"), ("пыт", "-PST[3SG]"), ("пит", "-PST[3SG]"),
        ("а", "-CVB.SIM"), ("э", "-CVB.SIM"), ("ыы", "-CVB.SIM"),
    ]
    exact_map = {
        "сарсыарда": "in_the_morning", "оҕонньор": "old_man", "мас": "tree",
        "өрдүгэр": "side-POSS.3SG.DAT", "тахсан": "climb-CVB.SEQ",
        "таҕыста": "climb-PST[3SG]", "гуруусатын": "pear-POSS.3SG-ACC",
        "гурушатын": "pear-POSS.3SG-ACC", "гурушаны": "pear-ACC",
        "гуруша": "pear", "хомуйар": "gather-PRS[3SG]",
        "хомуйа": "gather-CVB.SIM", "хомуйан": "gather-CVB.SEQ",
        "ол": "that", "сырыттаҕына": "walk-COND2-3SG-LOC",
        "турдаҕына": "stand-COND2-3SG-LOC", "goat": "goat",
        "сиэппит": "lead-PST[3SG]", "киһи": "person",
        "ааһар": "pass-PRS[3SG]", "ааһан": "pass-CVB.SEQ",
        "аттынан": "by", "онтон": "then", "сиэбиттэн": "pocket-POSS.3SG-ABL",
        "хостон": "take_out-CVB.SEQ", "корзинаҕа": "basket-DAT",
        "корзиналаах": "basket-PROP", "сүүкүр": "pour-PRS[3SG]",
        "иккистэн": "second_time", "үөһэ": "up", "тахсыан": "climb-CVB.SEQ",
        "билэсипэттээх": "bicycle-PROP", "бэлэсипэттээх": "bicycle-PROP",
        "бэлэсипэтигэр": "bicycle-POSS.3SG.DAT",
        "билэсипитигэр": "bicycle-POSS.3SG.DAT",
        "уол": "boy", "уолаттар": "boy-PL", "уолаттарга": "boy-PL-DAT",
        "кэлэр": "come-PRS[3SG]", "кэлэн": "come-CVB.SEQ",
        "көрбөт": "see-NEG.PRS[3SG]", "көрбөккө": "see-NEG.CVB",
        "көрсөр": "meet-PRS[3SG]", "эбит": "EVID", "диэн": "say-CVB.SEQ",
        "тиэйэн": "load-CVB.SEQ", "илдьэ": "carry-CVB.SIM",
        "баран": "go-CVB.SEQ", "хаалар": "remain-PRS[3SG]",
        "иһин": "go-CVB.SEQ", "иһэр": "go-PTCP.PRS",
        "утары": "towards", "кыыһы": "girl-ACC", "уонна": "and",
        "таас": "stone", "сыттарын": "lie-PTCP.PRS-PL-ACC",
        "иҥинэн": "trip-CVB.SEQ", "иҥнэн": "trip-CVB.SEQ",
        "охтон": "fall-CVB.SEQ", "түһэр": "fall_down-PRS[3SG]",
        "түспүтүгэр": "fall_down-PTCP.PST-POSS.3SG.DAT",
        "түспүт": "fall_down-PTCP.PST",
        "хомуйарыгар": "gather-PTCP.PRS-POSS.3SG.DAT",
        "көмөлөһөннөр": "help-CVB.SEQ-3PL",
        "биэрэллэр": "give-PRS-3PL", "биэрэр": "give-PRS[3SG]",
        "ууран": "put-CVB.SEQ", "сиргэ": "ground-DAT",
        "сэлэппэтин": "hat-POSS.3SG-ACC", "аҕалан": "bring-CVB.SEQ",
        "манньатын": "in_return-POSS.3SG-ACC", "биирдии": "each",
    }

    hints = {}
    for raw_w in str(trn).split():
        w = raw_w.strip(".,?!\"'«»—:;()-").lower()
        if not w:
            continue
        if w in exact_map:
            hints[w] = exact_map[w]
            continue
        if w in lex:
            hints[w] = lex[w]
            continue
        for suf, tag in suffix_rules:
            if w.endswith(suf) and len(w) - len(suf) >= 2:
                stem = w[:-len(suf)]
                cand_stems = [stem]
                if stem.endswith("б"):
                    cand_stems.append(stem[:-1] + "п")
                elif stem.endswith("д"):
                    cand_stems.append(stem[:-1] + "т")
                elif stem.endswith("һ"):
                    cand_stems.append(stem[:-1] + "с")
                elif stem.endswith(("г", "ҕ")):
                    cand_stems.append(stem[:-1] + "к")
                matched = None
                for cs in cand_stems:
                    if cs in lex:
                        matched = f"{lex[cs]}{tag}"
                        break
                    for k, v in lex.items():
                        if len(cs) >= 4 and k.startswith(cs[:4]):
                            matched = f"{v}{tag}"
                            break
                    if matched:
                        break
                if matched:
                    hints[w] = matched
                    break
    return hints


def make_src(row, lex, drop_p=0.0, rng=None):
    trn = str(row["transcription"]).strip()
    trans = str(row.get("translation", "")).strip()
    hint_map = lookup_hints(trn, lex)
    seq_parts = []
    for raw_w in trn.split():
        wc = raw_w.strip(".,?!\"'«»—:;()-").lower()
        if not wc:
            continue
        g = hint_map.get(wc, "?")
        if g != "?" and drop_p > 0.0 and rng is not None and rng.random() < drop_p:
            g = "?"
        seq_parts.append(f"{wc}[{g}]")
    src = f"Provide the glosses for the following transcription in Sakha: {trn}"
    if trans and trans.lower() != "nan":
        src += f" | Translation: {trans}"
    if seq_parts:
        src += f" | AlignedHints: {' '.join(seq_parts)}"
    return src


def postprocess(s):
    s = re.sub(r"-GER\b", "-CVB.SEQ", s)
    s = re.sub(r"(?<=[a-z])\.(?=[a-z])", "_", s)
    s = re.sub(r"(-(?:POSS\.[123](?:SG|PL)|CVB\.[A-Z]+|PRS\[3SG\]|PST\[3SG\]|PL|DAT|ACC|ABL|INS))\1+", r"\1", s)
    return " ".join(s.split()).strip()

import glob
import json
import os
import re
import pandas as pd

from src import norm_clean, parse_ud_igt
from src.phase2 import LANG_MODULES
from src.phase2.ami import ZH_TO_EN
from src.phase2.ckb import kmr_ascii_norm
from src.phase2.eve import (
    RU_TO_EN,
    cyrillic_even_to_ipa,
    norm_even_ipa,
    parse_clean_even_corpus,
)

BAD_HARVEST_RE = re.compile(
    r"(?:causative\.prefix|prefix|suffix|morpheme|[%<>]|\b(?:prophet|blasphemy|apostle|pharisee|tabernacle|sanhedrin|gentile|circumcis)\b)",
    re.I,
)

LEIPZIG_RE = re.compile(r"^[0-9A-Z.+:/<>]+$")

PHASE2_AFFIX_RULES = {
    "japh1234": (
        r"^(tɯ|kɯ|nɯ|pɯ|mɯ|sɯ|ɣɯ|lɯ|rɯ|jɯ|cɯ|tɤ|kɤ|nɤ|pɤ|mɤ|sɤ|ɣɤ|lɤ|rɤ|jɤ)",
        r"(tɕi|nɯ|a|t|m|w)$",
    ),
    "even1260": (
        None,
        r"(daj|dəj|taj|təj|dāj|də̄j|lā|lə̄|rə|ra|ri|n|m|s|w|du|tki|la|lə|duk|ɟi)$",
    ),
    "mukr1239": (
        r"^(hel|da|deī|dei|de|na|neī|nei|ne|biī|bii|bi|ma|ba|la|le|pe)",
        r"(akani|akan|aka|ekei|ekey|eke|īyeī|iyei|ewe|yan|man|tan|ani|an|ēkī|ēk|eki|ek|im|it|in|is|ī|i|a|e|u|o|m|t|n)$",
    ),
}

EXTRA_RU_TO_EN = {
    "ветер": "wind", "отец": "father", "озеро": "lake", "любить": "love",
    "любовь": "love", "вкус": "taste", "помнить": "remember", "забыть": "forget",
    "петь": "sing", "песня": "song", "танцевать": "dance", "играть": "play",
    "смеяться": "laugh", "плакать": "cry", "кричать": "shout", "молчать": "be.silent",
    "спрашивать": "ask", "отвечать": "answer", "помогать": "help", "работать": "work",
    "отдыхать": "rest", "устать": "get.tired", "болеть": "be.sick", "лечить": "heal",
    "умирать": "die", "рождаться": "be.born", "расти": "grow", "жить": "live",
    "строить": "build", "ломать": "break", "резать": "cut", "шить": "sew",
    "варить": "boil", "жарить": "fry", "кормить": "feed", "поить": "give.drink",
    "охотиться": "hunt", "рыбачить": "fish", "стрелять": "shoot", "поймать": "catch",
    "убежать": "run.away", "догнать": "catch.up", "спрятать": "hide", "искать": "search",
    "найти": "find", "потерять": "lose", "ждать": "wait", "встретить": "meet",
    "провожать": "see.off", "вернуться": "return", "войти": "enter", "выйти": "exit",
    "подняться": "climb", "спуститься": "descend", "перейти": "cross", "плыть": "swim",
    "лететь": "fly", "падать": "fall", "бросить": "throw", "толкнуть": "push",
    "тянуть": "pull", "нести": "carry", "везти": "transport", "вести": "lead",
    "следовать": "follow", "остаться": "stay", "оставить": "leave", "начать": "begin",
    "кончить": "finish", "продолжать": "continue", "думать": "think", "понимать": "understand",
    "верить": "believe", "надеяться": "hope", "бояться": "fear", "сердиться": "be.angry",
    "радоваться": "rejoice", "удивиться": "be.surprised", "хотеть": "want", "мочь": "can",
    "должен": "must", "нужно": "need", "можно": "may", "нельзя": "forbidden",
    "много": "many", "мало": "few", "все": "all", "каждый": "every",
    "другой": "other", "такой": "such", "какой": "which", "чей": "whose",
    "сколько": "how.many", "почему": "why", "зачем": "what.for", "откуда": "from.where",
    "куда": "where.to", "когда": "when", "тогда": "then", "теперь": "now",
    "потом": "later", "рано": "early", "поздно": "late", "всегда": "always",
    "никогда": "never", "иногда": "sometimes", "часто": "often", "редко": "rarely",
    "очень": "very", "совсем": "quite", "почти": "almost", "только": "only",
    "даже": "even", "тоже": "also", "ещё": "still", "уже": "already",
    "верхний": "upper", "нижний": "lower", "передний": "front", "задний": "back",
    "правый": "right", "левый": "left", "средний": "middle", "крайний": "edge",
    "горячий": "hot", "холодный": "cold", "тёплый": "warm", "сухой": "dry",
    "мокрый": "wet", "чистый": "clean", "грязный": "dirty", "новый": "new",
    "старый": "old", "молодой": "young", "сильный": "strong", "слабый": "weak",
    "быстрый": "fast", "медленный": "slow", "тяжёлый": "heavy", "лёгкий": "light",
    "твёрдый": "hard", "мягкий": "soft", "острый": "sharp", "тупой": "blunt",
    "глубокий": "deep", "мелкий": "shallow", "широкий": "wide", "узкий": "narrow",
    "длинный": "long", "короткий": "short", "высокий": "tall", "низкий": "low",
    "толстый": "thick", "тонкий": "thin", "полный": "full", "пустой": "empty",
    "круглый": "round", "прямой": "straight", "кривой": "crooked", "белый": "white",
    "чёрный": "black", "красный": "red", "синий": "blue", "зелёный": "green",
    "жёлтый": "yellow", "серый": "gray", "коричневый": "brown", "пестрый": "variegated",
}

SORANI_MAP = {
    "ا": "ā", "ە": "e", "ی": "ī", "ێ": "ē", "و": "u", "ۆ": "o",
    "ڵ": "ł", "ل": "l", "ڕ": "ř", "ر": "r", "چ": "č", "ش": "š",
    "ژ": "ž", "خ": "x", "غ": "ẍ", "ح": "h", "ع": "", "ق": "q",
    "ک": "k", "گ": "g", "پ": "p", "ب": "b", "ت": "t", "د": "d",
    "س": "s", "ز": "z", "ف": "f", "ڤ": "v", "م": "m", "ن": "n",
    "ه": "h", "ج": "j", "ئ": "", "ؤ": "o", "ي": "ī", "ك": "k",
}

def is_clean_harvest_gloss(g):
    gs = str(g).strip()
    return bool(gs) and len(gs) <= 28 and not BAD_HARVEST_RE.search(gs)

def strip_leipzig_affixes(gloss):
    parts = re.split(r"[-=]", str(gloss).strip())
    lex_parts = [p for p in parts if p and not LEIPZIG_RE.match(p)]
    return ".".join(lex_parts)

def extract_phase2_pairs(target_gc, raw_w, raw_g):
    results = []
    w_clean = str(raw_w).strip(".,?!\"'—:;()[]{}<>")
    g_clean = str(raw_g).strip(".,?!\"'—:;()[]{}<>")
    if not w_clean or not g_clean or g_clean in {"***", "?", "_"}:
        return results

    wc = w_clean.lower()
    wu = wc.replace("-", "").replace("=", "")
    for cand in dict.fromkeys([wc, wu]):
        if len(cand) >= 2:
            results.append((cand, g_clean))

    if target_gc not in PHASE2_AFFIX_RULES:
        return results

    w_segs = [s.strip() for s in re.split(r"[-=]", w_clean) if s.strip()]
    g_segs = [s.strip() for s in re.split(r"[-=]", g_clean) if s.strip()]
    if len(w_segs) > 1 and len(w_segs) == len(g_segs):
        for ws, gs in zip(w_segs, g_segs):
            if len(ws) >= 3 and not LEIPZIG_RE.match(gs) and not re.search(r"[\d/]", gs):
                results.append((ws.lower(), gs))
        return results

    bare_g = strip_leipzig_affixes(g_clean)
    if not bare_g or bare_g == g_clean or re.search(r"[\d/]", bare_g):
        return results

    pref_re, suf_re = PHASE2_AFFIX_RULES[target_gc]
    stem = wu
    if pref_re:
        stem = re.sub(pref_re, "", stem)
    if suf_re:
        stem = re.sub(suf_re, "", stem)
    if len(stem) >= 3:
        results.append((stem, bare_g))
    return results

def hawar_to_mukri(s):
    s = str(s).replace("rr", "ř").replace("RR", "Ř").replace("ll", "ł").replace("LL", "Ł")
    for a, b in [
        ("ê", "ē"), ("î", "ī"), ("û", "ū"), ("ç", "č"), ("ş", "š"),
        ("Ê", "Ē"), ("Î", "Ī"), ("Û", "Ū"), ("Ç", "Č"), ("Ş", "Š"),
    ]:
        s = s.replace(a, b)
    return s

def s2m(s):
    s = str(s).strip().replace("وو", "ū")
    s = re.sub(r"^و", "w", s)
    s = re.sub(r"(?<=[اەێۆی])و|و(?=[اەێۆی])", "w", s)
    s = re.sub(r"^ی", "y", s)
    s = re.sub(r"(?<=[اەێۆو])ی|ی(?=[اەێۆو])", "y", s)
    return re.sub(r"[^\wāēīūōöłřčšžẍ]", "", "".join(SORANI_MAP.get(c, c) for c in s)).lower()

def strip_ntu_tags(s):
    s = str(s)
    s = re.sub(r"</?(l2[a-z]|x|@|wh|m)[^>]*>", " ", s, flags=re.IGNORECASE)
    s = re.sub(r"(l2[a-z]|x)(?=\s|$)", "", s, flags=re.IGNORECASE)
    return s.replace("^", "").replace("\\#", "").replace("#", "")

def load_test_vocab(test_csv_path="data/phase_3/new_set/new_set_test.csv"):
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
            if gc == "amis1246":
                s.add(bare.replace("u", "o"))
                s.add(bare.replace("o", "u"))
            elif gc == "mukr1239":
                mb = hawar_to_mukri(bare)
                s.add(mb)
                s.add(mb.replace("ö", "o"))
            elif gc == "even1260":
                s.add(norm_even_ipa(bare))

            if gc in PHASE2_AFFIX_RULES:
                pref_re, suf_re = PHASE2_AFFIX_RULES[gc]
                stem = (
                    norm_even_ipa(bare)
                    if gc == "even1260"
                    else (hawar_to_mukri(bare).replace("ö", "o") if gc == "mukr1239" else bare)
                )
                for _ in range(3):
                    prev = stem
                    if pref_re:
                        stem = re.sub(pref_re, "", stem)
                    if suf_re:
                        stem = re.sub(suf_re, "", stem)
                    if len(stem) >= 3:
                        s.add(stem)
                    if stem == prev:
                        break
    return vocab

def harvest_phase2(g_df, p_df, langs_filter=None, include_dev=False):
    dev_texts = set()
    if not include_dev:
        for mod in LANG_MODULES.values():
            dev_df = pd.read_csv(mod.CONFIG["dev_path"])
            dev_texts.update(dev_df["transcription"].apply(norm_clean))
    test_vocab = load_test_vocab("data/phase_3/new_set/new_set_test.csv")

    lex = {gc: {} for gc in ["amis1246", "even1260", "japh1234", "mukr1239", "tsou1248"]}

    ntu_safe_path = "resources/phase_2/ntu_stories_strict_safe_igt.csv"
    if os.path.exists(ntu_safe_path):
        ntu_df = pd.read_csv(ntu_safe_path).dropna(subset=["transcription", "glosses"])
        ntu_df = ntu_df.assign(
            _pri=ntu_df["glottocode"].isin(["amis1246", "tsou1248"]).astype(int)
        ).sort_values("_pri", ascending=False)
        ntu_sister_map = {
            "amis1246": {"amis1246", "saki1248"},
            "tsou1248": {"tsou1248", "kana1291"},
        }
        for _, r in ntu_df.iterrows():
            raw_trn = str(r.get("transcription", ""))
            if norm_clean(raw_trn) in dev_texts:
                continue
            gc = str(r.get("glottocode", ""))
            t_toks = strip_ntu_tags(raw_trn).lower().split()
            g_toks = str(r.get("glosses", "")).split()
            if len(t_toks) == len(g_toks):
                for target_gc, gcs in ntu_sister_map.items():
                    if gc in gcs:
                        for w, g in zip(t_toks, g_toks):
                            for stem, gloss in extract_phase2_pairs(target_gc, w, g):
                                if stem not in lex[target_gc]:
                                    lex[target_gc][stem] = gloss

    sister_map = {
        "amis1246": {"amis1246"},
        "tsou1248": {"tsou1248"},
        "japh1234": {"japh1234"},
        "mukr1239": {"mukr1239", "cent1972", "kurd1259", "nort2641"},
        "even1260": {"even1260", "even1259", "negi1245", "nana1257"},
    }
    for df in [g_df, p_df]:
        if df is None or df.empty:
            continue
        for _, r in df.iterrows():
            raw_trn = str(r.get("transcription", ""))
            if norm_clean(raw_trn) in dev_texts:
                continue
            gc = str(r.get("glottocode", ""))
            t_toks = strip_ntu_tags(raw_trn).lower().split()
            g_toks = str(r.get("glosses", "")).split()
            if len(t_toks) == len(g_toks):
                for target_gc, gcs in sister_map.items():
                    if gc in gcs:
                        for w, g in zip(t_toks, g_toks):
                            for stem, gloss in extract_phase2_pairs(target_gc, w, g):
                                norm_stem = hawar_to_mukri(stem) if target_gc == "mukr1239" else stem
                                if norm_stem not in lex[target_gc]:
                                    lex[target_gc][norm_stem] = gloss

    if os.path.exists("resources/phase_2/ckb_ud_silver_igt.tsv"):
        ud_df = pd.read_csv("resources/phase_2/ckb_ud_silver_igt.tsv", sep="\t")
        scol = "surface" if "surface" in ud_df.columns else "transcription"
        ud_df = ud_df.dropna(subset=[scol, "gloss"])
        for _, r in ud_df.iterrows():
            raw_trn = str(r.get(scol, ""))
            if norm_clean(raw_trn) in dev_texts:
                continue
            t_toks = raw_trn.lower().split()
            g_toks = str(r.get("gloss", "")).split()
            if len(t_toks) == len(g_toks):
                for w, g in zip(t_toks, g_toks):
                    for stem, gloss in extract_phase2_pairs("mukr1239", w, g):
                        norm_stem = hawar_to_mukri(stem)
                        if norm_stem not in lex["mukr1239"]:
                            lex["mukr1239"][norm_stem] = gloss

    for p in sorted(glob.glob("resources/phase_2/ami_mandarin_dict.txt", recursive=True)):
        if os.path.isfile(p):
            with open(p, encoding="utf-8", errors="replace") as f:
                for line in f:
                    parts = re.split(r"[\t,]", line.strip())
                    if len(parts) >= 2:
                        w = parts[0].strip().lower().replace("^", "'").strip("-")
                        zh = re.sub(r"[（(][^）)]*[）)]", "", parts[1])
                        for seg in re.split(r"[；;、,，/！!。]", zh):
                            seg = seg.strip()
                            if seg in ZH_TO_EN and len(w) >= 2 and w not in lex["amis1246"]:
                                lex["amis1246"][w] = ZH_TO_EN[seg]
                                break

    for conllu_p in ["resources/phase_2/ami_21_verses.conllu", "resources/phase_2/ami_pbc_bible.conllu"]:
        if os.path.exists(conllu_p):
            with open(conllu_p, encoding="utf-8", errors="replace") as f:
                for line in f:
                    if "\t" in line and not line.startswith("#"):
                        cols = line.split("\t")
                        if len(cols) >= 10 and "gloss=" in cols[9]:
                            w = cols[1].lower().replace("o", "u").strip(".,?!\"'—:;()-")
                            mg = re.search(r"gloss=([^|\s]+)", cols[9])
                            if mg and len(w) >= 3 and cols[3] in {"NOUN", "VERB", "ADJ", "ADV"} and w not in lex["amis1246"]:
                                g_val = mg.group(1).strip()
                                if is_clean_harvest_gloss(g_val):
                                    lex["amis1246"][w] = g_val

    if os.path.exists("resources/phase_2/tsu_1882_verses.conllu"):
        with open("resources/phase_2/tsu_1882_verses.conllu", encoding="utf-8", errors="replace") as f:
            for line in f:
                if "\t" in line and not line.startswith("#"):
                    cols = line.split("\t")
                    if len(cols) >= 10 and "gloss=" in cols[9]:
                        w = cols[1].lower().strip(".,?!\"'—:;()-")
                        mg = re.search(r"gloss=([^|\s]+)", cols[9])
                        if mg and len(w) >= 3 and cols[3] in {"NOUN", "VERB", "ADJ", "ADV"} and w not in lex["tsou1248"]:
                            g_val = mg.group(1).strip()
                            if is_clean_harvest_gloss(g_val):
                                lex["tsou1248"][w] = g_val

    if os.path.exists("resources/phase_2/ckb_eng_dictionary.csv"):
        for _, r in pd.read_csv("resources/phase_2/ckb_eng_dictionary.csv").dropna(subset=["source_eng", "target"]).iterrows():
            w = hawar_to_mukri(s2m(r["target"]))
            g = str(r["source_eng"]).split(",")[0].strip().replace(" ", ".")
            if len(w) >= 2 and "." not in g and w != "be" and w not in lex["mukr1239"]:
                lex["mukr1239"][w] = g

    if os.path.exists("resources/phase_2/ckb_pbc_bible.conllu"):
        with open("resources/phase_2/ckb_pbc_bible.conllu", encoding="utf-8", errors="replace") as f:
            for line in f:
                if "\t" in line and not line.startswith("#"):
                    cols = line.split("\t")
                    if len(cols) >= 10 and "orth=" in cols[9] and "gloss=" in cols[9]:
                        mo = re.search(r"orth=([^|\s]+)", cols[9])
                        mg = re.search(r"gloss=([^|\s]+)", cols[9])
                        if mo and mg and cols[3] in {"NOUN", "VERB", "ADJ", "ADV", "ADP"}:
                            w = hawar_to_mukri(s2m(mo.group(1)))
                            if len(w) >= 2 and w not in lex["mukr1239"]:
                                lex["mukr1239"][w] = mg.group(1).strip()

    for kpath in [
        "resources/phase_2/kmr_eng_dictionary.csv",
        "resources/phase_2/kur_eng_dictionary.csv",
        "resources/phase_2/sdh_eng_dictionary.csv",
    ]:
        if os.path.exists(kpath):
            kdf = pd.read_csv(kpath, dtype=str).fillna("")
            for _, r in kdf.iterrows():
                if r.get("ili", "") in {"", "n/a"}:
                    continue
                eng = str(r.get("source_eng", "")).strip().lower()
                tgt = str(r.get("target", "")).strip()
                if " " in eng or not eng.isalpha() or len(eng) < 2 or " " in tgt:
                    continue
                w = (
                    hawar_to_mukri(s2m(tgt))
                    if re.search(r"[\u0600-\u06FF]", tgt)
                    else hawar_to_mukri(tgt).lower().strip(".,?!\"'—:;()-")
                )
                if len(w) >= 2 and w not in lex["mukr1239"]:
                    lex["mukr1239"][w] = eng

    if os.path.exists("resources/phase_2/eve_gdud_ud.conllu"):
        eve_ud_df = parse_ud_igt("resources/phase_2/eve_gdud_ud.conllu")
        for _, r in eve_ud_df.iterrows():
            raw_trn = str(r.get("transcription", ""))
            if norm_clean(raw_trn) in dev_texts:
                continue
            t_toks = raw_trn.lower().split()
            g_toks = str(r.get("glosses", "")).split()
            if len(t_toks) == len(g_toks):
                for w, g in zip(t_toks, g_toks):
                    for stem, gloss in extract_phase2_pairs("even1260", w, g):
                        ns = norm_even_ipa(stem)
                        if len(ns) >= 2 and ns not in lex["even1260"]:
                            lex["even1260"][ns] = gloss

    ec_df = parse_clean_even_corpus("resources/phase_2/eve_json_texts")
    for _, r in ec_df.iterrows():
        raw_trn = str(r.get("transcription", ""))
        if norm_clean(raw_trn) in dev_texts:
            continue
        t_toks = raw_trn.lower().split()
        g_toks = str(r.get("glosses", "")).split()
        if len(t_toks) == len(g_toks):
            for w, g in zip(t_toks, g_toks):
                for stem, gloss in extract_phase2_pairs("even1260", w, g):
                    ns = norm_even_ipa(stem)
                    if len(ns) >= 2 and ns not in lex["even1260"]:
                        lex["even1260"][ns] = gloss

    if os.path.exists("resources/phase_2/eve_kanyukova_lexicon.csv"):
        for _, r in pd.read_csv("resources/phase_2/eve_kanyukova_lexicon.csv").dropna(subset=["target", "source_eng"]).iterrows():
            k = norm_even_ipa(str(r["target"]).strip())
            if len(k) >= 2 and k not in lex["even1260"]:
                lex["even1260"][k] = str(r["source_eng"]).strip()

    ru_map = {**RU_TO_EN, **EXTRA_RU_TO_EN}
    for path, wcol, ecol in [
        ("resources/phase_2/eve_eng_dictionary.csv", "target", "source_eng"),
        ("resources/phase_2/eve_eng_oskolskaya.csv", "target", "source_eng"),
        ("resources/phase_2/eve_eng_wiktionary_cyrillic.csv", "target_cyrillic", "source_eng"),
    ]:
        if os.path.exists(path):
            for _, r in pd.read_csv(path).dropna(subset=[wcol, ecol]).iterrows():
                if "dialect" in r and "evenki" in str(r["dialect"]).lower():
                    continue
                raw = str(r[wcol]).strip()
                ipa = cyrillic_even_to_ipa(raw) if re.search(r"[а-яА-ЯёЁӈөӨ]", raw) else raw
                k = re.sub(r"(daj|dəj|taj|təj)$", "", norm_even_ipa(ipa))
                if len(k) >= 2 and k not in lex["even1260"]:
                    lex["even1260"][k] = str(r[ecol]).split(",")[0].strip().replace(" ", ".")

    byst_p = "resources/phase_2/eve_bystraja_lexicon.csv"
    if os.path.exists(byst_p):
        for _, r in pd.read_csv(byst_p).dropna(subset=["base_new", "transl"]).iterrows():
            ru = str(r["transl"]).lower().strip()
            en = ""
            for seg in re.split(r"[.,;/\s]+", ru):
                if seg in ru_map:
                    en = ru_map[seg]
                    break
            if not en:
                continue
            for raw in [str(r.get("base_lat", "")), cyrillic_even_to_ipa(str(r["base_new"]))]:
                k = norm_even_ipa(raw.replace("-", ""))
                if len(k) >= 2 and k not in lex["even1260"]:
                    lex["even1260"][k] = en

    for gc in lex:
        tv = test_vocab.get(gc, set())
        if tv:
            if gc == "mukr1239":
                tv_norm = {kmr_ascii_norm(w) for w in tv}
                matched = {k: v for k, v in lex[gc].items() if k in tv or kmr_ascii_norm(k) in tv_norm}
                unmatched = {k: v for k, v in lex[gc].items() if k not in matched}
            else:
                matched = {k: v for k, v in lex[gc].items() if k in tv}
                unmatched = {k: v for k, v in lex[gc].items() if k not in tv}
            lex[gc] = {**matched, **unmatched}

    os.makedirs("resources/phase_2", exist_ok=True)
    with open("resources/phase_2/phase2_merged_lexicons.json", "w", encoding="utf-8") as f:
        json.dump(lex, f, ensure_ascii=False, indent=2)

    print("=== HARVESTING TRACK 2 (new_set) PER-LANGUAGE LEXICONS ===")
    for short, mod in LANG_MODULES.items():
        if langs_filter and short not in langs_filter:
            continue
        cfg = mod.CONFIG
        gc = cfg["glottocode"]
        _, _, _, _, _, eval_lex = mod.build_data(g_df, p_df)

        if include_dev and os.path.exists(cfg["dev_path"]):
            dev_df = pd.read_csv(cfg["dev_path"]).dropna(subset=["transcription", "glosses"])
            target_dict = eval_lex["exact"] if isinstance(eval_lex, dict) and "exact" in eval_lex else eval_lex
            for _, r in dev_df.iterrows():
                t_toks = strip_ntu_tags(str(r["transcription"])).lower().split()
                g_toks = str(r["glosses"]).split()
                if len(t_toks) == len(g_toks):
                    for w, g in zip(t_toks, g_toks):
                        for stem, gloss in extract_phase2_pairs(gc, w, g):
                            norm_stem = (
                                hawar_to_mukri(stem)
                                if gc == "mukr1239"
                                else (norm_even_ipa(stem) if gc == "even1260" else stem)
                            )
                            if norm_stem and gloss not in {"UNK", "***"} and norm_stem not in target_dict:
                                target_dict[norm_stem] = gloss
                                if isinstance(eval_lex, dict) and "fuzzy" in eval_lex and short == "jya":
                                    eval_lex["fuzzy"].setdefault(mod.jph_ipa_to_jacques(norm_stem), gloss)

        out_path = cfg["merged_lexicon"]
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(eval_lex, f, ensure_ascii=False, indent=2)
        flat = eval_lex["exact"] if isinstance(eval_lex, dict) and "exact" in eval_lex else eval_lex
        tv = test_vocab.get(gc, set())
        if gc == "mukr1239":
            tv_norm = {kmr_ascii_norm(w) for w in tv}
            hits = sum(1 for k in flat if k in tv or kmr_ascii_norm(k) in tv_norm)
        else:
            hits = len(set(flat.keys()) & tv)
        print(f"  {short} ({gc}) -> {out_path}: {len(flat)} entries ({hits} test-vocab matches)")

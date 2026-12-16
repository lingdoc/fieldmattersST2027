import csv
import os
import re
import math
import unicodedata
from datasets import load_dataset
from collections import Counter
import pandas as pd


def norm(text):
    return (
        unicodedata.normalize("NFD", str(text).strip())
        if pd.notna(text)
        else ""
    )


def norm_clean(text):
    if pd.isna(text):
        return ""
    t = unicodedata.normalize("NFD", str(text)).lower().replace("-", "")
    return " ".join(t.split())


def fix_punct_spacing(text):
    if not isinstance(text, str):
        return ""
    s = re.sub(r"([^\s.,?!:;”\"])([,?!:;”\"])(?=\s|$)", r"\1 \2", text)
    s = re.sub(r"([^\s.])\.(?=\s|$|[”\"])", r"\1 .", s)
    s = re.sub(r"([”\"])([.,?!:;])(?=\s|$)", r"\1 \2", s)
    return " ".join(s.split())


def load_clean_corpora():
    """Loads GlossLM and PolyGloss train splits with SIGMORPHON 2023 test rows excluded."""
    glosslm_df = load_dataset("lecslab/glosslm-corpus", split="train").to_pandas()
    polygloss_df = load_dataset(
        "lecslab/polygloss-corpus", split="train"
    ).to_pandas()
    glosslm_df = glosslm_df[
        ~glosslm_df["id"].astype(str).str.contains("test", case=False, na=False)
    ]
    polygloss_df = polygloss_df[
        ~polygloss_df["id"]
        .astype(str)
        .str.contains("test", case=False, na=False)
    ]
    return glosslm_df, polygloss_df


def parse_conllu(filepath):
    """Extracts parallel verses (both orth and romanized) and filtered silver word glosses."""
    parallel_sents, word_glosses = {}, {}
    if not filepath or not os.path.exists(filepath):
        return parallel_sents, word_glosses

    curr_id, curr_src, curr_orth, curr_eng = None, None, None, None
    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if line.startswith("# sent_id ="):
                curr_id = line.split("=", 1)[1].strip()
                curr_src, curr_orth, curr_eng = None, None, None
            elif line.startswith("# eng_text ="):
                curr_eng = norm(line.split("=", 1)[1])
            elif re.match(r"^# [a-z]{3}_orth =", line):
                curr_orth = norm(line.split("=", 1)[1])
            elif re.match(r"^# [a-z]{3}_text =", line):
                curr_src = norm(line.split("=", 1)[1])
            elif not line:
                if curr_id and curr_eng:
                    if curr_orth:
                        parallel_sents[f"{curr_id}_orth"] = (
                            curr_orth,
                            curr_eng,
                        )
                    elif curr_src:
                        parallel_sents[curr_id] = (curr_src, curr_eng)
                curr_id, curr_src, curr_orth, curr_eng = None, None, None, None
            elif not line.startswith("#") and "\t" in line:
                cols = line.split("\t")
                if len(cols) >= 10:
                    form = norm(cols[1]).lower().strip(".,?!\"'—:;()")
                    misc = cols[9]
                    orth_m = re.search(r"orth=([^|]+)", misc)
                    forms = [form] + (
                        [
                            norm(orth_m.group(1))
                            .lower()
                            .strip(".,?!\"'—:;()")
                        ]
                        if orth_m
                        else []
                    )

                    g_matches = re.findall(r"gloss=([^|]+)", misc)
                    if g_matches:
                        clean_g = re.sub(
                            r"\[[^\]]*\]|\([^)]*\)", "", " / ".join(g_matches)
                        )
                        clean_g = re.sub(r"\s+", " ", clean_g).strip(" ;,.")
                        if len(clean_g) >= 2 and clean_g != "0":
                            for w in forms:
                                if w and len(w) >= 2 and w not in word_glosses:
                                    word_glosses[w] = clean_g[:60]

    if curr_id and curr_eng:
        if curr_orth:
            parallel_sents[f"{curr_id}_orth"] = (curr_orth, curr_eng)
        elif curr_src:
            parallel_sents[curr_id] = (curr_src, curr_eng)
    return parallel_sents, word_glosses


def parse_manual_csv(filepath, src_cols, tgt_col="English"):
    """Parses verified manual wordlists into a clean high-precision dictionary."""
    manual_lex = {}
    if not filepath or not os.path.exists(filepath):
        return manual_lex
    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        for row in csv.DictReader(f):
            eng = norm(row.get(tgt_col, ""))
            if not eng:
                continue
            for col in src_cols:
                w = norm(row.get(col, "")).lower().replace("-", "")
                if w and not w.endswith("-"):
                    manual_lex[w] = eng[:60]
    return manual_lex

def parse_tsv_lexicon(filepath):
    """Parses a tab-separated 'word\\tdefinition' dictionary file."""
    manual_lex = {}
    if not filepath or not os.path.exists(filepath):
        return manual_lex
    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) >= 2:
                w = norm(parts[0]).lower().strip(".,?!\"'—:;()")
                # Strip numbered sense prefixes like '1. ' and take concise definition
                defn = re.sub(r"\b\d+\.\s*", "", norm(parts[-1]))
                defn = re.sub(r"\s+", " ", defn).strip(" ;,.")
                if w and defn and len(w) >= 2:
                    manual_lex[w] = defn[:60]
    return manual_lex

def repair_mojibake(s):
    try:
        return s.encode("latin1").decode("utf-8")
    except Exception:
        return s


def parse_ud_igt(filepath):
    """Extracts gold IGT rows (transcription, glosses, translation) from UD CoNLL-U files with Gloss= tags."""
    rows = []
    if not filepath or not os.path.exists(filepath):
        return pd.DataFrame(columns=["transcription", "glosses", "translation"])

    curr_eng, toks, glosses = "", [], []
    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if line.startswith("# text[eng] =") or line.startswith(
                "# text_en ="
            ):
                curr_eng = norm(repair_mojibake(line.split("=", 1)[1]))
            elif not line:
                if toks and len(toks) == len(glosses):
                    trn = " ".join(toks).replace("-", "").replace("=", "")
                    gls = " ".join(glosses)
                    rows.append({
                        "transcription": trn,
                        "glosses": gls,
                        "translation": curr_eng,
                    })
                curr_eng, toks, glosses = "", [], []
            elif not line.startswith("#") and "\t" in line:
                cols = line.split("\t")
                if len(cols) >= 10 and "-" not in cols[0] and "." not in cols[0]:
                    form = norm(repair_mojibake(cols[1]))
                    m = re.search(r"Gloss=([^|]+)", cols[9])
                    g = norm(repair_mojibake(m.group(1))) if m else ""
                    if form and g:
                        toks.append(form)
                        glosses.append(g)

    if toks and len(toks) == len(glosses):
        rows.append({
            "transcription": " ".join(toks).replace("-", "").replace("=", ""),
            "glosses": " ".join(glosses),
            "translation": curr_eng,
        })
    return pd.DataFrame(rows)

def parse_cldf_lexicon(cldf_dir, glottocode):
    """Extracts clean {word: gloss} entries for a Glottocode from a CLDF dataset (e.g., lexibank-acd)."""
    lex = {}
    lang_p = os.path.join(cldf_dir, "languages.csv")
    form_p = os.path.join(cldf_dir, "forms.csv")
    param_p = os.path.join(cldf_dir, "parameters.csv")
    if not (
        os.path.exists(lang_p)
        and os.path.exists(form_p)
        and os.path.exists(param_p)
    ):
        return lex

    langs = pd.read_csv(lang_p)
    lang_ids = set(langs[langs["Glottocode"] == glottocode]["ID"].astype(str))
    if not lang_ids:
        return lex

    params = pd.read_csv(param_p)
    param_map = dict(zip(params["ID"].astype(str), params["Name"].astype(str)))

    forms = pd.read_csv(form_p, low_memory=False)
    sub = forms[forms["Language_ID"].astype(str).isin(lang_ids)]
    for _, r in sub.iterrows():
        raw_w = str(r.get("Form", "") or r.get("Value", "")).strip().lower()
        raw_w = re.sub(r"<[^>]+>|[-=*~()]", "", raw_w).strip()
        if glottocode == "amis1246":
            raw_w = raw_w.replace("ŋ", "ng").replace("ə", "e").replace("ʔ", "'")
        elif glottocode == "tsou1248":
            raw_w = raw_w.replace("ə", "ʉ").replace("ʔ", "'").replace("ó", "o").replace("á", "a").replace("é", "e").replace("í", "i").replace("ú", "u")
        gloss = param_map.get(str(r.get("Parameter_ID", "")), "").strip()
        gloss = re.sub(r"\([^)]*\)", "", gloss).split(",")[0].split(";")[0]
        gloss = re.sub(r"^to\s+", "", gloss.strip(), flags=re.IGNORECASE)
        gloss = ".".join(gloss.split())
        if len(raw_w) >= 2 and " " not in raw_w and gloss:
            lex[raw_w] = gloss
    return lex

def normalize_ckb_romanized(text):
    """Converts Buckwalter-style ckb_text (ae, ye, ww, i) to Hawar/Mukri Kurdish orthography (e, ē, ū, ī)."""
    s = str(text)
    s = re.sub(r"\byae", "e", s)  # initial ئـ + ە (yeaewaei -> ewey)
    s = s.replace("ae", "e")  # ە -> e (kae -> ke, bae -> be)
    s = s.replace("ye", "ē")  # ێ -> ē (myerdi -> mērdī)
    s = s.replace("ww", "ū")  # وو -> ū (bww -> bū)
    s = s.replace("i", "ī")  # ی -> ī (bawki -> bawkī)
    s = s.replace("'", "ʿ")  # ع -> ʿ ('isai -> ʿīsāy)
    return s

def parse_ckb_wordnet(filepath="resources/phase_2/ckb_eng_dictionary.csv"):
    """Transliterates non-synthetic (ili != 'n/a') Central/Mukri Kurdish WordNet entries into Mukri Latin."""
    lex = {}
    if not filepath or not os.path.exists(filepath):
        return lex
    ar_map = {
        "ا": "ā", "آ": "ā", "ب": "b", "پ": "p", "ت": "t", "ج": "c", "چ": "ç",
        "ح": "ḧ", "خ": "x", "د": "d", "ر": "r", "ڕ": "ř", "ز": "z", "ژ": "j",
        "س": "s", "ش": "ş", "ع": "ʿ", "غ": "ẍ", "ف": "f", "ڤ": "v", "ق": "q",
        "ک": "k", "ك": "k", "گ": "g", "ل": "l", "ڵ": "ł", "م": "m", "ن": "n",
        "ۆ": "o", "ھ": "h", "ه": "h", "ە": "e", "ێ": "ē", "ئ": "", "ء": "",
        "\u200c": "", "\u0650": "i", "\u064e": "e",
    }
    vowels = set("āaeēiīouū")
    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        for r in csv.DictReader(f):
            if str(r.get("ili", "")).strip() == "n/a":
                continue
            tgt = str(r.get("target", "")).strip()
            eng = str(r.get("source_eng", "")).strip().lower()
            if not tgt or " " in tgt or not eng or len(eng.split()) > 2:
                continue
            s = tgt.replace("وو", "Ū").replace("ی", "Ī")
            s = re.sub(
                r"^ئ?([ەاۆوŪ])",
                lambda m: {"ە": "e", "ا": "ā", "ۆ": "o"}.get(m.group(1), "u"),
                s,
            )
            chars = []
            for idx, ch in enumerate(s):
                if ch == "Ū":
                    chars.append("ū")
                elif ch == "Ī":
                    prev_v = chars[-1] in vowels if chars else False
                    chars.append("y" if (idx == 0 or prev_v) else "ī")
                elif ch == "و":
                    prev_v = chars[-1] in vowels if chars else False
                    chars.append("w" if (idx == 0 or prev_v) else "u")
                else:
                    chars.append(ar_map.get(ch, ch))
            lat = "".join(chars).lower().strip()
            if len(lat) >= 2 and lat not in lex:
                lex[lat] = ".".join(eng.split())
    return lex

EN_STOPWORDS = {
    "the",
    "and",
    "of",
    "to",
    "in",
    "a",
    "that",
    "is",
    "was",
    "he",
    "for",
    "it",
    "with",
    "as",
    "his",
    "on",
    "be",
    "at",
    "by",
    "i",
    "this",
    "had",
    "not",
    "are",
    "but",
    "from",
    "or",
    "have",
    "an",
    "they",
    "which",
    "one",
    "you",
    "were",
    "her",
    "all",
    "she",
    "there",
    "would",
    "their",
    "we",
    "him",
    "been",
    "has",
    "when",
    "who",
    "will",
    "more",
    "no",
    "if",
    "out",
    "so",
    "said",
    "what",
    "up",
    "its",
    "about",
    "into",
    "than",
    "them",
    "can",
    "only",
    "other",
    "new",
    "some",
    "could",
    "time",
    "these",
    "two",
    "may",
    "then",
    "do",
    "first",
    "any",
    "my",
    "now",
    "such",
    "like",
    "our",
    "over",
    "man",
    "me",
    "even",
    "most",
    "made",
    "after",
    "also",
    "did",
    "many",
    "before",
    "must",
    "through",
    "back",
    "years",
    "where",
    "much",
    "your",
    "way",
    "well",
    "down",
    "should",
    "because",
    "each",
    "just",
    "those",
    "people",
    "mr",
    "how",
    "too",
    "little",
    "state",
    "good",
    "very",
    "make",
    "world",
    "still",
    "own",
    "see",
    "men",
    "work",
    "long",
    "get",
    "here",
    "between",
    "both",
    "life",
    "being",
    "under",
    "never",
    "day",
    "same",
    "another",
    "know",
    "while",
    "last",
    "might",
    "us",
    "great",
    "old",
    "year",
    "off",
    "come",
    "since",
    "against",
    "go",
    "came",
    "right",
    "used",
    "take",
    "three",
    "unto",
    "shall",
    "upon",
    "thou",
    "thee",
    "thy",
    "ye",
    "hath",
    "shalt",
    "saith",
    "behold",
    "come",
    "went",
    "saying",
}


def extract_pmi_lexicon(
    parallel_sents, min_count=3, min_pmi=3.5, min_cond_prob=0.35
):
    """Extracts mutual top-1 high-PMI word->English glosses from parallel verses."""
    src_counts = Counter()
    eng_counts = Counter()
    pair_counts = Counter()
    n_sents = len(parallel_sents)
    if n_sents == 0:
        return {}

    for src_s, eng_s in parallel_sents.values():
        s_toks = {
            w
            for w in re.findall(r"[^\s.,?!\"'—:;()]+", str(src_s).lower())
            if len(w) >= 3
        }
        e_toks = {
            w
            for w in re.findall(r"[a-z]+", str(eng_s).lower())
            if len(w) >= 3 and w not in EN_STOPWORDS
        }
        for w in s_toks:
            src_counts[w] += 1
        for e in e_toks:
            eng_counts[e] += 1
        for w in s_toks:
            for e in e_toks:
                pair_counts[(w, e)] += 1

    best_for_src = {}
    for (w, e), c_we in pair_counts.items():
        if c_we < min_count:
            continue
        cond_p = c_we / src_counts[w]
        if cond_p < min_cond_prob:
            continue
        pmi = math.log2((c_we * n_sents) / (src_counts[w] * eng_counts[e]))
        if pmi >= min_pmi:
            score = pmi * cond_p
            if w not in best_for_src or score > best_for_src[w][1]:
                best_for_src[w] = (e, score, pmi, cond_p)

    return {w: info[0] for w, info in best_for_src.items()}

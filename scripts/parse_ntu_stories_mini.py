import glob, os, re
import xml.etree.ElementTree as ET
import pandas as pd

STORIES_DIR = "resources/related/NTUFormosanCorpus/XML/Stories"
OUT_CSV = "resources/related/ntu_stories_clean_igt.csv"

LANG_META = {
    "ami": ("Amis", "amis1246"), "tay": ("Atayal", "atay1247"),
    "bnn": ("Bunun", "bunu1267"), "xnb": ("Kanakanavu", "kana1291"),
    "ckv": ("Kavalan", "kava1241"), "dru": ("Rukai", "ruka1240"),
    "xsy": ("Saisiyat", "sais1237"), "szy": ("Sakizaya", "saki1248"),
    "trv": ("Seediq", "taro1264"), "tsu": ("Tsou", "tsou1248"),
}

def norm_key(s):
    return " ".join(re.sub(r"[-=~^<>.,?!\"'—:;()_]", "", str(s or "").lower()).split())

def strip_ns(path):
    it = ET.iterparse(path)
    for _, el in it:
        el.tag = el.tag.split("}", 1)[-1]
        el.attrib = {k.split("}", 1)[-1]: v for k, v in el.attrib.items()}
    return it.root

def get_node(parent, tag, lang=None):
    els = [e for e in parent.findall(tag) if not lang or e.attrib.get("lang") == lang]
    for e in els:
        if e.attrib.get("kindOf") == "original":
            return "".join(e.itertext()).strip()
    return "".join(els[0].itertext()).strip() if els else ""

# 1. Load existing ST2027 sentences to prevent leakage
seen = {
    norm_key(v)
    for p in glob.glob("data/**/*.csv", recursive=True)
    for v in pd.read_csv(p).get("transcription", pd.Series(dtype=str)).dropna()
} - {""}

# 2. Parse XML/Stories
rows = []
for xp in sorted(glob.glob(f"{STORIES_DIR}/**/*.xml", recursive=True)):
    raw = open(xp, encoding="utf-8").read()
    if "<UNCLEAR" in raw:  # Quick skip check at sentence level below
        pass
    root = strip_ns(xp)
    iso = root.attrib.get("lang", "").lower()
    lang_name, gc = LANG_META.get(iso, (iso.upper(), f"unk_{iso}"))

    for s in root.findall(".//S"):
        if "-note" in s.attrib.get("id", "") or s.find(".//UNCLEAR") is not None:
            continue
        trn = get_node(s, "FORM")
        nk = norm_key(trn)
        if not nk or nk in seen or not s.findall("W"):
            continue

        gloss_words = []
        for w in s.findall("W"):
            ms = w.findall("M")
            mg = [get_node(m, "TRANSL", "eng") for m in ms] if ms else [get_node(w, "TRANSL", "eng")]
            mg = [g for g in mg if g]
            if not mg:
                gloss_words = []
                break
            w_str = ""
            for g in mg:
                w_str = g if not w_str else (w_str + g if g.startswith(("=", "-")) or w_str.endswith("-") else f"{w_str}-{g}")
            gloss_words.append(w_str)

        gls = " ".join(gloss_words)
        if not gls or len(re.findall(r"[\u4e00-\u9fff]", gls)) > len(gloss_words) * 0.3:
            continue

        seen.add(nk)
        rows.append({
            "glottocode": gc,
            "language": lang_name,
            "transcription": trn,
            "glosses": gls,
            "translation": get_node(s, "TRANSL", "eng"),
            "is_pear_frog": bool(re.search(r"pear|frog", xp, re.I)),
            "source_file": os.path.relpath(xp, STORIES_DIR),
        })

df = pd.DataFrame(rows)
df.to_csv(OUT_CSV, index=False)
print(df.groupby(["language", "glottocode", "is_pear_frog"]).size().unstack(fill_value=0))
print(f"\nSaved {len(df)} clean rows -> {OUT_CSV}")

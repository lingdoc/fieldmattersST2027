import os
import re
import unicodedata
import pandas as pd
from src import (
    norm,
    norm_clean,
    normalize_ckb_romanized,
    parse_ckb_wordnet,
    parse_conllu,
)
from .common import (
    clean_surface_trn,
    extract_igt_lexicon,
    load_merged_lex,
    normalize_leipzig_base,
    select_test_matched_ood,
)

CONFIG = {
    "glottocode": "mukr1239",
    "native_gcs": ["mukr1239", "cent1972"],
    "test_glottocodes": ["mukr1239", "cent1972", "mukr1242", "ckb"],
    "extra_gcs": ["cent1972", "nort2641"],
    "lang_name": "Mukri Kurdish",
    "short": "ckb",
    "dev_path": "data/phase_2/mukri_kurdish/dev_mukri.csv",
    "conllu": "resources/phase_2/ckb_pbc_bible.conllu",
    "pretrain_epochs": 4,
    "pretrain_batch": 4,
    "pretrain_accum": 4,
    "epochs": 16,
    "batch_size": 4,
    "grad_accum": 2,
    "max_src_len": 448,
    "max_tgt_len": 256,
    "max_train_rows": None,
    "pause_tag": None,
    "wordcount_aware": True,
    "save_dir": "models/glosslm_ckb_v2",
    "merged_lexicon": "resources/phase_2/ckb_merged_lexicon.json",
}

EXTRA_LEX = {
    "le": "in", "lē": "at.3SG", "lēī": "at-3SG",
    "be": "with", "pē": "with.3SG", "pēī": "with-3SG",
    "de": "in", "dā": "in", "bo": "for",
    "we": "and", "yan": "or", "yān": "or", "yānī": "meaning",
    "her": "every", "herčend": "although", "hič": "nothing", "hīč": "nothing",
    "aya": "Q", "āyā": "Q", "eger": "if", "welī": "but", "jā": "then",
    "emin": "1SG", "eto": "2SG", "ew": "3SG", "ewī": "3SG-OBL",
    "eme": "this", "ewe": "that", "eweī": "that-EZ", "ewan": "3PL",
    "xoy": "REFL-3SG", "xo": "REFL", "xoman": "REFL-1PL",
    "čī": "what", "čīe": "what=COP.3SG", "kāk": "Mr",
    "bū": "be.PST", "nebū": "NEG-be.PST", "bē": "IRR-be.PRS-3SG",
    "čū": "go.PST", "nedečū": "NEG-IPFV-go.PST-3SG",
    "kutī": "say.PST-3SG", "dełē": "IND-say.PRS-3SG",
    "dełēn": "IND-say.PRS-3PL", "dełēīn": "IND-say.PRS-1PL", "nejāř": "carpenter", "nejāřekeīš": "carpenter-DEF=ADD", "kuře": "boy-VOC",
    "dē": "village", "dēī": "village-EZ", "köredē": "tiny.village", "köredēeī": "tiny.village-INDF-OBL", "köredēēkī": "tiny.village-INDF-OBL", "kēm": "small",
    "be_ře": "manage", "beře": "manage", "dā_xwā": "whether", "dāxwā": "whether",
    "berāt": "earning", "huqūq": "salary", "fikr": "thought", "fāyde": "use",
    "čāw": "eye", "āmūr": "plough", "jūt": "plough", "tedbīr": "measure",
    "kird": "do.PST", "deīkird": "IND-3SG-do.PST", "dekirdewe": "IND-do.PST-3SG=ASP",
    "biškē": "IRR-break.PRS-3SG", "nāčm": "NEG-go.PRS-1SG", "hełbestm": "PVB-tie.PST-1SG",
    "dekeā": "IND-do.PRS-3SG", "ēk": "one",
}

ANCHOR_KEYS = set(EXTRA_LEX)

def hawar_to_mukri(s):
    s = unicodedata.normalize("NFC", str(s))
    s = (
        s
        .replace("rr", "ř")
        .replace("RR", "Ř")
        .replace("ll", "ł")
        .replace("LL", "Ł")
    )
    for a, b in [
        ("ê", "ē"), ("î", "ī"), ("û", "ū"), ("ç", "č"), ("ş", "š"),
        ("Ê", "Ē"), ("Î", "Ī"), ("Û", "Ū"), ("Ç", "Č"), ("Ş", "Š"),
    ]:
        s = s.replace(a, b)
    return s


def kmr_ascii_norm(s):
    s = unicodedata.normalize("NFD", str(s).lower())
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    for src_ch, dst_ch in [
        ("ł", "l"), ("ħ", "h"), ("ř", "r"), ("č", "c"),
        ("š", "s"), ("ž", "z"), ("ǧ", "g"),
    ]:
        s = s.replace(src_ch, dst_ch)
    return s.strip(".,?!\"'—:;()^/")


def normalize_gloss(text):
    res = normalize_leipzig_base(text, apply_gram_tags=True)
    res = re.sub(r"\b(SUBJ|SBJV)-", "IRR-", res)
    res = re.sub(r"-(1SG|2SG|3SG|1PL|2PL|3PL)\.[APS]\b", r"-\1", res)
    res = re.sub(r"-ATTR(:[A-Z0-9.]+)?\b", "-EZ", res)
    res = re.sub(r"-LKR\.[MF]\b", "-EZ", res)
    res = re.sub(r"-PTCL\b", "=ASP", res)
    res = re.sub(r"\.([123](?:SG|PL))\.(PST|PRS|FUT)\b", r".\2-\1", res)
    res = re.sub(r"\.(PST|PRS|FUT)\.([123](?:SG|PL))\b", r".\1-\2", res)
    return res


def build_data(glosslm_df, polygloss_df):
    gc = CONFIG["glottocode"]
    native_gcs = CONFIG.get("native_gcs", [gc])
    target_gcs = list(dict.fromkeys(native_gcs + CONFIG["extra_gcs"]))
    lang_dev = pd.read_csv(CONFIG["dev_path"]).reset_index(drop=True)
    dev_texts = set(lang_dev["transcription"].apply(norm_clean))

    frames = []
    for cdf in [glosslm_df, polygloss_df]:
        sub = cdf[cdf["glottocode"].isin(target_gcs)][
            ["glottocode", "language", "transcription", "glosses", "translation"]
        ].copy()
        frames.append(sub)

    lang_train = (
        pd.concat(frames, ignore_index=True)
        .dropna(subset=["transcription", "glosses"])
        .copy()
    )
    lang_train["transcription"] = lang_train["transcription"].apply(
        lambda x: clean_surface_trn(hawar_to_mukri(x))
    )
    lang_train["clean_t"] = lang_train["transcription"].apply(norm_clean)
    lang_train = (
        lang_train[~lang_train["clean_t"].isin(dev_texts)]
        .drop_duplicates(subset=["clean_t"])
        .reset_index(drop=True)
    )
    lang_train["glosses"] = lang_train["glosses"].apply(normalize_gloss)

    # Hold out unseen native/Sorani sentences for OOD evaluation BEFORE upsampling
    sorani_rows = (
        lang_train[lang_train["glottocode"].isin(["mukr1239", "cent1972"])]
        .sample(frac=1.0, random_state=42)
        .reset_index(drop=True)
    )
    if len(sorani_rows) >= 15:
        ood_df = select_test_matched_ood(
            sorani_rows,
            "data/phase_3/new_set/new_set_test.csv",
            CONFIG["test_glottocodes"],
            ood_n=15,
        ).reset_index(drop=True)
        ood_clean = set(ood_df["clean_t"])
        lang_train = lang_train[~lang_train["clean_t"].isin(ood_clean)].reset_index(drop=True)
        sorani_train = sorani_rows[~sorani_rows["clean_t"].isin(ood_clean)]
    else:
        ood_df = pd.DataFrame(columns=lang_train.columns)
        sorani_train = sorani_rows

    ud_silver_path = "resources/phase_2/ckb_ud_silver_igt.tsv"
    ud_silver_df = pd.DataFrame(columns=lang_train.columns)
    if os.path.exists(ud_silver_path):
        raw_ud = pd.read_csv(ud_silver_path, sep="\t").dropna(subset=["surface", "gloss"])
        ud_silver_df = pd.DataFrame({
            "glottocode": "mukr1239",
            "language": "Mukri Kurdish",
            "transcription": raw_ud["surface"].apply(lambda x: clean_surface_trn(hawar_to_mukri(x))),
            "glosses": raw_ud["gloss"].apply(normalize_gloss),
            "translation": raw_ud.get("translation", "").fillna(""),
        })
        ud_silver_df["clean_t"] = ud_silver_df["transcription"].apply(norm_clean)
        existing_clean = set(lang_train["clean_t"]) | dev_texts | set(ood_df["clean_t"])
        ud_silver_df = (
            ud_silver_df[~ud_silver_df["clean_t"].isin(existing_clean)]
            .drop_duplicates(subset=["clean_t"])
            .reset_index(drop=True)
        )

    extra_blocks = []
    if len(sorani_train) > 0:
        extra_blocks.extend([sorani_train] * 3)
    if len(ud_silver_df) > 0:
        extra_blocks.extend([ud_silver_df] * 3)
    if extra_blocks:
        lang_train = (
            pd.concat([lang_train] + extra_blocks, ignore_index=True)
            .sample(frac=1.0, random_state=42)
            .reset_index(drop=True)
        )

    pbc_sents, _ = parse_conllu(CONFIG["conllu"])
    pbc_sents = {
        k: (normalize_ckb_romanized(src_s), eng_s)
        for k, (src_s, eng_s) in pbc_sents.items()
        if len(str(src_s)) <= 160 and len(str(eng_s)) <= 160
    }

    base_dict = extract_igt_lexicon(lang_train)
    base_dict.update(parse_ckb_wordnet())
    merged = load_merged_lex(
        ["mukr1239", "cent1972", "mukr1242", "ckb", "nort2641"],
        base_dict,
        normalize_gloss,
        EXTRA_LEX,
    )
    # Ensure curated Mukri function words in EXTRA_LEX take priority over noisy Bible/Kurmanji entries
    for k, v in EXTRA_LEX.items():
        merged[k] = v
    fuzzy = {kmr_ascii_norm(k): v for k, v in EXTRA_LEX.items()}
    for k, v in merged.items():
        fuzzy.setdefault(kmr_ascii_norm(k), v)
    lex_bundle = {"exact": merged, "fuzzy": fuzzy}

    return lang_train, lang_dev, ood_df, pbc_sents, lex_bundle, lex_bundle


def make_src(row, lex_dict, dropout_p=0.0, rng=None):
    exact_lex, fuzzy_lex = lex_dict["exact"], lex_dict["fuzzy"]
    stems = {k: v for k, v in fuzzy_lex.items() if len(k) >= 4}
    use_lang = (
        CONFIG["lang_name"]
        if row.get("glottocode", CONFIG["glottocode"]) in {"mukr1239", "cent1972"}
        else str(row.get("language", CONFIG["lang_name"]))
    )
    trans = clean_surface_trn(hawar_to_mukri(row["transcription"]))
    eng = norm(row["translation"])
    hints, seen = [], set()
    for raw_w in re.findall(r"[^\s.,?!\"'—:;()\[\]{}<>^/]+", trans):
        w = raw_w.strip("-")
        wl = w.lower()
        if len(wl) < 1 or wl in seen:
            continue
        seen.add(wl)
        if dropout_p > 0.0 and rng is not None and rng.random() < dropout_p:
            continue
        if wl in exact_lex:
            hints.append(f"{w}={exact_lex[wl]}")
            if len(hints) >= 14:
                break
            continue
        wf = kmr_ascii_norm(wl)
        cands = [wf, wf.replace("_", "")]
        stem = wf
        for _ in range(3):
            s_stripped = re.sub(
                r"^(hel|da|dei|de|na|nei|ne|bii|bi|ma|ba|la|le|pe)",
                "",
                stem,
            )
            s_stripped = re.sub(
                r"(akani|akan|aka|ekei|ekey|eke|iyei|eei|ewe|yan|man|tan|ani|an|eki|ek|im|it|in|is|i|a|e|u|o|m|t|n)$",
                "",
                s_stripped,
            )
            if len(s_stripped) >= 3 and s_stripped != stem:
                stem = s_stripped
                cands.append(stem)
            else:
                break
        hit = next((fuzzy_lex[c] for c in cands if c in fuzzy_lex), None)
        if not hit:
            for c in cands:
                best = max(
                    (s for s in stems if c.startswith(s) and len(s) >= 5),
                    key=len,
                    default="",
                )
                if best:
                    hit = stems[best]
                    break
        if hit:
            hints.append(f"{w}={hit}")
        if len(hints) >= 14:
            break
    prompt = f"Provide the glosses for the following transcription in {use_lang}: {trans}"
    if eng:
        prompt += f" | Translation: {eng}"
    if hints:
        prompt += f" | Dict: {'; '.join(hints)}"
    return prompt


def postprocess(raw_t, pred_gloss, pause_pos):
    norm_p = normalize_gloss(pred_gloss)
    t_toks, p_toks = str(raw_t).split(), norm_p.split()
    out = []
    for idx, pt in enumerate(p_toks):
        wt = t_toks[idx].lower() if idx < len(t_toks) else ""
        pt = re.sub(r"\b(SUBJ|SBJV)-", "IRR-", pt)
        pt = re.sub(r"-(1SG|2SG|3SG|1PL|2PL|3PL)\.[APS]\b", r"-\1", pt)
        pt = re.sub(r"-INDEF\b", "-INDF", pt)
        if wt.startswith("de") and len(wt) >= 5 and not wt.startswith(("dest", "der", "dē")) and not pt.startswith(("IND-", "IPFV-", "NEG-", "IRR-")):
            pt = f"IND-{pt}"
        if wt.endswith("ēkī") and not pt.endswith("-OBL"):
            pt = f"{pt}-OBL" if "-INDF" in pt else f"{pt}-INDF-OBL"
        elif (wt.endswith("ēk") or "ēkt" in wt) and "-INDF" not in pt:
            pt = f"{pt}-INDF"
        pt = re.sub(r"-(1SG|2SG|3SG|1PL|2PL|3PL)-INDF\b", r"-INDF=\1", pt)
        if wt.startswith("de") and pt.startswith("IND-say-"):
            pt = pt.replace("IND-say-", "IND-say.PRS-")
        if wt.endswith("ewe") and len(wt) >= 5 and "=ASP" not in pt:
            pt = f"{pt}=ASP"
        out.append(pt)
    return " ".join(out)

import os
import re
import pandas as pd
from src import (
    extract_pmi_lexicon,
    norm,
    norm_clean,
    parse_cldf_lexicon,
    parse_conllu,
)
from .common import (
    clean_surface_trn,
    extract_igt_lexicon,
    load_merged_lex,
    normalize_leipzig_base,
    reinsert_pauses,
)

CONFIG = {
    "glottocode": "tsou1248",
    "test_glottocodes": ["tsou1248"],
    "extra_gcs": ["amis1246", "kana1291", "bunu1267", "ruka1240", "saki1248", "kava1241", "sais1237", "taro1264", "atay1247"],
    "lang_name": "Tsou",
    "short": "tsu",
    "dev_path": "data/phase_2/tsou/dev_tsou.csv",
    "conllu": "resources/phase_2/tsu_1882_verses.conllu",
    "pretrain_epochs": 4,
    "pretrain_batch": 8,
    "pretrain_accum": 2,
    "epochs": 14,
    "batch_size": 4,
    "grad_accum": 2,
    "max_src_len": 640,
    "max_tgt_len": 320,
    "max_train_rows": None,
    "pause_tag": "DM",
    "save_dir": "models/glosslm_tsu_v2",
    "wordcount_aware": True,
    "holdout_in_final": False,
    "merged_lexicon": "resources/phase_2/tsu_merged_lexicon.json",
}

TSOU_GRAMMAR_DICT = {
    "'e": "NOM", "'o": "NOM", "i'o": "NOM", "e": "NOM", "o": "NOM", "so": "again", "a": "EVI", "ua": "deer", "iama": "girl", "i'ima": "look.for", "o'oko": "RED-child",
    "to": "OBL", "no": "OBL", "ne": "OBL",
    "la": "HAB", "n'a": "PROG", "cu": "PFV", "'a": "EVI",
    "ho": "CONJ", "ci": "REL", "pan": "EXIST",
    "moso": "AUX.AF", "mo": "AUX.AF", "micu": "AUX.AF=PFV",
    "mohcu": "AUX.AF-PFV", "mo'u": "AUX.AF-1SG.NOM",
    "osi": "AUX.NAF-3SG.GEN", "isi": "AUX.NAF-3SG.GEN",
    "os'o": "AUX.NAF-1SG.GEN", "ihe": "AUX.NAF-3PL.GEN",
    "te": "FUT", "ta'u": "FUT-1SG.NOM", "te'o": "FUT-1SG.GEN",
    "hahocngʉ": "male", "mamespingi": "female",
    "oko": "child", "'o'oko": "RED-child",
    "yuso": "two", "yuyuso": "two.walk.together.AF",
    "bʉvnʉ": "flower", "bʉʉvnʉ": "flower", "hana": "flower",
    "yʉsʉ": "clothes", "fuengu": "mountain", "va'hʉ": "river",
    "hosa": "village", "eainca": "say.PF", "ahoi": "begin.AF",
    "tufku": "wash.clothes.AF", "tufkua": "wash.clothes.PF",
    "at'inghi": "but", "o'a": "NEG", "s'a": "PART", "su": "2SG",
    "akoyu": "intend.AF", "faeni": "give.BV",
    "mici": "want.AF", "ucia": "want.PF",
    "eʉsvʉta": "tell.PF", "eʉsvʉtʉ": "tell.AF",
    "mameoi": "old.AF", "mʉm'ʉ": "grow-AF",
    "acʉha": "all.PF", "mʉ'i": "plant.LF",
    "conno": "one/whole.AF", "tan'evo": "here",
    "asuhcu": "gradually.AF", "sasmoyʉskʉ": "grow.up.AF",
    "uh": "go.AF", "pespak'i": "play.AF",
    "mi'usnu": "face.AF", "vcongʉ": "marry", "vcongʉsu": "marry-2SG.NOM",
    "pasunaeno": "sing.AF", "conci": "one-REL", "toveucu": "pick.AF",
    "na'na": "very.NAF", "na'no": "very.AF", "kaebʉ": "like.AF",
    "koyusi": "ear-3SG.GEN",
}

EXTRA_LEX = {
    "fo'kunge": "frog", "fok'unge": "frog", "av'u": "dog",
    "av'usi": "dog-3SG.GEN", "'iama": "girl", "iama": "girl",
    "'so": "again", "manci": "downward", "ea": "have", "eaa": "have",
    "c'o": "just", "'ua": "deer", "supeohʉ": "fall",
    "sipeohʉ": "go.down", "mipeohʉ": "look.down", "eu'sipeohʉ": "go.down",
    "ʉmnʉa": "good", "yon": "stay", "zou": "COP", "asonʉ": "probably",
    "jidensa": "bike", "peelʉi": "can", "enca": "say",
    "aʉt'ʉca": "together", "aʉt'ʉcʉ": "together", "noepohʉ": "together",
    "noepohʉa": "together", "pkaako": "escape", "aka": "continuously",
    "ceoyu": "bee", "bʉnʉvhʉ": "plum", "bunʉvhʉ": "plum",
    "aʉlʉ": "really", "a'ʉmta": "really", "aʉmtʉ": "really",
    "oengʉtʉ": "sleep", "puku": "hole", "yuhcuyu": "bulge",
    "teapha": "put.in", "alʉ": "take", "tueu": "discover", "elʉa": "find",
    "con": "one", "smoyafo": "go.out", "su'": "fall", "yʉc'ʉ": "rise",
    "buhci": "mouse", "totoefʉngʉ": "hide", "smo'unu": "cry", "meoi": "big",
    "mi'usni": "pay.attention", "fucu": "bag", "khago": "basket",
    "eupteʉlʉ": "meet", "t'ango": "foot", "t'angosi": "foot-3SG.GEN",
    "e'ohʉ": "leave", "euoveia": "return", "eoveineni": "return-BEN",
    "ceopngu": "hat", "to'tohʉngʉ": "think", "to'tohʉngʉsi": "think-3SG.GEN",
    "emʉm'ʉ": "flower", "eaeza": "also", "mi'unu": "look.down",
    "ac'o": "wash", "tan'e": "here", "feungna": "evening",
    "asʉngʉca": "continuously", "asngʉca": "continuously",
    "asngʉc": "continuously", "asngʉcu": "continuously",
    "fʉengu": "mountain", "taot'ova": "chase", "toekameosʉ": "shake.down",
    "'i'imi": "look.for", "tʉ'nʉ": "cliff", "aveoveoyu": "glad",
    "sʉ'no": "angry", "capo": "climb", "eangi": "goat", "ngovei": "hang",
    "sʉnʉ": "neck", "sʉnʉsi": "neck-3SG.GEN", "sʉngʉsi": "neck-3SG.GEN",
    "ngangcʉngcʉ": "full", "ake'i": "somewhat", "mimimio": "play",
    "kokugo": "Mandarin", "uk'a": "NEG.EXIST",
}

ANCHOR_KEYS = set(TSOU_GRAMMAR_DICT) | set(EXTRA_LEX)



TSOU_GRAMMAR_DICT.update({
    "e": "NOM", "o": "NOM", "so": "again", "a": "EVI", "ua": "deer",
    "iama": "girl", "i'ima": "look.for", "o'oko": "RED-child", "oko": "child",
    "toai": "pick.PF", "oc'ocic'o": "RED-just", "anana'o": "pay.attention",
    "ta'paeo'a": "forget.PF", "mav'ov'o": "various",
})
ANCHOR_KEYS.update(TSOU_GRAMMAR_DICT)

def normalize_gloss(text, is_aux_amis=False):
    pre = re.sub(r"<(AF|PF|RED|CA|UM|IN)>", r"\1-", str(text))
    res = normalize_leipzig_base(pre, apply_gram_tags=True)
    tsu_map = {
        "have": "EXIST", "exist.AF": "EXIST", "EXIST.AF": "EXIST",
        "R.AF": "AUX.AF", "R.NAF": "AUX.NAF", "La": "HAB",
        "LA": "HAB", "Rl": "REL", "and": "CONJ", "ASP": "PFV", "boy": "male", "girl": "female",
        "BN": "NOM", "BG": "GEN", "FO": "OBL", "FT": "TOP", "ACC": "OBL",
        "1IPL": "1PL.INCL", "1EPL": "1PL.EXCL", "OV": "IF", "LV": "LF", "CAUS": "CAU",
    }
    if is_aux_amis:
        tsu_map.update({
            "AV": "AUX.AF", "AF": "AUX.AF", "PV": "AUX.NAF", "PF": "AUX.NAF",
            "boy": "male", "girl": "female", "LNK": "REL",
        })
    mapped = []
    for t in res.split():
        t = tsu_map.get(t, t)
        t = t.replace("R.AF", "AUX.AF").replace("R.NAF", "AUX.NAF")
        t = t.replace("1IPL", "1PL.INCL").replace("1EPL", "1PL.EXCL")
        t = re.sub(r"\bIRR-", "FUT-", t)
        t = re.sub(r"-ASP\b", "-PFV", t)
        t = re.sub(r"-1st\b", "-1SG.NOM", t)
        t = re.sub(r"-2nd\b", "-2SG.NOM", t)
        t = re.sub(r"-3rd\b", "-3SG.GEN", t)
        mapped.append(t)
    return " ".join(mapped)


def strip_and_track_pauses(text):
    raw_toks = (
        norm(text)
        .replace("-", "")
        .replace("~", "")
        .replace("=", "")
        .replace("^", "")
        .split()
    )
    clean_toks, insert_at = [], []
    for t in raw_toks:
        t_strip = t.lstrip(".")
        if not t_strip or t_strip == "XX":
            continue
        w = t_strip.rstrip(",._")
        if not w:
            continue
        if w in {"eh", "ehm", "oh", "hau"} or (w == "o" and ("," in t_strip or "_" in t_strip)):
            insert_at.append((len(clean_toks), "DM"))
        elif w in {"eN", "uhh", "um", "ah"}:
            insert_at.append((len(clean_toks), "FIL"))
        else:
            clean_toks.append(w)
    return " ".join(clean_toks), insert_at


def tsu_lookup_hints(trans, lex_dict, max_hints=24):
    """Glottal-aware Tsou dictionary lookup preserving apostrophe (') inside words."""
    exact = lex_dict["exact"] if isinstance(lex_dict, dict) and "exact" in lex_dict else lex_dict
    stems = {k: v for k, v in exact.items() if len(k) >= 3}
    hints, seen = [], set()
    for raw_tok in str(trans).split():
        tok = raw_tok.strip(".,?!\"—:;()^_")
        if not tok or tok in {"XX", "eh", "ehm", "o", "eN", "uhh", "um"}:
            continue
        tl = tok.lower()
        if tl in seen:
            continue
        hit = exact.get(tl) or exact.get(tl.lstrip("'"))
        if not hit and len(tl) >= 5:
            stem = re.sub(r"(si|su|he|ta|to|no|neni|eni|a|i|ʉ)$", "", tl)
            if len(stem) >= 3:
                hit = exact.get(stem)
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


def build_data(glosslm_df, polygloss_df):
    gc = CONFIG["glottocode"]
    target_gcs = [gc] + CONFIG["extra_gcs"]
    lang_dev = pd.read_csv(CONFIG["dev_path"]).reset_index(drop=True)
    dev_texts = set(lang_dev["transcription"].apply(norm_clean))

    frames = []
    ntu_safe_path = "resources/phase_2/ntu_stories_strict_safe_igt.csv"
    if os.path.exists(ntu_safe_path):
        ntu_df = pd.read_csv(ntu_safe_path)
        ntu_sub = ntu_df[
            (ntu_df["glottocode"].isin([gc, "kana1291"])) | (ntu_df["is_pear_frog"] == True)
        ][["glottocode", "language", "transcription", "glosses", "translation"]].copy()
        frames.append(ntu_sub)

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
    lang_train["transcription"] = lang_train["transcription"].apply(clean_surface_trn)
    lang_train["clean_t"] = lang_train["transcription"].apply(norm_clean)
    lang_train = (
        lang_train[~lang_train["clean_t"].isin(dev_texts)]
        .drop_duplicates(subset=["clean_t"])
        .reset_index(drop=True)
    )
    lang_train["glosses"] = lang_train.apply(
        lambda r: normalize_gloss(r["glosses"], is_aux_amis=(r["glottocode"] != gc)),
        axis=1,
    )

    tsu_rows = lang_train[lang_train["glottocode"] == gc]
    if len(tsu_rows) > 0:
        lang_train = (
            pd.concat([lang_train] + [tsu_rows] * 3, ignore_index=True)
            .sample(frac=1.0, random_state=42)
            .reset_index(drop=True)
        )
    target_only_train = lang_train[lang_train["glottocode"] == gc].drop_duplicates(subset=["clean_t"])
    pbc_sents, pbc_lex = parse_conllu(CONFIG["conllu"])

    base_dict = extract_pmi_lexicon(pbc_sents)
    base_dict.update({k: v for k, v in pbc_lex.items() if v.lower() not in {"om", "unk"} and not re.search(r"\.[A-Z]", v)})
    base_dict.update(extract_igt_lexicon(target_only_train))
    acd_lex = {
        k: v
        for k, v in parse_cldf_lexicon("resources/phase_2/acd_cldf", gc).items()
        if not re.match(r"^[A-Z][a-z]+\.[a-z]+", v)
    }
    base_dict.update(acd_lex)
    base_dict = {k: normalize_gloss(v) for k, v in base_dict.items()}
    base_dict.update(TSOU_GRAMMAR_DICT)

    train_lex = load_merged_lex([gc], base_dict, normalize_gloss, {**EXTRA_LEX, **TSOU_GRAMMAR_DICT}, CONFIG["conllu"])
    eval_lex = load_merged_lex([gc], base_dict, normalize_gloss, {**EXTRA_LEX, **TSOU_GRAMMAR_DICT}, CONFIG["conllu"])
    native_all = (
        pd.concat([target_only_train, lang_dev], ignore_index=True)
        .drop_duplicates(subset=["transcription"])
        .reset_index(drop=True)
    )
    ood_df = native_all.iloc[-25:].reset_index(drop=True)
    return lang_train, lang_dev, ood_df, pbc_sents, train_lex, eval_lex


def make_src(row, lex_dict, dropout_p=0.0, rng=None):
    gc = CONFIG["glottocode"]
    use_lang = (
        CONFIG["lang_name"]
        if row.get("glottocode", gc) == gc
        else str(row.get("language", CONFIG["lang_name"]))
    )
    trans, _ = strip_and_track_pauses(row["transcription"])
    eng = norm(row["translation"])
    hints = tsu_lookup_hints(trans, lex_dict) if use_lang == CONFIG["lang_name"] else []
    if dropout_p > 0.0 and rng is not None and hints:
        hints = [h for h in hints if rng.random() > dropout_p]
    prompt = f"Provide the glosses for the following transcription in {use_lang}: {trans}"
    if eng:
        prompt += f" | Translation: {eng}"
    if hints:
        prompt += f" | Dict: {'; '.join(hints)}"
    return prompt


TSOU_SAFE_LOCKS = {
    "'e": "NOM", "'o": "NOM", "i'o": "NOM", "e": "NOM", "o": "NOM", "so": "again", "a": "EVI", "ua": "deer", "iama": "girl", "i'ima": "look.for", "o'oko": "RED-child",
    "to": "OBL", "no": "OBL", "ne": "OBL",
    "la": "HAB", "n'a": "PROG", "cu": "PFV", "'a": "EVI",
    "ho": "CONJ", "ci": "REL", "pan": "EXIST",
    "moso": "AUX.AF", "mo": "AUX.AF", "micu": "AUX.AF=PFV",
    "mohcu": "AUX.AF-PFV", "mo'u": "AUX.AF-1SG.NOM",
    "osi": "AUX.NAF-3SG.GEN", "isi": "AUX.NAF-3SG.GEN",
    "os'o": "AUX.NAF-1SG.GEN", "ihe": "AUX.NAF-3PL.GEN",
    "te": "FUT", "ta'u": "FUT-1SG.NOM", "te'o": "FUT-1SG.GEN",
    "o'a": "NEG", "at'inghi": "but",
    "hahocngʉ": "male", "mamespingi": "female",
    "bʉvnʉ": "flower", "bʉʉvnʉ": "flower", "hana": "flower",
    "fuengu": "mountain", "hosa": "village", "va'hʉ": "river",
    "fo'kunge": "frog", "fok'unge": "frog", "av'u": "dog",
}

def postprocess(raw_t, pred_gloss, pause_pos):
    clean_t, auto_pauses = strip_and_track_pauses(raw_t)
    use_pauses = pause_pos if pause_pos else auto_pauses
    t_toks = clean_t.split()
    p_toks = [t.replace("EXIST.AF", "EXIST") for t in normalize_gloss(pred_gloss).split() if t not in {"FIL", "DM"}]
    if len(t_toks) == len(p_toks):
        p_toks = [TSOU_SAFE_LOCKS.get(wt.lower(), pt) for wt, pt in zip(t_toks, p_toks)]
    return reinsert_pauses(" ".join(p_toks), use_pauses, CONFIG["pause_tag"])

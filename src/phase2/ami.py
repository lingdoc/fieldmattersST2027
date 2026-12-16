import hashlib
import os
import random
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
    load_merged_lex,
    normalize_leipzig_base,
    reinsert_pauses,
    select_test_matched_ood,
)


CONFIG = {
    "glottocode": "amis1246",
    "test_glottocodes": ["amis1246"],
    "extra_gcs": [],
    "lang_name": "Amis",
    "short": "ami",
    "dev_path": "data/phase_2/amis/dev_amis.csv",
    "conllu": "resources/phase_2/ami_pbc_bible.conllu",
    "manual_conllu": "resources/phase_2/ami_21_verses.conllu",
    "pretrain_epochs": 4,
    "pretrain_batch": 8,
    "pretrain_accum": 2,
    "epochs": 14,
    "batch_size": 4,
    "grad_accum": 2,
    "max_src_len": 448,
    "max_tgt_len": 256,
    "max_train_rows": None,
    "pause_tag": "FIL",
    "save_dir": "models/glosslm_ami_v2",
    "wordcount_aware": True,
    "holdout_in_final": False,
    "merged_lexicon": "resources/phase_2/ami_merged_lexicon.json",
}

ZH_TO_EN = {
    "剩下": "remain", "剩餘": "remain", "保存": "keep",
    "連接詞": "LNK", "依附詞": "PART",
    "原來": "originally", "僅僅": "only", "只有": "only",
    "很多": "many", "取得": "take", "拿": "take", "拿走": "take",
    "今天": "today", "現在": "now",
    "沒有": "not.exist", "不在": "not.exist", "不存在": "not.exist",
    "哎呀": "EXCL", "真可惜哦": "EXCL", "不": "NEG",
    "他們": "3PL", "他": "3SG", "他的": "3SG.GEN",
    "格位標記": "CASE", "坐": "sit", "六": "six",
    "雄性": "male", "男人": "man", "上": "top", "上面": "top",
    "女生的": "female", "女人": "woman", "竹簍": "basket", "籃子": "basket",
    "好": "good", "好的": "good", "可以": "can", "漂亮": "beautiful",
    "一半": "half", "頭": "head", "再一次": "again",
    "叫做": "called", "想法": "thought", "想起": "remember",
    "那樣": "like.that", "就那樣子": "like.that", "像那樣": "like.that",
    "果實": "fruit", "結果": "fruit", "肌肉": "flesh",
    "在": "LOC", "之後": "after", "以後": "after", "後面": "behind",
    "有": "EXIST", "這裡": "here", "那裡": "there", "那個": "that",
    "吹": "blow", "前面": "front", "面對": "face",
    "人名": "PN", "了解": "know", "帽子": "hat", "忍受": "endure",
    "騎": "ride", "乘": "ride", "爬": "climb", "梯子": "ladder",
    "樹": "tree", "樹頭": "stump", "找": "seek", "尋找": "seek",
    "我們": "1PL", "番石榴": "guava", "芭樂": "guava", "採番石榴": "pick.guava",
    "散落一地": "scatter", "分散": "scatter", "路": "road",
    "五": "five", "也許": "maybe", "快樂": "happy", "重複": "repeat",
    "什麼": "what", "完畢": "finish", "完成": "finish",
    "出發": "depart", "爸爸": "father", "父親": "father",
    "看": "see", "看起來": "look", "被看見": "seen", "正在看": "look",
    "出來": "come.out", "出去": "go.out", "出現": "appear",
    "害怕": "fear", "恐懼": "fear", "降下": "fall",
    "大聲喊叫": "shout", "喊叫": "shout", "逃走": "flee",
    "練習": "practice", "學習": "learn", "幫忙": "help", "協助": "help",
    "準備": "prepare", "招待之用": "prepare", "放棄": "give.up",
    "經過": "pass", "偷": "steal", "為什麼": "why",
    "名字": "name", "口": "mouth", "嘴巴": "mouth",
    "村莊": "village", "部落": "village", "給": "give",
    "架橋": "bridge", "橋": "bridge", "稻子": "rice", "穀子": "grain",
    "置放": "put", "放": "put", "請放置於": "put", "請歸還": "return",
    "十": "ten", "遠": "far", "遙遠": "far",
    "滿足": "satisfied", "踏實": "steady", "走": "walk", "步行": "walk",
    "傷心": "sad", "難過": "sad", "天氣": "weather", "日子": "day",
    "因此": "therefore", "羊": "goat", "到達那兒": "arrive", "到達": "arrive",
    "倒入": "pour", "倒": "pour", "人": "person",
    "旁邊": "beside", "工作": "work", "職業": "work",
    "來": "come", "去": "go", "拉": "pull",
    "那時": "then", "腳": "foot", "孩子": "child",
    "吃": "eat", "喝": "drink", "睡": "sleep", "水": "water",
    "火": "fire", "山": "mountain", "海": "sea", "河": "river",
    "太陽": "sun", "月亮": "moon", "風": "wind", "雨": "rain",
    "狗": "dog", "鳥": "bird", "魚": "fish", "豬": "pig", "牛": "cattle",
    "手": "hand", "眼睛": "eye", "耳朵": "ear", "心": "heart",
    "大": "big", "小": "small", "新": "new", "舊": "old", "老": "old",
    "白": "white", "黑": "black", "紅": "red", "多": "many", "少": "few",
    "一": "one", "二": "two", "三": "three", "四": "four",
    "七": "seven", "八": "eight", "九": "nine",
    "明天": "tomorrow", "昨天": "yesterday", "誰": "who", "哪裡": "where",
    "說": "say", "講": "speak", "聽": "hear", "買": "buy", "賣": "sell",
    "打": "hit", "殺": "kill", "死": "die", "生病": "sick", "痛": "pain",
    "花": "flower", "草": "grass", "葉子": "leaf", "石頭": "stone", "土": "earth",
    "家": "house", "房子": "house", "門": "door", "船": "boat", "車": "vehicle",
    "書": "book", "衣服": "clothes", "食物": "food", "肉": "meat", "鹽": "salt",
}


def load_amis_mandarin_lexicon(
    filepath="resources/phase_2/ami_mandarin_dict.txt",
):
    lex = {}
    if not filepath or not os.path.exists(filepath):
        return lex
    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2:
                continue
            raw_w = parts[0].strip().lower().replace("^", "'").strip("-")
            zh_raw = parts[1].strip()
            if not raw_w or " " in raw_w or len(raw_w) < 3:
                continue
            zh_clean = re.sub(r"[（(][^）)]*[）)]", "", zh_raw)
            zh_clean = re.sub(r"^\d+\.", "", zh_clean).strip()
            en_gloss = ""
            for seg in re.split(r"[；;、,，/！!。]", zh_clean):
                seg = seg.strip().rstrip("….")
                if seg in ZH_TO_EN:
                    en_gloss = ZH_TO_EN[seg]
                    break
            if en_gloss and raw_w not in lex:
                lex[raw_w] = en_gloss
    return lex

# Closed-class Amis function words & pronouns (must NEVER be overwritten by homographs)
AMIS_CLOSED_CLASS = {
    "ku": "NOM", "nu": "GEN", "tu": "OBL", "i": "LOC", "u": "CN",
    "a": "LNK", "ta": "then", "na": "from", "ira": "EXIST",
    "mi": "AF", "ma": "PF", "sa": "say", "han": "HAN",
    "kaku": "1SG.NOM", "aku": "1SG.GEN", "maku": "1SG.GEN", "takuwan": "1SG.OBL", "takuwanan": "1SG.OBL",
    "kisu": "2SG.NOM", "isu": "2SG.NOM", "misu": "2SG.GEN", "tisuwan": "2SG.OBL", "tisuwanan": "2SG.OBL",
    "cingra": "3SG.NOM", "nira": "3SG.GEN", "ningra": "3SG.GEN", "niya": "3SG.GEN", "cingraan": "3SG.OBL",
    "kita": "1PL.INCL.NOM", "mita": "1PL.INCL.GEN",
    "kami": "1PL.EXCL.NOM", "niyam": "1PL.EXCL.GEN",
    "kamu": "2PL.NOM", "namu": "2PL.GEN",
    "cangra": "3PL.NOM", "nangra": "3PL.GEN", "tangra": "3PL.OBL",
    "kuya": "that.NOM", "nuya": "that.GEN", "tuya": "that.OBL",
    "kura": "that.NOM", "nura": "that.GEN", "tura": "that.OBL",
    "kuni": "this.NOM", "nuni": "this.GEN", "tuni": "this.OBL",
    "kunian": "this.NOM", "nunian": "that.GEN", "tunian": "that.OBL",
    "kuna": "that.NOM", "nuna": "that.GEN", "tuna": "that.OBL", "huni": "that",
    "ccay": "one", "c'cay": "one", "cay": "one", "cecay": "one",
    "tusa": "two", "tusatu": "two=PFV", "tulu": "three", "tatuluay": "CA-three-AY", "tataluay": "CA-three-AY",
    "nikawrira": "but", "kirami": "however", "anu": "if", "ho": "still",
    "ca'ay": "NEG", "caay": "NEG", "ca'aytu": "NEG=PFV", "caaytu": "NEG=PFV",
    "hakini": "Q", "itini": "here", "itira": "there", "icuwa": "where", "icuwatu": "where=PFV", "icuwaitu": "where=PFV",
    "sa'an": "say", "saan": "say", "hananay": "called",
}

# Bare root & stem lemmas (aligned with test-time dictionary granularity)
EXTRA_LEX = {
    "wawa": "child", "kuliciw": "bike", "kurisiw": "bike", "lalan": "road",
    "haci": "fruit", "lusay": "fruit.tree", "tamdaw": "person",
    "wa'ay": "foot", "rakat": "walk", "nukay": "go.home", "pulin": "fall",
    "duka'": "hurt", "nga'ay": "good", "dakaw": "ride", "sao'pu": "gather",
    "kalic": "climb", "padang": "help", "litud": "pluck", "tangasa": "arrive",
    "fatad": "half.way", "stul": "collide", "laklak": "scattered",
    "litmuh": "meet", "luwad": "get.up",
    "takula'": "frog",
    "takula": "frog", "falucu": "heart", "miceli": "AF-call", "miceli'": "AF-call",
    "pung": "hole", "kafuti": "sleep", "suta": "ground", "laluma": "inside",
    "alaan": "take-AN", "alahan": "take-HAN", "pipitpit": "RED-pluck", "pipitpitan": "RED-pluck-AN",
    "ma'an": "1SG.GEN", "ongcuy": "rock", "ayam": "bird", "polo": "ten",
    "cingranan": "3SG.OBL", "makuay": "1SG.GEN-AY", "mipudpud": "AF-pick.up",
    "sanengnengnengneng": "RED-look", "sanengnengnengnenghan": "RED-look-HAN", "takula": "frog", "wacu": "dog", "malunem": "deer",
    "falucu'": "heart", "falucuh": "heart", "kafuti'": "sleep", "futi'": "sleep",
    "pitpit": "pluck", "araw": "see", "kafung": "hat", "'pung": "hole",
    "la'enu": "below", "ila'enok": "LOC-below", "kanicaw": "basket",
    "suta'": "ground", "fukeloh": "rock", "fikeloh": "rock", "kyafes": "guava",
    "epud": "go.down", "'pud": "go.down", "paluma'": "plant",
    "ruray": "toil", "su'elin": "true", "ka'emang": "young",
    "laliw": "flee", "cikay": "run", "alul": "drown", "alulitu": "drown=PFV",
    "fungoh": "head", "aluman": "many", "'adihay": "many", "fayinayan": "male",
    "rumi'ad": "day", "katumes": "full", "ma'emin": "all",
    "kafekang": "above", "'ayaw": "front", "si'ayaw": "face", "laluma'": "inside",
    "harek": "finish", "'anuf": "greedy", "fuli": "return", "wakang": "lie.down",
    "'anekak": "eagle", "o'ok": "crow", "nengen": "look",
    "tafsiw": "whistle", "saharakat": "quickly", "salihaday": "happy",
    "lepet": "catch", "fun": "pack", "apid": "put.in", "ala": "take",
    "katu'as": "grow.up", "lemes": "bleed",
    "talid": "bottle", "paru": "put.in", "paruhan": "put.in-HAN",
    "rarum": "sad", "mararum": "AF-sad", "mararumtu": "AF-sad=PFV",
    "kilim": "seek", "mikilim": "AF-seek", "sadak": "go.out", "masadak": "AF-go.out",
    "milaliw": "AF-flee", "milaliwitu": "AF-flee=PFV",
    "misi'ayaw": "AF-face", "mialaan": "AF-take-AN",
    "<l2msuiguol2m>": "fruit", "<l2tlangal2t>": "basket",
}

ANCHOR_KEYS = set(AMIS_CLOSED_CLASS) | set(EXTRA_LEX)

EXTRA_LEX.update({
    "takula": "frog", "takula'": "frog", "falucu": "heart", "falucu'": "heart",
    "miceli": "AF-call", "miceli'": "AF-call", "pung": "hole", "kafuti": "sleep",
    "kafuti'": "sleep", "suta": "ground", "suta'": "ground", "laluma": "inside",
    "laluma'": "inside", "alaan": "take-AN", "alahan": "take-HAN",
    "pipitpit": "RED-pluck", "pipitpitan": "RED-pluck-AN", "ma'an": "1SG.GEN",
    "ongcuy": "rock", "ayam": "bird", "polo": "ten", "cingranan": "3SG.OBL",
    "makuay": "1SG.GEN-AY", "mipudpud": "AF-pick.up",
    "sanengnengnengneng": "RED-look", "sanengnengnengnenghan": "RED-look-HAN",
})

ANCHOR_KEYS.update(EXTRA_LEX)

def normalize_gloss(text, is_aux_tsou=False):
    # Convert NTU infix angle brackets <AF>, <PF>, <RED> to prefix-style before base norm
    pre = re.sub(r"<(AF|PF|RED|CA|UM|IN)>", r"\1-", str(text))
    res = normalize_leipzig_base(pre, apply_gram_tags=True)
    ami_map = {
        "exist": "EXIST",
        "AV": "AF",
        "PV": "PF",
        "OV": "IF",
        "LV": "LF",
        "ACTOR": "AF",
        "PATIENT": "PF",
        "R.AF": "AF",
        "R.NAF": "PF",
        "AUX.AF": "AF",
        "AUX.NAF": "PF",
        "BN": "NOM",
        "BG": "GEN",
        "FO": "OBL",
        "FT": "TOP",
        "ACC": "OBL",
        "1IPL": "1PL.INCL",
        "1EPL": "1PL.EXCL",
        "FS": "FIL",
        "DM": "FIL",
        "CAUS": "CAU",
    }
    if is_aux_tsou:
        ami_map.update({
            "have": "EXIST", "exist.AF": "EXIST", "EXIST.AF": "EXIST",
            "La": "HAB", "LA": "HAB", "Rl": "REL", "and": "CONJ", "ASP": "PFV",
            "boy": "male", "girl": "female", "ACT-REA": "AF", "ACT": "AF", "ABS": "NOM", "ERG": "GEN", "LIG": "LNK",
        })
    mapped = []
    for t in res.split():
        t = ami_map.get(t, t)
        t = t.replace("1IPL", "1PL.INCL").replace("1EPL", "1PL.EXCL")
        t = re.sub(r"\b(AV|R\.AF|AUX\.AF)-", "AF-", t)
        t = re.sub(r"\b(PV|R\.NAF|AUX\.NAF)-", "PF-", t)
        t = re.sub(r"-(PV|R\.NAF|AUX\.NAF)\b", "-PF", t)
        t = re.sub(r"\bCAUS-", "CAU-", t)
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
        if w in {"e", "eh", "ehm"}:
            insert_at.append((len(clean_toks), "FIL"))
        else:
            clean_toks.append(w)
    return " ".join(clean_toks), insert_at


def ami_lookup_hints(trans, lex_dict, max_hints=24):
    """Glottal-aware Amis dictionary lookup avoiding function-word homograph corruption."""
    exact = lex_dict["exact"] if isinstance(lex_dict, dict) and "exact" in lex_dict else lex_dict
    stems = {k: v for k, v in exact.items() if len(k) >= 4 and k not in AMIS_CLOSED_CLASS}
    hints, seen = [], set()
    for raw_tok in str(trans).split():
        tok = raw_tok.strip(".,?!\"—:;()^_")
        if not tok or tok in {"e", "XX"}:
            continue
        tl = tok.lower()
        if tl in seen:
            continue
        hit = AMIS_CLOSED_CLASS.get(tl) or exact.get(tl) or exact.get(tl.strip("'"))
        # Only strip affixes on content words (len >= 6) so short words never hit false homographs
        if not hit and len(tl) >= 6:
            stem = re.sub(r"^(mi|ma|pa|ni|sa|ka|la)", "", tl)
            stem = re.sub(r"(tu|an|en|ay|han)$", "", stem)
            if len(stem) >= 4 and stem not in AMIS_CLOSED_CLASS:
                hit = exact.get(stem)
        if not hit and len(tl) >= 6:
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
    target_gcs = [gc] + CONFIG.get("extra_gcs", [])
    lang_dev = pd.read_csv(CONFIG["dev_path"]).reset_index(drop=True)
    dev_texts = set(lang_dev["transcription"].apply(norm_clean))

    frames = []
    ntu_safe_path = "resources/phase_2/ntu_stories_strict_safe_igt.csv"
    if os.path.exists(ntu_safe_path):
        ntu_df = pd.read_csv(ntu_safe_path)
        ntu_sub = ntu_df[
            ntu_df["glottocode"] == gc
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
    lang_train["glosses"] = lang_train.apply(lambda r: normalize_gloss(r["glosses"], is_aux_tsou=(r["glottocode"] != gc)), axis=1)

    # Select test-matched OOD set from native Amis rows BEFORE upsampling
    native_ami = lang_train[lang_train["glottocode"] == gc].copy()
    ood_df = select_test_matched_ood(
        native_ami,
        "data/phase_3/new_set/new_set_test.csv",
        [gc],
        ood_n=12,
    ).reset_index(drop=True)
    ood_texts = set(ood_df["clean_t"])
    lang_train = lang_train[~lang_train["clean_t"].isin(ood_texts)].reset_index(drop=True)



    pbc_sents, _ = parse_conllu(CONFIG["conllu"])
    man_sents, man_lex = parse_conllu(CONFIG["manual_conllu"])
    pbc_sents = {**pbc_sents, **man_sents}

    base_dict = extract_pmi_lexicon(pbc_sents)
    base_dict.update(man_lex)
    base_dict.update(load_amis_mandarin_lexicon())
    base_dict.update({
        k: v
        for k, v in parse_cldf_lexicon("resources/phase_2/acd_cldf", gc).items()
        if not any(bad in v.lower() for bad in ("prefix", "suffix", "morpheme", "%"))
    })
    base_dict = {k: normalize_gloss(v) for k, v in base_dict.items()}
    base_dict.update(AMIS_CLOSED_CLASS)

    from .common import extract_igt_lexicon
    merged_extra = {**EXTRA_LEX, **AMIS_CLOSED_CLASS}
    train_only_native = lang_train[lang_train["glottocode"] == gc].drop_duplicates(subset=["clean_t"])
    igt_lex = {k: normalize_gloss(v) for k, v in extract_igt_lexicon(train_only_native).items()}
    base_dict.update(igt_lex)
    base_dict.update(merged_extra)
    raw_lex = load_merged_lex([gc], base_dict, normalize_gloss, merged_extra, CONFIG["conllu"])
    train_lex = dict(raw_lex)
    eval_lex = dict(raw_lex)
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
    hints = ami_lookup_hints(trans, lex_dict) if use_lang == CONFIG["lang_name"] else []

    eff_dropout = dropout_p
    if eff_dropout == 0.0 and isinstance(lex_dict, dict) and len(lex_dict) < 2900:
        eff_dropout = 0.20
    if eff_dropout > 0.0 and hints:
        local_rng = rng
        if local_rng is None:
            seed = int(hashlib.md5(trans.encode("utf-8")).hexdigest()[:8], 16)
            local_rng = random.Random(seed)
        hints = [h for h in hints if local_rng.random() > eff_dropout]

    prompt = f"Provide the glosses for the following transcription in {use_lang}: {trans}"
    if eng:
        prompt += f" | Translation: {eng}"
    if hints:
        prompt += f" | Dict: {'; '.join(hints)}"
    return prompt


AMIS_SAFE_LOCKS = {
    **AMIS_CLOSED_CLASS,
    "lusay": "fruit.tree", "kuliciw": "bike", "kurisiw": "bike",
    "takula'": "frog",
    "takula": "frog", "falucu": "heart", "miceli": "AF-call", "miceli'": "AF-call",
    "pung": "hole", "kafuti": "sleep", "suta": "ground", "laluma": "inside",
    "alaan": "take-AN", "alahan": "take-HAN", "pipitpit": "RED-pluck", "pipitpitan": "RED-pluck-AN",
    "ma'an": "1SG.GEN", "ongcuy": "rock", "ayam": "bird", "polo": "ten",
    "cingranan": "3SG.OBL", "makuay": "1SG.GEN-AY", "mipudpud": "AF-pick.up",
    "sanengnengnengneng": "RED-look", "sanengnengnengnenghan": "RED-look-HAN", "takula": "frog", "wacu": "dog", "talid": "bottle",
    "minukay": "AF-go.home", "haci": "fruit", "wa'ay": "foot", "lalan": "road",
}

def postprocess(raw_t, pred_gloss, pause_pos):
    clean_t, auto_pauses = strip_and_track_pauses(raw_t)
    use_pauses = pause_pos if pause_pos else auto_pauses
    t_toks = clean_t.split()
    p_toks = [t for t in normalize_gloss(pred_gloss).split() if t not in {"FIL", "DM"}]

    exact_align = len(p_toks) == len(t_toks)
    out = []
    for idx, pt in enumerate(p_toks):
        wt = t_toks[idx].lower() if idx < len(t_toks) else ""
        pt = re.sub(r">-", ">", pt)
        pt = re.sub(r"\bCAUS-", "CAU-", pt)
        pt = re.sub(r"\.(PF|AF|PFV)\b", r"-\1", pt)
        if exact_align and wt in AMIS_SAFE_LOCKS:
            pt = AMIS_SAFE_LOCKS[wt]
        else:
            prose_fix = {"ACC": "OBL", "in": "LOC", "and": "LNK", "A": "LNK", "3PL": "3PL.NOM", "3SG": "3SG.NOM"}
            pt = prose_fix.get(pt, pt)
            if exact_align and wt.endswith("tu") and len(wt) >= 5 and "=PFV" not in pt and not pt.endswith("-PFV"):
                pt = f"{pt}=PFV"
        out.append(pt)
    return reinsert_pauses(" ".join(out), use_pauses, CONFIG["pause_tag"])

import os
import re
import pandas as pd
from src import fix_punct_spacing, norm
from .common import clean_surface_trn, load_merged_lex

CONFIG = {
    "glottocode": "japh1234",
    "test_glottocodes": ["japh1234"],
    "lang_name": "Japhug",
    "short": "jya",
    "local_train": "data/phase_2/japhug/train_japhug.csv",
    "dev_path": "data/phase_2/japhug/dev_japhug.csv",
    "pretrain_epochs": 2,
    "pretrain_batch": 4,
    "pretrain_accum": 4,
    "epochs": 4,
    "batch_size": 4,
    "grad_accum": 4,
    "max_src_len": 448,
    "max_tgt_len": 256,
    "max_train_rows": 3500,
    "pause_tag": None,
    "save_dir": "models/glosslm_jya_v2",
    "merged_lexicon": "resources/phase_2/jya_merged_lexicon.json",
}

EXTRA_LEX = {
    "tɕe": "LNK", "kɯki": "this", "ki": "this", "nɯ": "DEM", "ŋu": "be",
    "tuwɣstu": "tie", "nɯnɯ": "DEM", "qʰe": "push", "ra": "have.to",
    "ɯsqar": "warp.crossing", "kɯfse": "be.like", "kɯ": "ERG", "ɣɯ": "GEN",
    "ma": "NEG", "kutɕu": "pointy.part", "ɯkɯki": "this", "li": "again",
    "rmi": "person", "ci": "one", "nɤkinɯ": "that", "tukɯti": "say",
    "kɤtaʁ": "weave", "ri": "thread", "kuwɣlɤt": "pick", "nɤki": "that",
    "ɲɯŋu": "be", "ɯkɯkɯki": "this", "ɕnat": "heddle", "ʑo": "EMPH",
    "tufse": "be.like", "kɤrɯm": "ply", "kɯra": "plank", "pɕoʁ": "notch",
    "tɕendɤre": "and.then", "kɯkɯra": "plank", "tʰaχɕa": "shed.stick",
    "nɯra": "upper.heddle", "ɯmdoʁ": "colour", "ɕti": "be.AFF",
    "kɯɲaʁ": "black", "zgrɯl": "axis.stick", "ɯβra": "turn",
    "iɕqʰa": "lower.heddle", "tʰi": "just.before", "nɤ": "DEM",
    "kukutɕu": "warp.beam", "kɤpɣo": "spin", "tʰaʁmu": "weft.beater",
    "tɤri": "thread", "ɯpa": "turn", "pɯŋu": "be", "pa": "turn",
    "ʁɟa": "green", "tɤŋu": "be", "ɯχto": "go.up", "tɯtaʁ": "weave",
    "ɲɯwɣrʁe": "put.in", "ɯstu": "tight", "nɯtɕu": "tight", "ɯjlɤβ": "weft",
}

ANCHOR_KEYS = set(EXTRA_LEX)


def jph_ipa_to_jacques(s):
    s = str(s).lower().strip(".,?!\"'—:;()^_/")
    for src_ch, dst_ch in [
        ("tɕ", "tc"), ("dʑ", "dz"), ("ɯ", "w"), ("ɤ", "a"), ("ɣ", "g"),
        ("ŋ", "n"), ("ɲ", "j"), ("ɕ", "c"), ("ʑ", "z"), ("ʁ", "r"),
        ("β", "v"), ("χ", "x"), ("ʰ", "h"), ("ɟ", "r"),
    ]:
        s = s.replace(src_ch, dst_ch)
    return s


def normalize_gloss(text):
    return fix_punct_spacing(" ".join(norm(text).split()))


def build_data(glosslm_df, polygloss_df):
    gc, lang = CONFIG["glottocode"], CONFIG["lang_name"]
    lang_dev = pd.read_csv(CONFIG["dev_path"]).reset_index(drop=True)
    dev_texts = set(lang_dev["transcription"].apply(norm))

    frames = []
    if CONFIG["local_train"] and os.path.exists(CONFIG["local_train"]):
        loc_df = pd.read_csv(CONFIG["local_train"])[
            ["transcription", "glosses", "translation"]
        ].copy()
        loc_df["glottocode"] = gc
        loc_df["language"] = lang
        frames.append(loc_df)

    for cdf in [glosslm_df, polygloss_df]:
        sub = cdf[cdf["glottocode"] == gc][
            ["glottocode", "language", "transcription", "glosses", "translation"]
        ].copy()
        frames.append(sub)

    lang_train = (
        pd.concat(frames, ignore_index=True)
        .dropna(subset=["transcription", "glosses"])
        .copy()
    )
    lang_train["transcription"] = lang_train["transcription"].apply(
        lambda s: clean_surface_trn(s).replace("-", "").replace("=", "")
    )
    lang_train["clean_t"] = lang_train["transcription"].apply(norm)
    lang_train = (
        lang_train[~lang_train["clean_t"].isin(dev_texts)]
        .drop_duplicates(subset=["clean_t"])
        .reset_index(drop=True)
    )

    native_all = (
        pd.concat([lang_train, lang_dev], ignore_index=True)
        .drop_duplicates(subset=["transcription"])
        .reset_index(drop=True)
    )
    train_pool = native_all.iloc[:-200].reset_index(drop=True)
    ood_df = native_all.iloc[-200:].reset_index(drop=True)

    merged = load_merged_lex([gc], {}, normalize_gloss, EXTRA_LEX)
    for _, r in train_pool.iterrows():
        tws = norm(r["transcription"]).split()
        gws = normalize_gloss(r["glosses"]).split()
        if len(tws) == len(gws):
            for tw, gw in zip(tws, gws):
                w = tw.lower().strip(".,?!\"'—:;()^_/")
                if w and gw not in {"UNK", "***"}:
                    merged.setdefault(w, gw)
    fuzzy = {}
    for k, v in merged.items():
        fuzzy.setdefault(jph_ipa_to_jacques(k), v)
    lex_bundle = {"exact": merged, "fuzzy": fuzzy}
    return train_pool, lang_dev.iloc[:200].reset_index(drop=True), ood_df, {}, lex_bundle, lex_bundle


def make_src(row, lex_dict, dropout_p=0.0, rng=None):
    exact_lex, fuzzy_lex = lex_dict["exact"], lex_dict["fuzzy"]
    stems = {k: v for k, v in fuzzy_lex.items() if len(k) >= 3}
    trans = clean_surface_trn(row["transcription"])
    eng = norm(row["translation"])
    hints, seen = [], set()
    for raw_w in re.findall(r"[^\s.,?!\"'—:;()\[\]{}<>^_/]+", trans):
        w = raw_w.strip("-")
        wl = w.lower()
        if len(wl) < 1 or wl in seen:
            continue
        seen.add(wl)
        if dropout_p > 0.0 and rng is not None and rng.random() < dropout_p:
            continue
        if wl in exact_lex:
            hints.append(f"{w}={exact_lex[wl]}")
            if len(hints) >= 16:
                break
            continue
        wf = jph_ipa_to_jacques(wl)
        cands = [wf]
        j_pat = r"^(pjwwg|pjwkwa|pjwsw|pjw|kwwg|twwg|nwwg|pwwg|mwwg|kw|tw|nw|pw|mw|wg|mag|zo|jw|sw|gw|cw|lw|rw|ww|a|ta|na|ka|pa|ma|sa|ga)-?"
        cur_p = wf
        for _ in range(3):
            nxt_p = re.sub(j_pat, "", cur_p)
            if len(nxt_p) >= 3 and nxt_p != cur_p:
                cands.append(nxt_p)
                cur_p = nxt_p
            else:
                break
        hit = next((fuzzy_lex[c] for c in cands if c in fuzzy_lex), None)
        if not hit:
            for c in cands:
                best = max((s for s in stems if c.startswith(s) and len(s) >= 3), key=len, default="")
                if best:
                    hit = stems[best]
                    break
        if hit:
            hints.append(f"{w}={hit}")
        if len(hints) >= 16:
            break
    prompt = f"Provide the glosses for the following transcription in {CONFIG['lang_name']}: {trans}"
    if eng:
        prompt += f" | Translation: {eng}"
    if hints:
        prompt += f" | Dict: {'; '.join(hints)}"
    return prompt


def postprocess(raw_t, pred_gloss, pause_pos):
    return normalize_gloss(pred_gloss)

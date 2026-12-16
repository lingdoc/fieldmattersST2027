import random
import re
import os
import unicodedata
import pandas as pd
from src import fix_punct_spacing, norm, norm_clean


def strip_diacritics(s):
    return "".join(
        ch for ch in unicodedata.normalize("NFD", str(s)) if unicodedata.category(ch) != "Mn"
    )


def build_stage1_pretrain(mod, lex, pbc_sents):
    if hasattr(mod, "build_pretrain"):
        return mod.build_pretrain(lex, pbc_sents)
    lang = mod.CONFIG["lang_name"]
    pretrain_src, pretrain_tgt = [], []
    for w, g in list(lex.items())[:4000]:
        pretrain_src.append(f"Define {lang}: {w}")
        pretrain_tgt.append(g)
    for src_s, eng_s in list(pbc_sents.values())[:2500]:
        pretrain_src.append(f"Translate {lang}: {src_s}")
        pretrain_tgt.append(eng_s)
    return (pretrain_src, pretrain_tgt), 5e-5, 2


def make_existing_src(mod, row, lex, dropout_p=0.0):
    cfg = mod.CONFIG
    gc, lang = cfg["glottocode"], cfg["lang_name"]
    raw_t = (
        norm(row["transcription"]).replace("-", "")
        if cfg.get("strip_hyphens", False)
        else norm(row["transcription"])
    )
    trans = " ".join(raw_t.split())
    eng = norm(row["translation"])
    hints = mod.lookup_hints(trans, lex, max_hints=14)
    if dropout_p > 0.0 and hints:
        hints = [h for h in hints if random.random() > dropout_p]
    prompt = f"Provide the glosses for the following transcription in {lang}: {trans}"
    if eng:
        prompt += f" | Translation: {eng}"
    if hints:
        prompt += f" | Dict: {'; '.join(hints)}"
    return prompt


def postprocess_phase1(mod, raw_t, pred):
    p = fix_punct_spacing(" ".join(norm(pred).split()))
    if hasattr(mod, "postprocess"):
        p = mod.postprocess(raw_t, p)
    return p

def select_test_matched_ood(lang_train_df, test_csv_path, test_gcs, ood_n=30):
    """Selects OOD validation rows matching Phase 3 test segmentation & vocabulary distribution."""
    if ood_n <= 0 or len(lang_train_df) <= ood_n + 20 or not os.path.exists(test_csv_path):
        return lang_train_df.iloc[-ood_n:].copy() if ood_n > 0 else lang_train_df.iloc[0:0].copy()

    tdf = pd.read_csv(test_csv_path)
    tsub = tdf[tdf["glottocode"].isin(test_gcs)]["transcription"].dropna()
    if len(tsub) == 0:
        return lang_train_df.iloc[-ood_n:].copy()

    test_vocab = set()
    seg_flags = []
    for t in tsub:
        s = str(t)
        seg_flags.append(1 if ("-" in s or "=" in s) else 0)
        for w in norm_clean(s).lower().split():
            w = w.strip(".,?!\"'—:;()[]{}<>")
            if len(w) >= 2:
                test_vocab.add(w)
    test_is_seg = (sum(seg_flags) / len(seg_flags)) > 0.35

    scores = []
    for idx, r in lang_train_df.iterrows():
        s = str(r.get("transcription", ""))
        row_is_seg = ("-" in s or "=" in s)
        words = [w.strip(".,?!\"'—:;()[]{}<>") for w in norm_clean(s).lower().split()]
        words = [w for w in words if len(w) >= 2]
        ov = len(set(words) & test_vocab) / max(1, len(words))
        seg_bonus = 0.5 if (row_is_seg == test_is_seg) else 0.0
        scores.append((ov + seg_bonus, idx))

    scores.sort(key=lambda x: (-x[0], x[1]))
    chosen_idx = sorted([idx for _, idx in scores[:ood_n]])
    return lang_train_df.loc[chosen_idx].copy()

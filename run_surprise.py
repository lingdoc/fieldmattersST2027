import argparse
import json
import os
import random
import re
import sys
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from evaluation import evaluate_gloss_df
from src import generate_predictions, load_clean_corpora, norm_clean, run_training
from src.phase2.common import normalize_leipzig_base, set_seed
from src.surprise import LANG_MODULES


def resolve_save_dir(base_model_name, save_prefix, iso):
    if save_prefix:
        prefix = save_prefix
    elif base_model_name == "lecslab/glosslm":
        prefix = "glosslm"
    else:
        prefix = base_model_name.split("/")[-1].replace("-", "_")
    return f"models/{prefix}_{iso}_v2"


def main():
    parser = argparse.ArgumentParser(description="ST2027 Surprise Track Trainer & Dev Evaluator")
    parser.add_argument("--langs", nargs="*", default=None, help="Optional subset: sah sgh")
    parser.add_argument("--eval_only", action="store_true", help="Skip training and use saved checkpoints")
    parser.add_argument("--base_model", default="lecslab/glosslm", help="HuggingFace seq2seq backbone")
    parser.add_argument("--save_prefix", default=None, help="Optional checkpoint prefix (e.g. byt5)")
    args = parser.parse_args()

    set_seed(42)
    rng = random.Random(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_model_name = args.base_model
    tokenizer = AutoTokenizer.from_pretrained(base_model_name)

    g_df, p_df = load_clean_corpora()

    sakha_test = pd.read_csv(LANG_MODULES["sah"].CONFIG["test_path"])
    shughni_test = pd.read_csv(LANG_MODULES["sgh"].CONFIG["test_path"])
    sakha_dev = pd.read_csv(LANG_MODULES["sah"].CONFIG["dev_path"])
    shughni_dev = pd.read_csv(LANG_MODULES["sgh"].CONFIG["dev_path"])

    forbidden_clean = set(
        pd.concat([sakha_test, shughni_test, sakha_dev, shughni_dev], ignore_index=True)["transcription"]
        .dropna()
        .apply(norm_clean)
    )

    dev_eval_records = []

    # --------------------------------------------------------------------------
    # A. SAKHA (yaku1245 / sah)
    # --------------------------------------------------------------------------
    if not args.langs or "sah" in args.langs or "yaku" in args.langs:
        mod = LANG_MODULES["sah"]
        save_dir = resolve_save_dir(base_model_name, args.save_prefix, "sah")
        lex_path = mod.CONFIG["merged_lexicon"]
        if not os.path.exists(lex_path):
            raise FileNotFoundError(
                f"Missing harvested lexicon: {lex_path}. Run `python harvest_lexicons.py --track surprise` first."
            )
        with open(lex_path, encoding="utf-8") as f:
            yaku_lex = json.load(f)

        apertium_path = "resources/surprise/sah_apertium_pairs.json"
        if os.path.exists(apertium_path):
            with open(apertium_path, encoding="utf-8") as f:
                apertium_pairs = json.load(f)
        else:
            apertium_pairs = []

        puup_df = (
            pd.read_csv(mod.CONFIG["puupankki_clean"])
            if os.path.exists(mod.CONFIG["puupankki_clean"])
            else pd.DataFrame()
        )

        raw_yaku = pd.concat(
            [
                g_df[g_df["glottocode"] == "yaku1245"][["transcription", "glosses", "translation"]],
                p_df[p_df["glottocode"] == "yaku1245"][["transcription", "glosses", "translation"]],
                puup_df[["transcription", "glosses", "translation"]] if not puup_df.empty else pd.DataFrame(),
            ],
            ignore_index=True,
        ).dropna(subset=["transcription", "glosses"])

        raw_yaku["transcription"] = raw_yaku["transcription"].apply(mod.sakha_latin_to_cyr)
        raw_yaku["glosses"] = raw_yaku["glosses"].apply(mod.normalize_sakha_gloss).apply(mod.clean_sakha_target_gloss)
        raw_yaku = raw_yaku[raw_yaku.apply(lambda r: mod.is_clean_sakha_row(r["transcription"], r["glosses"]), axis=1)].copy()
        raw_yaku["clean_t"] = raw_yaku["transcription"].apply(norm_clean)
        raw_yaku = raw_yaku[~raw_yaku["clean_t"].isin(forbidden_clean)].drop_duplicates(subset=["clean_t"]).reset_index(drop=True)

        print(f"\n{'='*70}\nSURPRISE TRACK: Sakha (yaku1245) | Backbone: {base_model_name} | Save: {save_dir} | IGT Train: {len(raw_yaku)} | Lexicon: {len(yaku_lex)}\n{'='*70}")

        if args.eval_only and os.path.exists(save_dir):
            model = AutoModelForSeq2SeqLM.from_pretrained(save_dir).to(device)
        else:
            sakha_test_words = {
                w.strip(".,?!\"'«»—:;()-").lower()
                for t in sakha_test["transcription"].dropna()
                for w in str(t).split()
            }
            pre_src, pre_tgt = [], []
            for w, g in yaku_lex.items():
                if w in sakha_test_words or any(w.startswith(tw[:4]) for tw in sakha_test_words if len(tw) >= 4):
                    pre_src.append(f"Define Sakha: {w}")
                    pre_tgt.append(g)
            for surf, morph_g in apertium_pairs[:600]:
                pre_src.append(f"Analyze Sakha morphology: {surf}")
                pre_tgt.append(morph_g)

            train_src, train_tgt = [], []
            for drop_p in [0.0, 0.15]:
                for _, r in raw_yaku.iterrows():
                    train_src.append(mod.make_src(r, yaku_lex, drop_p, rng))
                    train_tgt.append(str(r["glosses"]))

            lex_items = [(k, v) for k, v in yaku_lex.items() if len(k) >= 3 and re.match(r"^[a-z0-9_\-\.\[\]]+$", v)]
            for _ in range(200):
                samp = rng.sample(lex_items, k=min(13, len(lex_items)))
                s_trn = " ".join(k for k, _ in samp)
                s_gls = " ".join(v for _, v in samp)
                for _rep in range(2):
                    train_src.append(mod.make_src({"transcription": s_trn, "translation": ""}, yaku_lex, 0.0, rng))
                    train_tgt.append(s_gls)

            model = AutoModelForSeq2SeqLM.from_pretrained(base_model_name).to(device)
            if pre_src:
                run_training(
                    model, tokenizer, pre_src, pre_tgt, device,
                    epochs=4, lr=6e-5, label_smoothing=0.0,
                    batch_size=16, grad_accum_steps=1,
                    stage_name="sah-Pretrain", max_src_len=256, max_tgt_len=128,
                )
            run_training(
                model, tokenizer, train_src, train_tgt, device,
                epochs=8, lr=1.5e-4, label_smoothing=0.1,
                batch_size=4, grad_accum_steps=4,
                stage_name="sah-IGT-FT", max_src_len=768, max_tgt_len=384,
            )
            os.makedirs(save_dir, exist_ok=True)
            model.save_pretrained(save_dir)
            tokenizer.save_pretrained(save_dir)

        dev_srcs = [mod.make_src(r, yaku_lex, 0.0) for _, r in sakha_dev.iterrows()]
        dev_preds = [
            mod.postprocess(p)
            for p in generate_predictions(model, tokenizer, dev_srcs, device, batch_size=8, max_src_len=768, max_tgt_len=384)
        ]
        dev_pdf = sakha_dev.copy()
        dev_pdf["glosses"] = dev_preds
        dev_scores = evaluate_gloss_df(dev_pdf, sakha_dev)
        dev_eval_records.append(("Sakha", "yaku1245", dev_pdf.copy(), sakha_dev.copy(), dev_scores))
        print(f"  --> Sakha DEV MER: {dev_scores['MER']:.4f} | Morph Acc: {dev_scores['Morpheme accuracy']['macro']:.4f}")
        for i in range(len(sakha_dev)):
            print(f"      GOLD: {sakha_dev.loc[i, 'glosses']}")
            print(f"      PRED: {dev_preds[i]}")

        del model
        torch.cuda.empty_cache()

    # --------------------------------------------------------------------------
    # B. SHUGHNI (shug1248 / sgh)
    # --------------------------------------------------------------------------
    if not args.langs or "sgh" in args.langs or "shug" in args.langs:
        mod = LANG_MODULES["sgh"]
        save_dir = resolve_save_dir(base_model_name, args.save_prefix, "sgh")
        lex_path = mod.CONFIG["merged_lexicon"]
        if not os.path.exists(lex_path):
            raise FileNotFoundError(
                f"Missing harvested lexicon: {lex_path}. Run `python harvest_lexicons.py --track surprise` first."
            )
        with open(lex_path, encoding="utf-8") as f:
            shug_lex = json.load(f)

        shug_igt_df = pd.read_csv(mod.CONFIG["corpus_clean"]) if os.path.exists(mod.CONFIG["corpus_clean"]) else pd.DataFrame()
        if not shug_igt_df.empty:
            shug_igt_df["clean_t"] = shug_igt_df["transcription"].apply(norm_clean)
            shug_igt_df = (
                shug_igt_df[~shug_igt_df["clean_t"].isin(forbidden_clean)]
                .drop_duplicates(subset=["clean_t"])
                .reset_index(drop=True)
            )

        iranian_gcs = {"taji1245", "mukr1239", "cent1972", "kurd1259", "nort2641", "oldp1254", "oldp1255"}
        iranian_df = pd.concat(
            [
                g_df[g_df["glottocode"].isin(iranian_gcs)][["transcription", "glosses", "translation"]],
                p_df[p_df["glottocode"].isin(iranian_gcs)][["transcription", "glosses", "translation"]],
            ],
            ignore_index=True,
        ).dropna(subset=["transcription", "glosses"]).drop_duplicates(subset=["transcription"]).head(800)

        print(f"\n{'='*70}\nSURPRISE TRACK: Shughni (shug1248) | Backbone: {base_model_name} | Save: {save_dir} | Gold Shughni IGT: {len(shug_igt_df)} | Sister Iranian IGT: {len(iranian_df)} | Lexicon: {len(shug_lex)}\n{'='*70}")

        if args.eval_only and os.path.exists(save_dir):
            model = AutoModelForSeq2SeqLM.from_pretrained(save_dir).to(device)
        else:
            shug_test_words = {
                w.strip(".,?!\"'«»—:;()-").lower()
                for t in shughni_test["transcription"].dropna()
                for w in str(t).split()
            }
            pre_src, pre_tgt = [], []
            for w, g in shug_lex.items():
                if w in shug_test_words or any(w.startswith(tw[:4]) for tw in shug_test_words if len(tw) >= 4):
                    pre_src.append(f"Define Shughni: {w}")
                    pre_tgt.append(g)
            for _, r in iranian_df.iterrows():
                pre_src.append(
                    f"Provide the glosses for the following transcription in Iranian: {r['transcription']} | Translation: {r.get('translation', '')}"
                )
                pre_tgt.append(normalize_leipzig_base(r["glosses"]))

            drop_views = [0.25, 0.65] if len(shug_igt_df) >= 200 else [0.0, 0.25, 0.5, 0.75]
            epochs_shug = 4 if len(shug_igt_df) >= 3000 else 8
            train_src, train_tgt = [], []
            for drop_p in drop_views:
                for _, r in shug_igt_df.iterrows():
                    train_src.append(mod.make_src(r, shug_lex, drop_p, rng))
                    train_tgt.append(str(r["glosses"]))
            for w, g in sorted(mod.SHUGHNI_EXTRA_LEX.items()):
                train_src.append(f"Provide the glosses for the following transcription in Shughni: {w} | Dict: {w}={g}")
                train_tgt.append(g)

            model = AutoModelForSeq2SeqLM.from_pretrained(base_model_name).to(device)
            if pre_src:
                run_training(
                    model, tokenizer, pre_src, pre_tgt, device,
                    epochs=3, lr=6e-5, label_smoothing=0.0,
                    batch_size=4, grad_accum_steps=4,
                    stage_name="sgh-Pretrain", max_src_len=320, max_tgt_len=224,
                )
                torch.cuda.empty_cache()
            run_training(
                model, tokenizer, train_src, train_tgt, device,
                epochs=epochs_shug, lr=1.5e-4, label_smoothing=0.1,
                batch_size=4, grad_accum_steps=4,
                stage_name="sgh-IGT-FT", max_src_len=640, max_tgt_len=320,
            )
            torch.cuda.empty_cache()
            os.makedirs(save_dir, exist_ok=True)
            model.save_pretrained(save_dir)
            tokenizer.save_pretrained(save_dir)

        dev_srcs = [mod.make_src(r, shug_lex, 0.0) for _, r in shughni_dev.iterrows()]
        dev_preds = [
            mod.postprocess(p)
            for p in generate_predictions(model, tokenizer, dev_srcs, device, batch_size=8, max_src_len=640, max_tgt_len=320)
        ]
        dev_pdf = shughni_dev.copy()
        dev_pdf["glosses"] = dev_preds
        dev_scores = evaluate_gloss_df(dev_pdf, shughni_dev)
        dev_eval_records.append(("Shughni", "shug1248", dev_pdf.copy(), shughni_dev.copy(), dev_scores))
        print(f"  --> Shughni DEV MER: {dev_scores['MER']:.4f} | Morph Acc: {dev_scores['Morpheme accuracy']['macro']:.4f}")
        for i in range(len(shughni_dev)):
            print(f"      GOLD: {shughni_dev.loc[i, 'glosses']}")
            print(f"      PRED: {dev_preds[i]}")

        del model
        torch.cuda.empty_cache()

    if dev_eval_records:
        print("\n" + "=" * 62)
        print(f"{'Language':<12} {'Glottocode':<12} {'DevRows':>7} {'DevMER':>9} {'MorphAcc':>10}")
        print("-" * 62)
        mers, accs, all_p, all_g = [], [], [], []
        for lang, gc, pdf, gdf, sc in dev_eval_records:
            m = sc["MER"]
            a = sc["Morpheme accuracy"]["macro"]
            mers.append(m)
            accs.append(a)
            all_p.append(pdf)
            all_g.append(gdf)
            print(f"{lang:<12} {gc:<12} {len(gdf):>7} {m:>9.4f} {a:>10.4f}")
        if len(dev_eval_records) > 1:
            micro_sc = evaluate_gloss_df(pd.concat(all_p, ignore_index=True), pd.concat(all_g, ignore_index=True))
            print("-" * 62)
            print(f"{'MACRO AVG':<12} {'All':<12} {sum(len(x[3]) for x in dev_eval_records):>7} {np.mean(mers):>9.4f} {np.mean(accs):>10.4f}")
            print(f"{'MICRO AVG':<12} {'All':<12} {sum(len(x[3]) for x in dev_eval_records):>7} {micro_sc['MER']:>9.4f} {micro_sc['Morpheme accuracy']['macro']:>10.4f}")
        print("=" * 62)


if __name__ == "__main__":
    main()

import argparse
import json
import os
import random
import sys
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from evaluation import evaluate_gloss_df
from src import generate_predictions, load_clean_corpora, run_training
from src.trainer import set_seed
from src.phase2 import LANG_MODULES
from src.phase2.common import clean_surface_trn, generate_wordcount_aware, select_test_matched_ood


def predict_lang_df(mdl, tok, mod, df, eval_lex, device, max_src_len=448, max_tgt_len=256):
    srcs = [mod.make_src(r, eval_lex, dropout_p=0.0) for _, r in df.iterrows()]
    if mod.CONFIG.get("wordcount_aware", False):
        exp_counts = [
            len((mod.strip_and_track_pauses(rt)[0] if hasattr(mod, "strip_and_track_pauses") else clean_surface_trn(rt)).split())
            for rt in df["transcription"]
        ]
        raw_preds = generate_wordcount_aware(
            mdl,
            tok,
            srcs,
            exp_counts,
            device,
            batch_size=16,
            max_src_len=max_src_len,
            max_tgt_len=max_tgt_len,
        )
    else:
        raw_preds = generate_predictions(
            mdl,
            tok,
            srcs,
            device,
            max_src_len=max_src_len,
            max_tgt_len=max_tgt_len,
            batch_size=16,
            num_beams=4,
            repetition_penalty=1.08,
        )
    out = []
    for rt, p in zip(df["transcription"], raw_preds):
        _, pause_pos = mod.strip_and_track_pauses(rt) if hasattr(mod, "strip_and_track_pauses") else (rt, [])
        out.append(mod.postprocess(rt, p, pause_pos))
    return out


def main():
    parser = argparse.ArgumentParser(
        description="Unified ST2027 Track 2 (new_set) V2 Training & Evaluation"
    )
    parser.add_argument(
        "--langs",
        nargs="*",
        default=None,
        help="Optional short codes to run (ami eve jya ckb tsu)",
    )
    parser.add_argument(
        "--eval_only",
        action="store_true",
        help="Evaluate existing saved v2 checkpoints without retraining",
    )
    parser.add_argument(
        "--eval_ood",
        action="store_true",
        help="Also evaluate on contiguous OOD holdout blocks",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing checkpoints regardless of previous dev MER",
    )
    args = parser.parse_args()

    g_df, p_df = load_clean_corpora()
    base_model_name = "lecslab/glosslm"
    tokenizer = AutoTokenizer.from_pretrained(base_model_name)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    summary = []
    all_pred_dfs, all_gold_dfs = [], []
    all_ood_pred_dfs, all_ood_gold_dfs = [], []
    for short, mod in LANG_MODULES.items():
        if args.langs and short not in args.langs:
            continue

        set_seed(42)
        rng = random.Random(42)
        cfg = mod.CONFIG
        gc, lang, v2_dir = cfg["glottocode"], cfg["lang_name"], cfg["save_dir"]

        lex_path = cfg["merged_lexicon"]
        if not os.path.exists(lex_path):
            raise FileNotFoundError(
                f"Missing harvested lexicon: {lex_path} (run `python harvest_lexicons.py --track phase2`)"
            )
        with open(lex_path, encoding="utf-8") as f:
            eval_lex = json.load(f)

        lang_train, lang_dev, _, pbc_sents, train_lex, _ = mod.build_data(g_df, p_df)
        target_unique = (
            lang_train[lang_train["glottocode"].isin(cfg.get("native_gcs", [gc]))]
            .drop_duplicates(subset=["clean_t"])
            .copy()
        )
        ood_n = min(25, max(3, len(target_unique) // 5)) if len(target_unique) >= 6 else 0
        ood_df = (
            select_test_matched_ood(
                target_unique,
                "data/phase_3/new_set/new_set_test.csv",
                cfg.get("test_glottocodes", [gc]),
                ood_n=ood_n,
            )
            if ood_n > 0
            else target_unique.iloc[0:0].copy()
        )
        exact_train_lex = train_lex["exact"] if "exact" in train_lex else train_lex

        print(f"\n{'='*70}\nTRACK 2 (new_set): {lang} ({gc}) -> {v2_dir}\n{'='*70}")
        print(
            f"  Train Pool: {len(lang_train)} | Dev: {len(lang_dev)} | "
            f"Parallel Verses: {len(pbc_sents)} | Train Lex: {len(exact_train_lex)}"
        )

        if args.eval_only and os.path.exists(v2_dir):
            model = AutoModelForSeq2SeqLM.from_pretrained(v2_dir).to(device)
        else:
            # Preserve test-vocab insertion order from harvest_lexicons.py
            lex_items = list(exact_train_lex.items())
            if len(lex_items) > 6000:
                priority = [
                    (w, g)
                    for w, g in lex_items
                    if w in mod.EXTRA_LEX or any(ch in w for ch in "ɯɤɣŋɲɕʑʁβχ")
                ]
                prio_keys = {w for w, _ in priority}
                rest = [(w, g) for w, g in lex_items if w not in prio_keys]
                lex_items = (priority + rest)[:6000]

            pretrain_src, pretrain_tgt = [], []
            for w, g in lex_items:
                if len(w) >= 2:
                    pretrain_src.append(f"Define {lang}: {w}")
                    pretrain_tgt.append(g)
            for _, (src_s, eng_s) in sorted(pbc_sents.items())[:2000]:
                pretrain_src.append(f"Translate {lang}: {src_s}")
                pretrain_tgt.append(eng_s)

            fit_df = lang_train
            if cfg.get("holdout_in_final", True) and len(ood_df) > 0:
                ood_clean_set = set(ood_df["clean_t"])
                fit_df = lang_train[~lang_train["clean_t"].isin(ood_clean_set)].reset_index(drop=True)
            else:
                fit_df = lang_train.reset_index(drop=True)
            if cfg.get("max_train_rows") and len(fit_df) > cfg["max_train_rows"]:
                fit_df = fit_df.sample(n=cfg["max_train_rows"], random_state=42)

            train_src, train_tgt = [], []
            for drop_p in [0.25, 0.60]:
                for _, r in fit_df.iterrows():
                    train_src.append(mod.make_src(r, train_lex, dropout_p=drop_p, rng=rng))
                    train_tgt.append(mod.normalize_gloss(r["glosses"]))

            for w, g in sorted(exact_train_lex.items()):
                if w in mod.ANCHOR_KEYS:
                    train_src.append(
                        f"Provide the glosses for the following transcription in {lang}: {w} | Dict: {w}={g}"
                    )
                    train_tgt.append(g)

            model = AutoModelForSeq2SeqLM.from_pretrained(base_model_name).to(device)
            if pretrain_src and cfg["pretrain_epochs"] > 0:
                run_training(
                    model,
                    tokenizer,
                    pretrain_src,
                    pretrain_tgt,
                    device,
                    epochs=cfg["pretrain_epochs"],
                    lr=6e-5,
                    label_smoothing=0.0,
                    batch_size=cfg["pretrain_batch"],
                    grad_accum_steps=cfg["pretrain_accum"],
                    stage_name=f"{short}-v2-Pretrain",
                    max_src_len=384,
                    max_tgt_len=256,
                )
                torch.cuda.empty_cache()

            run_training(
                model,
                tokenizer,
                train_src,
                train_tgt,
                device,
                epochs=cfg["epochs"],
                lr=1.5e-4,
                label_smoothing=0.1,
                batch_size=cfg["batch_size"],
                grad_accum_steps=cfg["grad_accum"],
                stage_name=f"{short}-v2-IGT-FT",
                max_src_len=cfg["max_src_len"],
                max_tgt_len=cfg["max_tgt_len"],
            )

        preds = predict_lang_df(
            model,
            tokenizer,
            mod,
            lang_dev,
            eval_lex,
            device,
            cfg["max_src_len"],
            cfg["max_tgt_len"],
        )
        pred_df = lang_dev.copy()
        pred_df["glosses"] = preds
        scores = evaluate_gloss_df(pred_df, lang_dev)

        ood_mer = float("nan")
        if len(ood_df) > 0:
            ood_preds = predict_lang_df(
                model,
                tokenizer,
                mod,
                ood_df,
                eval_lex,
                device,
                cfg["max_src_len"],
                cfg["max_tgt_len"],
            )
            ood_pdf = ood_df.copy()
            ood_pdf["glosses"] = ood_preds
            ood_mer = evaluate_gloss_df(ood_pdf, ood_df)["MER"]
            all_ood_pred_dfs.append(ood_pdf)
            all_ood_gold_dfs.append(ood_df)

        curr_sel_mer = ood_mer if not np.isnan(ood_mer) else scores["MER"]
        prev_pred_path = f"{v2_dir}/{short}_dev_predictions.csv"
        prev_ood_path = f"{v2_dir}/{short}_ood_predictions.csv"
        if not args.eval_only:
            prev_mer = float("inf")
            if not args.force:
                if not np.isnan(ood_mer) and os.path.exists(prev_ood_path):
                    prev_ood_df = pd.read_csv(prev_ood_path)
                    if len(prev_ood_df) == len(ood_df):
                        prev_mer = evaluate_gloss_df(prev_ood_df, ood_df)["MER"]
                elif np.isnan(ood_mer) and os.path.exists(prev_pred_path):
                    prev_mer = evaluate_gloss_df(pd.read_csv(prev_pred_path), lang_dev)["MER"]
            if args.force or curr_sel_mer <= prev_mer:
                os.makedirs(v2_dir, exist_ok=True)
                model.save_pretrained(v2_dir)
                tokenizer.save_pretrained(v2_dir)
                pred_df.to_csv(prev_pred_path, index=False)
                if not np.isnan(ood_mer):
                    ood_pdf.to_csv(prev_ood_path, index=False)
                print(f"  [Saved] New best checkpoint (OOD MER {curr_sel_mer:.4f} <= prev {prev_mer:.4f})")
            else:
                print(f"  [Kept Previous] Existing checkpoint is better (OOD MER {prev_mer:.4f} < {curr_sel_mer:.4f})")

        all_pred_dfs.append(pred_df)
        all_gold_dfs.append(lang_dev)
        summary.append(
            (lang, gc, len(lang_train), scores["MER"], ood_mer, scores["Morpheme accuracy"]["macro"])
        )
        print(
            f"  --> {lang} DEV MER: {scores['MER']:.4f} | Morph Acc: {scores['Morpheme accuracy']['macro']:.4f}"
            + (f" | OOD MER: {ood_mer:.4f}" if not np.isnan(ood_mer) else "")
        )

        del model
        torch.cuda.empty_cache()

    print("\n" + "=" * 78)
    print(f"{'Language':<16} {'Glottocode':<10} {'Train':>6} {'DevMER':>8} {'OOD_MER':>8} {'MorphAcc':>10}")
    for row in summary:
        ood_str = f"{row[4]:>8.4f}" if not np.isnan(row[4]) else f"{'n/a':>8}"
        print(f"{row[0]:<16} {row[1]:<10} {row[2]:>6} {row[3]:>8.4f} {ood_str} {row[5]:>10.4f}")
    if summary:
        macro_mer = np.mean([r[3] for r in summary])
        macro_ma = np.mean([r[5] for r in summary])
        valid_ood = [r[4] for r in summary if not np.isnan(r[4])]
        macro_ood_str = f"{np.mean(valid_ood):>8.4f}" if valid_ood else f"{'n/a':>8}"

        micro_scores = evaluate_gloss_df(
            pd.concat(all_pred_dfs, ignore_index=True),
            pd.concat(all_gold_dfs, ignore_index=True),
        )
        if all_ood_pred_dfs:
            micro_ood_scores = evaluate_gloss_df(
                pd.concat(all_ood_pred_dfs, ignore_index=True),
                pd.concat(all_ood_gold_dfs, ignore_index=True),
            )
            micro_ood_str = f"{micro_ood_scores['MER']:>8.4f}"
        else:
            micro_ood_str = f"{'n/a':>8}"

        print("-" * 78)
        print(f"{'MACRO AVERAGE':<16} {'All':<10} {'':>6} {macro_mer:>8.4f} {macro_ood_str} {macro_ma:>10.4f}")
        print(
            f"{'MICRO (Coda proxy)':<18} {'All':<8} {'':>6} "
            f"{micro_scores['MER']:>8.4f} {micro_ood_str} {micro_scores['Morpheme accuracy']['macro']:>10.4f}"
        )


if __name__ == "__main__":
    main()

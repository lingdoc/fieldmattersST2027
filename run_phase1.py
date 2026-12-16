import argparse
import json
import os
import sys
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from evaluation import evaluate_gloss_df
from src import (
    fix_punct_spacing,
    generate_predictions,
    load_clean_corpora,
    norm,
    norm_clean,
    parse_conllu,
    run_training,
)
from src.trainer import set_seed
from src.phase1 import LANG_MODULES
from src.phase1.common import (
    build_stage1_pretrain,
    make_existing_src,
    postprocess_phase1,
    select_test_matched_ood,
)


def main():
    parser = argparse.ArgumentParser(
        description="Unified ST2027 Track 1 (existing_set) Training & Evaluation"
    )
    parser.add_argument(
        "--langs",
        nargs="*",
        default=None,
        help="Optional short codes to run (ain git lez ntu nyb)",
    )
    parser.add_argument(
        "--eval_only",
        action="store_true",
        help="Evaluate existing saved v2 checkpoints without retraining",
    )
    parser.add_argument(
        "--eval_ood",
        action="store_true",
        help="Hold out contiguous OOD validation slice during training",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing checkpoints regardless of previous dev MER",
    )
    args = parser.parse_args()

    dev_df = pd.read_csv("data/phase_1/st_phase_1_dev.csv")
    glosslm_df, polygloss_df = load_clean_corpora()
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

        cfg = mod.CONFIG
        gc, lang = cfg["glottocode"], cfg["lang_name"]
        v2_dir = cfg["save_dir"]
        print(f"\n{'='*70}\nTRACK 1 (existing_set): {lang} ({gc}) -> {v2_dir}\n{'='*70}")

        lex_path = cfg["merged_lexicon"]
        if not os.path.exists(lex_path):
            raise FileNotFoundError(
                f"Missing harvested lexicon: {lex_path} (run `python harvest_lexicons.py --track phase1`)"
            )
        with open(lex_path, encoding="utf-8") as f:
            lex = json.load(f)

        lang_dev = dev_df[dev_df["glottocode"] == gc].reset_index(drop=True)
        dev_texts = set(lang_dev["transcription"].apply(norm_clean))

        if cfg["corpus_mode"] == "polygloss_wav2gloss":
            raw_train = polygloss_df[
                (polygloss_df["glottocode"] == gc) & (polygloss_df["source"] == "wav2gloss")
            ][["transcription", "glosses", "translation"]]
        else:
            g_sub = glosslm_df[glosslm_df["glottocode"] == gc][["transcription", "glosses", "translation"]]
            p_sub = polygloss_df[polygloss_df["glottocode"] == gc][["transcription", "glosses", "translation"]]
            raw_train = pd.concat([g_sub, p_sub], ignore_index=True)

        lang_train = raw_train.dropna(subset=["transcription", "glosses"]).copy()
        lang_train["clean_t"] = lang_train["transcription"].apply(norm_clean)
        lang_train = (
            lang_train[~lang_train["clean_t"].isin(dev_texts)]
            .drop_duplicates(subset=["clean_t"])
            .reset_index(drop=True)
        )

        pbc_sents, _ = parse_conllu(cfg["conllu"])
        man_sents, _ = parse_conllu(cfg.get("manual_conllu"))
        pbc_sents = {**pbc_sents, **man_sents}

        ood_n = min(cfg["ood_n"], max(10, len(lang_train) // 10))
        ood_val = select_test_matched_ood(
            lang_train,
            "data/phase_3/existing_set/existing_set_test.csv",
            [gc],
            ood_n=ood_n,
        )
        if cfg.get("holdout_in_final", True) and len(ood_val) > 0:
            lang_train_fit = lang_train.drop(index=ood_val.index).reset_index(drop=True)
        else:
            lang_train_fit = lang_train.reset_index(drop=True)

        print(f"  Train IGT: {len(lang_train_fit)} | Dev: {len(lang_dev)} | PBC: {len(pbc_sents)} | Merged Lex: {len(lex)}")

        dp = cfg.get("hint_dropout", 0.2)
        ft_train_src = [make_existing_src(mod, r, lex, dropout_p=dp) for _, r in lang_train_fit.iterrows()]
        ft_train_tgt = [fix_punct_spacing(" ".join(norm(r["glosses"]).split())) for _, r in lang_train_fit.iterrows()]
        ft_dev_src = [make_existing_src(mod, r, lex, dropout_p=0.0) for _, r in lang_dev.iterrows()]

        if args.eval_only and os.path.exists(v2_dir):
            model = AutoModelForSeq2SeqLM.from_pretrained(v2_dir).to(device)
        else:
            model = AutoModelForSeq2SeqLM.from_pretrained(base_model_name).to(device)
            (pt_src, pt_tgt), pt_lr, pt_epochs = build_stage1_pretrain(mod, lex, pbc_sents)
            if pt_src:
                run_training(
                    model,
                    tokenizer,
                    pt_src,
                    pt_tgt,
                    device,
                    epochs=pt_epochs,
                    lr=pt_lr,
                    label_smoothing=0.0,
                    batch_size=4,
                    grad_accum_steps=2,
                    stage_name=f"{short}-v2-Pretrain",
                )
                torch.cuda.empty_cache()

            run_training(
                model,
                tokenizer,
                ft_train_src,
                ft_train_tgt,
                device,
                epochs=cfg["epochs"],
                lr=2e-4,
                label_smoothing=0.1,
                batch_size=4,
                grad_accum_steps=4,
                stage_name=f"{short}-v2-IGT-FT",
            )

        preds = generate_predictions(model, tokenizer, ft_dev_src, device, repetition_penalty=1.05)
        preds = [postprocess_phase1(mod, trn, p) for trn, p in zip(lang_dev["transcription"], preds)]

        pred_df = lang_dev.copy()
        pred_df["glosses"] = preds
        scores = evaluate_gloss_df(pred_df, lang_dev)

        ood_mer = float("nan")
        prev_pred_path = f"{v2_dir}/{short}_dev_predictions.csv"
        if args.eval_ood or cfg.get("holdout_in_final", True):
            ft_ood_src = [make_existing_src(mod, r, lex, dropout_p=0.0) for _, r in ood_val.iterrows()]
            ood_preds = generate_predictions(model, tokenizer, ft_ood_src, device, repetition_penalty=1.05)
            ood_preds = [postprocess_phase1(mod, trn, p) for trn, p in zip(ood_val["transcription"], ood_preds)]
            ood_df = ood_val.copy()
            ood_df["glosses"] = ood_preds
            ood_mer = evaluate_gloss_df(ood_df, ood_val)["MER"]
            all_ood_pred_dfs.append(ood_df)
            all_ood_gold_dfs.append(ood_val)

        curr_sel_mer = ood_mer if not np.isnan(ood_mer) else scores["MER"]
        prev_ood_path = f"{v2_dir}/{short}_ood_predictions.csv"
        if not args.eval_only and not args.eval_ood:
            prev_mer = float("inf")
            if not args.force:
                if not np.isnan(ood_mer) and os.path.exists(prev_ood_path):
                    prev_ood_df = pd.read_csv(prev_ood_path)
                    if len(prev_ood_df) == len(ood_val):
                        prev_mer = evaluate_gloss_df(prev_ood_df, ood_val)["MER"]
                elif np.isnan(ood_mer) and os.path.exists(prev_pred_path):
                    prev_mer = evaluate_gloss_df(pd.read_csv(prev_pred_path), lang_dev)["MER"]

            if args.force or curr_sel_mer <= prev_mer:
                os.makedirs(v2_dir, exist_ok=True)
                model.save_pretrained(v2_dir)
                tokenizer.save_pretrained(v2_dir)
                pred_df.to_csv(prev_pred_path, index=False)
                if not np.isnan(ood_mer):
                    ood_df.to_csv(prev_ood_path, index=False)
                print(f"  [Saved] New best checkpoint (OOD MER {curr_sel_mer:.4f} <= prev {prev_mer:.4f})")
            else:
                print(f"  [Kept Previous] Existing checkpoint is better (OOD MER {prev_mer:.4f} < {curr_sel_mer:.4f})")

        all_pred_dfs.append(pred_df)
        all_gold_dfs.append(lang_dev)
        summary.append((lang, gc, len(lang_train_fit), scores["MER"], ood_mer, scores["Morpheme accuracy"]["macro"]))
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

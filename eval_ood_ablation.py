import argparse
import json
import os
import random
import sys
import pandas as pd
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from evaluation import evaluate_gloss_df
from src import generate_predictions, load_clean_corpora, norm_clean, parse_conllu, run_training
from src.phase1 import LANG_MODULES as P1_MODS
from src.phase1.common import (
    build_stage1_pretrain,
    make_existing_src,
    postprocess_phase1,
    select_test_matched_ood,
)
from src.phase2 import LANG_MODULES as P2_MODS
from src.phase2.common import set_seed
from src.surprise import LANG_MODULES as SURP_MODS

DEFAULT_LANGS = ["git", "lez", "eve", "ckb", "sgh"]
DEFAULT_MODELS = ["lecslab/glosslm", "google/byt5-base", "google/mt5-base"]


def is_subword_model(model_name: str) -> bool:
    low = model_name.lower()
    return ("mt5" in low or "nllb" in low or "mbart" in low or ("t5" in low and "byt5" not in low))


def model_slug(model_name: str) -> str:
    return model_name.split("/")[-1].replace("-", "_")


def load_language_bundle(short: str, g_df: pd.DataFrame, p_df: pd.DataFrame):
    """Loads full clean train pool, pretraining pairs, lexicon, and test df for a language."""
    if short in P1_MODS:
        mod = P1_MODS[short]
        cfg = mod.CONFIG
        gc = cfg["glottocode"]
        test_path = "data/phase_3/existing_set/existing_set_test.csv"
        dev_path = "data/phase_1/st_phase_1_dev.csv"
        test_df = pd.read_csv(test_path)
        dev_df = pd.read_csv(dev_path)
        test_df = test_df[test_df["glottocode"] == gc].reset_index(drop=True)
        dev_df = dev_df[dev_df["glottocode"] == gc].reset_index(drop=True)
        forbidden = set(
            pd.concat([test_df, dev_df], ignore_index=True)["transcription"].dropna().apply(norm_clean)
        )
        with open(cfg["merged_lexicon"], encoding="utf-8") as f:
            lex = json.load(f)

        pool = pd.concat(
            [
                g_df[g_df["glottocode"] == gc][["transcription", "glosses", "translation"]],
                p_df[p_df["glottocode"] == gc][["transcription", "glosses", "translation"]],
            ],
            ignore_index=True,
        ).dropna(subset=["transcription", "glosses"])
        if hasattr(mod, "clean_gloss"):
            pool["glosses"] = pool["glosses"].apply(mod.clean_gloss)
        if hasattr(mod, "is_valid_row"):
            pool = pool[pool.apply(lambda r: mod.is_valid_row(r["transcription"], r["glosses"]), axis=1)].copy()
        pool["clean_t"] = pool["transcription"].apply(norm_clean)
        pool = pool[~pool["clean_t"].isin(forbidden)].drop_duplicates(subset=["clean_t"]).reset_index(drop=True)

        pbc_sents = {}
        if cfg.get("conllu") and os.path.exists(cfg["conllu"]):
            pbc_sents, _ = parse_conllu(cfg["conllu"])
        (pre_src, pre_tgt), _, _ = build_stage1_pretrain(mod, lex, pbc_sents)

        return {
            "short": short,
            "track": "existing_set",
            "lang_name": cfg["lang_name"],
            "glottocode": gc,
            "pool_df": pool,
            "dev_df": dev_df,
            "test_path": test_path,
            "test_gcs": [gc],
            "lex": lex,
            "pre_src": pre_src,
            "pre_tgt": pre_tgt,
            "make_src": lambda r, lx, dp: make_existing_src(mod, r, lx, dropout_p=dp),
            "postprocess": lambda raw_t, p: postprocess_phase1(mod, raw_t, p),
            "ood_size": min(60, max(25, int(len(pool) * 0.12))),
            "epochs_ft": 8 if len(pool) < 600 else 6,
            "drop_views": [0.0, 0.25],
        }

    if short in P2_MODS:
        mod = P2_MODS[short]
        cfg = mod.CONFIG
        gc = cfg["glottocode"]
        test_path = "data/phase_3/new_set/new_set_test.csv"
        dev_path = cfg["dev_path"]
        test_df = pd.read_csv(test_path)
        dev_df = pd.read_csv(dev_path)
        test_df = test_df[test_df["glottocode"] == gc].reset_index(drop=True)
        dev_df = dev_df.reset_index(drop=True)
        forbidden = set(
            pd.concat([test_df, dev_df], ignore_index=True)["transcription"].dropna().apply(norm_clean)
        )
        with open(cfg["merged_lexicon"], encoding="utf-8") as f:
            lex = json.load(f)

        pool = mod.load_train_pool(g_df, p_df, forbidden)
        pool["clean_t"] = pool["transcription"].apply(norm_clean)
        pool = pool[~pool["clean_t"].isin(forbidden)].drop_duplicates(subset=["clean_t"]).reset_index(drop=True)

        pre_src, pre_tgt = [], []
        for w, g in list(lex.items())[:2500]:
            pre_src.append(f"Define {cfg['lang_name']}: {w}")
            pre_tgt.append(g)

        return {
            "short": short,
            "track": "new_set",
            "lang_name": cfg["lang_name"],
            "glottocode": gc,
            "pool_df": pool,
            "dev_df": dev_df,
            "test_path": test_path,
            "test_gcs": [gc],
            "lex": lex,
            "pre_src": pre_src,
            "pre_tgt": pre_tgt,
            "make_src": lambda r, lx, dp: mod.make_src(r, lx, dp),
            "postprocess": lambda raw_t, p: mod.postprocess(p),
            "ood_size": min(75, max(35, int(len(pool) * 0.10))),
            "epochs_ft": 10 if len(pool) < 1200 else 5,
            "drop_views": [0.0, 0.25],
        }

    if short in SURP_MODS:
        mod = SURP_MODS[short]
        cfg = mod.CONFIG
        gc = cfg["glottocode"]
        test_df = pd.read_csv(cfg["test_path"])
        dev_df = pd.read_csv(cfg["dev_path"])
        forbidden = set(
            pd.concat([test_df, dev_df], ignore_index=True)["transcription"].dropna().apply(norm_clean)
        )
        with open(cfg["merged_lexicon"], encoding="utf-8") as f:
            lex = json.load(f)

        if short == "sah":
            puup_df = (
                pd.read_csv(cfg["puupankki_clean"])
                if os.path.exists(cfg["puupankki_clean"])
                else pd.DataFrame()
            )
            pool = pd.concat(
                [
                    g_df[g_df["glottocode"] == gc][["transcription", "glosses", "translation"]],
                    p_df[p_df["glottocode"] == gc][["transcription", "glosses", "translation"]],
                    puup_df[["transcription", "glosses", "translation"]] if not puup_df.empty else pd.DataFrame(),
                ],
                ignore_index=True,
            ).dropna(subset=["transcription", "glosses"])
            pool["transcription"] = pool["transcription"].apply(mod.sakha_latin_to_cyr)
            pool["glosses"] = pool["glosses"].apply(mod.normalize_sakha_gloss).apply(mod.clean_sakha_target_gloss)
            pool = pool[pool.apply(lambda r: mod.is_clean_sakha_row(r["transcription"], r["glosses"]), axis=1)].copy()
        else:
            pool = pd.read_csv(cfg["corpus_clean"])

        pool["clean_t"] = pool["transcription"].apply(norm_clean)
        pool = pool[~pool["clean_t"].isin(forbidden)].drop_duplicates(subset=["clean_t"]).reset_index(drop=True)

        test_words = {
            w.strip(".,?!\"'«»—:;()-").lower()
            for t in test_df["transcription"].dropna()
            for w in str(t).split()
        }
        pre_src, pre_tgt = [], []
        for w, g in lex.items():
            if w in test_words or any(w.startswith(tw[:4]) for tw in test_words if len(tw) >= 4):
                pre_src.append(f"Define {cfg['lang_name']}: {w}")
                pre_tgt.append(g)

        return {
            "short": short,
            "track": "surprise",
            "lang_name": cfg["lang_name"],
            "glottocode": gc,
            "pool_df": pool,
            "dev_df": dev_df,
            "test_path": cfg["test_path"],
            "test_gcs": [gc],
            "lex": lex,
            "pre_src": pre_src,
            "pre_tgt": pre_tgt,
            "make_src": lambda r, lx, dp: mod.make_src(r, lx, dp),
            "postprocess": lambda raw_t, p: mod.postprocess(p),
            "ood_size": min(100, max(50, int(len(pool) * 0.08))),
            "epochs_ft": 8 if len(pool) < 1500 else 4,
            "drop_views": [0.0, 0.25],
        }

    raise ValueError(f"Unknown language code: {short}")


def main():
    parser = argparse.ArgumentParser(description="Unified Test-Matched OOD Backbone Ablation")
    parser.add_argument("--langs", nargs="+", default=DEFAULT_LANGS, help="Languages to benchmark")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS, help="HF seq2seq models to compare")
    parser.add_argument("--out_json", default="resources/ood_ablation_results.json")
    args = parser.parse_args()

    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    g_df, p_df = load_clean_corpora()

    # Step 1: Build identical train / test-matched OOD splits across all languages
    bundles = {}
    for short in args.langs:
        b = load_language_bundle(short, g_df, p_df)
        ood_df = select_test_matched_ood(
            b["pool_df"], b["test_path"], b["test_gcs"], ood_n=b["ood_size"]
        )
        ood_clean = set(ood_df["transcription"].apply(norm_clean))
        train_df = b["pool_df"][~b["pool_df"]["transcription"].apply(norm_clean).isin(ood_clean)].reset_index(drop=True)
        b["train_df"] = train_df
        b["ood_df"] = ood_df.reset_index(drop=True)
        bundles[short] = b
        print(
            f"[Split] {b['lang_name']} ({short}, {b['track']}): "
            f"Train={len(train_df)} | Test-Matched OOD={len(ood_df)} | Lex={len(b['lex'])}"
        )

    # Step 2: Train & evaluate each backbone on the exact same splits
    results = []
    for model_name in args.models:
        subword = is_subword_model(model_name)
        ft_lr = 3e-4 if subword else 1.5e-4
        pre_lr = 1e-4 if subword else 6e-5
        max_src = 384 if subword else 640
        max_tgt = 192 if subword else 320
        tokenizer = AutoTokenizer.from_pretrained(model_name)

        print(f"\n{'='*76}\nBACKBONE: {model_name} (subword={subword}, ft_lr={ft_lr})\n{'='*76}")
        for short in args.langs:
            b = bundles[short]
            set_seed(42)
            save_dir = f"models/ablation_{model_slug(model_name)}_{short}"

            train_src, train_tgt = [], []
            for drop_p in b["drop_views"]:
                for _, r in b["train_df"].iterrows():
                    train_src.append(b["make_src"](r, b["lex"], drop_p))
                    train_tgt.append(str(r["glosses"]))

            model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(device)
            if hasattr(model, "gradient_checkpointing_enable"):
                model.gradient_checkpointing_enable()
            if b["pre_src"]:
                run_training(
                    model, tokenizer, b["pre_src"], b["pre_tgt"], device,
                    epochs=2, lr=pre_lr, label_smoothing=0.0,
                    batch_size=4, grad_accum_steps=4,
                    stage_name=f"{short}-Pretrain", max_src_len=256, max_tgt_len=128,
                )
                torch.cuda.empty_cache()

            run_training(
                model, tokenizer, train_src, train_tgt, device,
                epochs=b["epochs_ft"], lr=ft_lr, label_smoothing=0.1,
                batch_size=2, grad_accum_steps=8,
                stage_name=f"{short}-IGT-FT", max_src_len=max_src, max_tgt_len=max_tgt,
            )
            torch.cuda.empty_cache()

            os.makedirs(save_dir, exist_ok=True)
            model.save_pretrained(save_dir)
            tokenizer.save_pretrained(save_dir)

            ood_srcs = [b["make_src"](r, b["lex"], 0.0) for _, r in b["ood_df"].iterrows()]
            raw_preds = generate_predictions(
                model, tokenizer, ood_srcs, device,
                batch_size=8, max_src_len=max_src, max_tgt_len=max_tgt,
            )
            ood_preds = [
                b["postprocess"](r["transcription"], p)
                for (_, r), p in zip(b["ood_df"].iterrows(), raw_preds)
            ]
            pred_df = b["ood_df"].copy()
            pred_df["glosses"] = ood_preds
            scores = evaluate_gloss_df(pred_df, b["ood_df"])

            dev_srcs = [b["make_src"](r, b["lex"], 0.0) for _, r in b["dev_df"].iterrows()]
            dev_raw = generate_predictions(
                model, tokenizer, dev_srcs, device,
                batch_size=8, max_src_len=max_src, max_tgt_len=max_tgt,
            )
            dev_preds = [
                b["postprocess"](r["transcription"], p)
                for (_, r), p in zip(b["dev_df"].iterrows(), dev_raw)
            ]
            dev_pred_df = b["dev_df"].copy()
            dev_pred_df["glosses"] = dev_preds
            dev_scores = evaluate_gloss_df(dev_pred_df, b["dev_df"])

            row = {
                "model": model_name,
                "short": short,
                "lang_name": b["lang_name"],
                "track": b["track"],
                "ood_rows": len(b["ood_df"]),
                "dev_rows": len(b["dev_df"]),
                "mer": float(scores["MER"]),
                "morph_acc_macro": float(scores["Morpheme accuracy"]["macro"]),
                "word_acc_macro": float(scores["Word accuracy"]["macro"]),
                "dev_mer": float(dev_scores["MER"]),
                "dev_morph_acc": float(dev_scores["Morpheme accuracy"]["macro"]),
                "dev_word_acc": float(dev_scores["Word accuracy"]["macro"]),
            }
            results.append(row)
            print(
                f"  --> [{model_name}] {b['lang_name']} ({short}) | "
                f"OOD MER: {row['mer']:.4f} (MorphAcc: {row['morph_acc_macro']:.4f}) | "
                f"Dev MER: {row['dev_mer']:.4f} (MorphAcc: {row['dev_morph_acc']:.4f})"
            )
            del model
            torch.cuda.empty_cache()

    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    res_df = pd.DataFrame(results)
    print("\n" + "=" * 84)
    print("SUMMARY: TEST-MATCHED OOD & OFFICIAL DEV ABLATION ACROSS BACKBONES")
    print("=" * 84)
    piv_ood = res_df.pivot(index=["track", "short", "lang_name"], columns="model", values="mer")
    print("\n--- Test-Matched OOD MER (Lower is Better) ---")
    print(piv_ood.round(4).to_string())

    piv_dev = res_df.pivot(index=["track", "short", "lang_name"], columns="model", values="dev_mer")
    print("\n--- Official Dev MER (Lower is Better) ---")
    print(piv_dev.round(4).to_string())

    print("\n--- Macro Average Across Benchmarked Languages ---")
    macro = res_df.groupby("model")[
        ["mer", "morph_acc_macro", "word_acc_macro", "dev_mer", "dev_morph_acc", "dev_word_acc"]
    ].mean()
    print(macro.round(4).to_string())
    print("=" * 84)


if __name__ == "__main__":
    main()

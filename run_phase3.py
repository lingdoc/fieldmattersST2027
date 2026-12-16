import argparse
import glob
import json
import os
import sys
import zipfile
import pandas as pd
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from run_phase2 import predict_lang_df
from src import generate_predictions
from src.phase1 import LANG_MODULES as PHASE1_MODULES
from src.phase1.common import make_existing_src, postprocess_phase1
from src.phase2 import LANG_MODULES as PHASE2_MODULES
from src.phase2.common import set_seed
from src.surprise import LANG_MODULES as SURPRISE_MODULES


def load_lang_lexicon(cfg):
    lex_path = cfg["merged_lexicon"]
    if not os.path.exists(lex_path):
        raise FileNotFoundError(
            f"Missing harvested lexicon: {lex_path}. Run `python harvest_lexicons.py --track all` first."
        )
    with open(lex_path, encoding="utf-8") as f:
        return json.load(f)


def find_test_csv(track, explicit_path=None):
    if explicit_path:
        if not os.path.exists(explicit_path):
            raise FileNotFoundError(f"Test CSV not found: {explicit_path}")
        return explicit_path

    default_path = f"data/phase_3/{track}/{track}_test.csv"
    if os.path.exists(default_path):
        return default_path

    candidates = sorted(glob.glob(f"data/phase_3/{track}/*.csv")) or sorted(
        glob.glob("data/phase_3/**/*.csv", recursive=True)
    )
    for path in candidates:
        if track in path.lower():
            return path
    raise FileNotFoundError(
        f"Could not find test CSV for track '{track}' under data/phase_3/. Pass --test_csv."
    )


def save_and_validate_submission(
    out_df, orig_len, orig_cols, out_dir, zip_name, covered_mask, require_full=True
):
    assert len(out_df) == orig_len, f"Row count mismatch: {len(out_df)} != {orig_len}"
    assert list(out_df.columns) == orig_cols, f"Column mismatch: {list(out_df.columns)} != {orig_cols}"

    if require_full:
        uncovered = (~covered_mask).sum()
        assert uncovered == 0, f"{uncovered} rows were not covered by any language module!"
        empty_glosses = (out_df["glosses"].isna() | (out_df["glosses"].str.strip() == "")).sum()
        assert empty_glosses == 0, f"{empty_glosses} rows have empty gloss predictions!"

    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, "predictions.csv")
    zip_path = os.path.join(out_dir, f"{zip_name}.zip")

    out_df.to_csv(csv_path, index=False)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(csv_path, arcname="predictions.csv")

    print("\n" + "=" * 70)
    print(f"SUCCESS: Wrote {csv_path} ({len(out_df)} rows)")
    print(f"SUCCESS: Packaged Codabench archive -> {zip_path} (contains predictions.csv)")
    print("=" * 70)


def run_new_set(test_csv, out_dir, langs_filter, device):
    test_df = pd.read_csv(test_csv)
    orig_cols, orig_len = list(test_df.columns), len(test_df)

    print(f"\n{'#'*70}\nTRACK 2 (new_set): {test_csv} ({orig_len} rows)\n{'#'*70}")
    print("Glottocode counts:\n" + test_df["glottocode"].value_counts().to_string())

    out_df = test_df.copy()
    if "glosses" not in out_df.columns:
        out_df["glosses"] = ""
    out_df["glosses"] = out_df["glosses"].fillna("").astype(str)
    covered_mask = pd.Series(False, index=out_df.index)

    for short, mod in PHASE2_MODULES.items():
        if langs_filter and short not in langs_filter:
            continue

        cfg = mod.CONFIG
        v2_dir = cfg["save_dir"]
        if not os.path.exists(v2_dir):
            raise FileNotFoundError(f"Missing trained checkpoint directory: {v2_dir}")

        test_gcs = set(cfg["test_glottocodes"])
        lang_mask = out_df["glottocode"].isin(test_gcs)
        sub_df = out_df[lang_mask].copy()
        if len(sub_df) == 0:
            continue

        print(f"\n{'='*70}\nPredicting {cfg['lang_name']} ({short}) | Rows: {len(sub_df)} | Model: {v2_dir}\n{'='*70}")
        eval_lex = load_lang_lexicon(cfg)

        tokenizer = AutoTokenizer.from_pretrained(v2_dir)
        model = AutoModelForSeq2SeqLM.from_pretrained(v2_dir).to(device)

        preds = predict_lang_df(
            model,
            tokenizer,
            mod,
            sub_df,
            eval_lex,
            device,
            max_src_len=cfg["max_src_len"],
            max_tgt_len=cfg["max_tgt_len"],
        )

        cleaned_preds = []
        for rt, p in zip(sub_df["transcription"], preds):
            p_clean = " ".join(str(p).split()).strip()
            if not p_clean:
                p_clean = " ".join(["UNK"] * max(1, len(str(rt).split())))
            cleaned_preds.append(p_clean)

        out_df.loc[lang_mask, "glosses"] = cleaned_preds
        covered_mask |= lang_mask

        for i in range(min(2, len(sub_df))):
            print(f"  [{i+1}] TRN: {sub_df.iloc[i]['transcription']}")
            print(f"      GLS: {cleaned_preds[i]}")

        del model
        torch.cuda.empty_cache()

    save_and_validate_submission(
        out_df,
        orig_len,
        orig_cols,
        out_dir,
        zip_name="new_set",
        covered_mask=covered_mask,
        require_full=not bool(langs_filter),
    )


def run_existing_set(test_csv, out_dir, langs_filter, device):
    test_df = pd.read_csv(test_csv)
    orig_cols, orig_len = list(test_df.columns), len(test_df)

    print(f"\n{'#'*70}\nTRACK 1 (existing_set): {test_csv} ({orig_len} rows)\n{'#'*70}")
    print("Glottocode counts:\n" + test_df["glottocode"].value_counts().to_string())

    tokenizer = AutoTokenizer.from_pretrained("lecslab/glosslm")
    out_df = test_df.copy()
    if "glosses" not in out_df.columns:
        out_df["glosses"] = ""
    out_df["glosses"] = out_df["glosses"].fillna("").astype(str)
    covered_mask = pd.Series(False, index=out_df.index)

    for short, mod in PHASE1_MODULES.items():
        if langs_filter and short not in langs_filter:
            continue

        cfg = mod.CONFIG
        gc, lang = cfg["glottocode"], cfg["lang_name"]
        ckpt_dir = cfg["save_dir"]
        if not os.path.exists(ckpt_dir):
            raise FileNotFoundError(f"Missing trained checkpoint directory: {ckpt_dir}")

        lang_mask = out_df["glottocode"] == gc
        sub_df = out_df[lang_mask].copy()
        if len(sub_df) == 0:
            continue

        print(f"\n{'='*70}\nPredicting {lang} ({short}) | Rows: {len(sub_df)} | Model: {ckpt_dir}\n{'='*70}")
        lex = load_lang_lexicon(cfg)
        srcs = [make_existing_src(mod, r, lex, dropout_p=0.0) for _, r in sub_df.iterrows()]

        model = AutoModelForSeq2SeqLM.from_pretrained(ckpt_dir).to(device)
        raw_preds = generate_predictions(
            model,
            tokenizer,
            srcs,
            device,
            batch_size=16,
            repetition_penalty=1.05,
        )

        cleaned_preds = []
        for rt, raw_p in zip(sub_df["transcription"], raw_preds):
            final_g = " ".join(postprocess_phase1(mod, rt, raw_p).split()).strip()
            if not final_g:
                final_g = " ".join(str(raw_p).split()).strip() or " ".join(
                    ["UNK"] * max(1, len(str(rt).split()))
                )
            cleaned_preds.append(final_g)

        out_df.loc[lang_mask, "glosses"] = cleaned_preds
        covered_mask |= lang_mask

        for i in range(min(2, len(sub_df))):
            print(f"  [{i+1}] TRN: {sub_df.iloc[i]['transcription']}")
            print(f"      GLS: {cleaned_preds[i]}")

        del model
        torch.cuda.empty_cache()

    save_and_validate_submission(
        out_df,
        orig_len,
        orig_cols,
        out_dir,
        zip_name="existing_set",
        covered_mask=covered_mask,
        require_full=not bool(langs_filter),
    )


def run_surprise_set(out_dir, langs_filter, device):
    test_frames = [
        pd.read_csv(SURPRISE_MODULES["sah"].CONFIG["test_path"]),
        pd.read_csv(SURPRISE_MODULES["sgh"].CONFIG["test_path"]),
    ]
    test_df = pd.concat(test_frames, ignore_index=True)
    orig_cols, orig_len = list(test_df.columns), len(test_df)

    print(f"\n{'#'*70}\nSURPRISE TRACK (surprise): {orig_len} rows\n{'#'*70}")
    print("Glottocode counts:\n" + test_df["glottocode"].value_counts().to_string())

    tokenizer = AutoTokenizer.from_pretrained("lecslab/glosslm")
    out_df = test_df.copy()
    if "glosses" not in out_df.columns:
        out_df["glosses"] = ""
    out_df["glosses"] = out_df["glosses"].fillna("").astype(str)
    covered_mask = pd.Series(False, index=out_df.index)

    for short, mod in SURPRISE_MODULES.items():
        if langs_filter and short not in langs_filter:
            continue

        cfg = mod.CONFIG
        gc, lang = cfg["glottocode"], cfg["lang_name"]
        ckpt_dir = cfg["save_dir"]
        if not os.path.exists(ckpt_dir):
            raise FileNotFoundError(f"Missing trained checkpoint directory: {ckpt_dir}")

        lang_mask = out_df["glottocode"] == gc
        sub_df = out_df[lang_mask].copy()
        if len(sub_df) == 0:
            continue

        print(f"\n{'='*70}\nPredicting {lang} ({short}) | Rows: {len(sub_df)} | Model: {ckpt_dir}\n{'='*70}")
        lex = load_lang_lexicon(cfg)
        srcs = [mod.make_src(r, lex, drop_p=0.0) for _, r in sub_df.iterrows()]
        max_src = 768 if short == "sah" else 640
        max_tgt = 384 if short == "sah" else 320

        model = AutoModelForSeq2SeqLM.from_pretrained(ckpt_dir).to(device)
        raw_preds = generate_predictions(
            model,
            tokenizer,
            srcs,
            device,
            batch_size=8,
            max_src_len=max_src,
            max_tgt_len=max_tgt,
        )

        cleaned_preds = [mod.postprocess(p) or "UNK" for p in raw_preds]
        out_df.loc[lang_mask, "glosses"] = cleaned_preds
        covered_mask |= lang_mask

        for i in range(min(2, len(sub_df))):
            print(f"  [{i+1}] TRN: {sub_df.iloc[i]['transcription']}")
            print(f"      GLS: {cleaned_preds[i]}")

        del model
        torch.cuda.empty_cache()

    save_and_validate_submission(
        out_df,
        orig_len,
        orig_cols,
        out_dir,
        zip_name="surprise",
        covered_mask=covered_mask,
        require_full=not bool(langs_filter),
    )


def main():
    parser = argparse.ArgumentParser(
        description="ST2027 Phase 3 Unified Inference & Codabench ZIP Packaging"
    )
    parser.add_argument(
        "--track",
        choices=["new_set", "existing_set", "surprise", "all"],
        default="all",
        help="Which track to generate predictions for (default: all)",
    )
    parser.add_argument(
        "--test_csv",
        type=str,
        default=None,
        help="Optional explicit test CSV path (only valid for existing_set or new_set)",
    )
    parser.add_argument(
        "--out_root",
        type=str,
        default="submission",
        help="Base output directory (writes <out_root>/<track>/<track>.zip)",
    )
    parser.add_argument(
        "--langs",
        nargs="*",
        default=None,
        help="Optional short codes subset for debugging",
    )
    args = parser.parse_args()

    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tracks = ["existing_set", "new_set", "surprise"] if args.track == "all" else [args.track]

    for trk in tracks:
        out_dir = os.path.join(args.out_root, trk)
        if trk == "surprise":
            run_surprise_set(out_dir, args.langs, device)
        else:
            csv_path = find_test_csv(trk, args.test_csv if len(tracks) == 1 else None)
            if trk == "new_set":
                run_new_set(csv_path, out_dir, args.langs, device)
            else:
                run_existing_set(csv_path, out_dir, args.langs, device)


if __name__ == "__main__":
    main()

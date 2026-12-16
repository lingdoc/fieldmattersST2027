import argparse
import os
import sys

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src import load_clean_corpora
from src.phase1.harvest import harvest_phase1
from src.phase2.harvest import harvest_phase2
from src.surprise.harvest import harvest_surprise


def main():
    parser = argparse.ArgumentParser(
        description="Unified ST2027 Per-Language Lexicon & Silver IGT Harvester"
    )
    parser.add_argument(
        "--track",
        choices=["phase1", "phase2", "surprise", "all"],
        default="all",
        help="Which track(s) to harvest (default: all)",
    )
    parser.add_argument(
        "--langs",
        nargs="*",
        default=None,
        help="Optional ISO 639-3 short codes subset (e.g. ain ami sah sgh)",
    )
    parser.add_argument(
        "--include_dev",
        action="store_true",
        help="Include dev set sentences when harvesting lexemes (for final Phase 3 test inference)",
    )
    args = parser.parse_args()

    g_df, p_df = load_clean_corpora()
    tracks = ["phase1", "phase2", "surprise"] if args.track == "all" else [args.track]

    if "phase1" in tracks:
        harvest_phase1(g_df, p_df, args.langs, include_dev=args.include_dev)
    if "phase2" in tracks:
        harvest_phase2(g_df, p_df, args.langs, include_dev=args.include_dev)
    if "surprise" in tracks:
        harvest_surprise(g_df, p_df, args.langs, include_dev=args.include_dev)


if __name__ == "__main__":
    main()

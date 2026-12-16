import re
from difflib import SequenceMatcher
import pandas as pd

TEST_CSV = "data/phase_3/new_set/new_set_test.csv"
NTU_CLEAN_CSV = "resources/related/ntu_stories_clean_igt.csv"
NTU_ALL_CSV = "resources/related/ntu_stories_all_igt.csv"  # Optional if created earlier
SAFE_OUT_CSV = "resources/phase_2/ntu_stories_strict_safe_igt.csv"

def norm_strict(s):
    # Strip punctuation, morpheme markers, and normalize u/o (Ortho94 vs Ortho113)
    t = re.sub(r"[-=~^<>.,?!\"'—:;()_]", "", str(s or "").lower())
    t = t.replace("o", "u")
    return " ".join(t.split())

def token_jaccard(a, b):
    sa, sb = set(a.split()), set(b.split())
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)

test_df = pd.read_csv(TEST_CSV)
formosan_test = test_df[test_df["glottocode"].isin(["amis1246", "tsou1248"])].copy()
print(f"Loaded {len(formosan_test)} Amis/Tsou test rows from {TEST_CSV}.\n")

print("=== SAMPLE TEST SENTENCES (Amis & Tsou) ===")
for gc in ["amis1246", "tsou1248"]:
    sub = formosan_test[formosan_test["glottocode"] == gc]
    print(f"\n--- {gc} ({len(sub)} rows) ---")
    for _, r in sub.head(5).iterrows():
        print(f"  TRN: {r['transcription']}")
        print(f"  ENG: {r.get('translation', '')}")

test_norms = [norm_strict(x) for x in formosan_test["transcription"].dropna()]
test_exact = set(test_norms)

ntu_df = pd.read_csv(NTU_CLEAN_CSV)

# Check each row in ntu_df against test_df (exact + fuzzy + high Jaccard)
flagged_files = {}
row_flags = []

for idx, row in ntu_df.iterrows():
    nk = norm_strict(row["transcription"])
    is_leak = False
    match_reason = ""

    if nk in test_exact:
        is_leak = True
        match_reason = "EXACT_NORM"
    elif len(nk) >= 8:
        for tn in test_norms:
            if abs(len(tn) - len(nk)) <= max(4, int(len(nk) * 0.25)):
                if SequenceMatcher(None, nk, tn).ratio() >= 0.78 or token_jaccard(nk, tn) >= 0.70:
                    is_leak = True
                    match_reason = f"FUZZY({tn[:40]}...)"
                    break

    row_flags.append(is_leak)
    if is_leak:
        sf = row["source_file"]
        flagged_files.setdefault(sf, []).append((row["transcription"], match_reason))

print("\n=== CONTAMINATED NTU STORY FILES (ANY MATCH WITH TEST SET) ===")
if not flagged_files:
    print("NONE! Zero exact or fuzzy matches found between ntu_stories_clean_igt.csv and new_set_test.csv.")
else:
    for sf, hits in sorted(flagged_files.items()):
        total_in_file = (ntu_df["source_file"] == sf).sum()
        print(f"  [DROP ENTIRE FILE] {sf}: {len(hits)}/{total_in_file} sentences matched test!")
        for trn, reason in hits[:2]:
            print(f"     -> {reason}: {trn[:75]}")

# Quarantine ALL rows coming from any flagged source_file
ntu_df["file_contaminated"] = ntu_df["source_file"].isin(flagged_files.keys())
safe_df = ntu_df[~ntu_df["file_contaminated"]].drop(columns=["file_contaminated"]).reset_index(drop=True)
safe_df.to_csv(SAFE_OUT_CSV, index=False)

print(f"\nDropped {ntu_df['file_contaminated'].sum()} rows from contaminated files.")
print(f"Saved {len(safe_df)} strictly safe story rows -> {SAFE_OUT_CSV}")
print("\n=== SAFE COUNTS BY LANGUAGE ===")
print(safe_df.groupby(["language", "glottocode", "is_pear_frog"]).size().unstack(fill_value=0))

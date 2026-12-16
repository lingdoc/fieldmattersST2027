import os, re, pandas as pd
from src import load_clean_corpora, norm_clean
from run_surprise import parse_puupankki_sakha, parse_shughni_corpus_csvs, sakha_latin_to_cyr

g_df, p_df = load_clean_corpora()

def tok_set(s):
    return {w for w in re.sub(r"[^\w\s]", " ", norm_clean(s).lower()).split() if len(w) >= 2}

t1 = pd.read_csv("data/phase_3/existing_set/existing_set_test.csv")
t2 = pd.read_csv("data/phase_3/new_set/new_set_test.csv")
t3 = pd.concat([pd.read_csv("data/surprise/sakha_test.csv"), pd.read_csv("data/surprise/shughni_test.csv")])

test_tracks = {
    "existing_set": [tok_set(s) for s in t1["transcription"].dropna() if len(tok_set(s)) >= 4],
    "new_set": [tok_set(s) for s in t2["transcription"].dropna() if len(tok_set(s)) >= 4],
    "surprise": [tok_set(s) for s in t3["transcription"].dropna() if len(tok_set(s)) >= 4],
}

sources = {
    "GlossLM": g_df["transcription"].dropna().tolist(),
    "PolyGloss": p_df["transcription"].dropna().tolist(),
}
if os.path.exists("data/phase_1/st_phase_1_train.csv"):
    sources["Phase1_Train"] = pd.read_csv("data/phase_1/st_phase_1_train.csv")["transcription"].dropna().tolist()
if os.path.exists("resources/phase_2/ntu_stories_strict_safe_igt.csv"):
    sources["NTU_Stories"] = pd.read_csv("resources/phase_2/ntu_stories_strict_safe_igt.csv")["transcription"].dropna().tolist()
puup = parse_puupankki_sakha()
if not puup.empty:
    sources["Puupankki_Sakha"] = puup["transcription"].apply(sakha_latin_to_cyr).tolist()
shug_c = parse_shughni_corpus_csvs()
if not shug_c.empty:
    sources["Pamir_Shughni"] = shug_c["transcription"].tolist()

print("=== FUZZY / N-WORD OVERLAP LEAKAGE AUDIT (>=5 shared words & >=70% overlap) ===")
for track, t_sets in test_tracks.items():
    for sname, s_list in sources.items():
        hits = []
        for s in s_list:
            ss = tok_set(s)
            if len(ss) < 4:
                continue
            for ts in t_sets:
                inter = len(ss & ts)
                if inter >= 5 and (inter / min(len(ss), len(ts))) >= 0.70:
                    hits.append((inter, s))
                    break
        print(f"  {track:<14} vs {sname:<16}: {len(hits)} near-duplicate sentences")
        for _, ex in hits[:2]:
            print(f"     -> NEAR-MATCH: {ex}")

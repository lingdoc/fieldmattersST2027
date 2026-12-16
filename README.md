# Field Matters 2027 Shared Task on Automatic Interlinear Glossing

System repository for **Team `lingdoc`** in the **Field Matters 2027 Shared Task on Automatic Interlinear Glossing** (official task repository: [`field-matters/ST2027`](https://github.com/field-matters/ST2027)).

This system fine-tunes [`lecslab/glosslm`](https://huggingface.co/lecslab/glosslm) (a ByT5-based multilingual interlinear glossing model) using a **two-stage curriculum**—**Stage 1**: parallel, lexical, and morphological warm-up pretraining; **Stage 2**: IGT fine-tuning with dictionary hint conditioning and language-specific orthographic/morphological post-processing—across all three evaluation tracks:

* **`existing_set` (5 languages):** Hokkaido Ainu (`ainu1240`), Gitxsan (`gitx1241`), Lezgian (`lezg1247`), Natügu (`natu1246`), Nyangbo (`nyan1302`)
* **`new_set` (5 languages):** Amis (`amis1246`), Even (`even1260`), Japhug (`japh1234`), Mukri Kurdish (`mukr1239`), Tsou (`tsou1248`)
* **`surprise` (2 languages):** Sakha (`yaku1245`), Shughni (`shug1248`)

---

## Final Phase 3 Results

### Official Codabench Leaderboard Summary

| Track | Final MER $\downarrow$ | Macro Morph Acc | Micro Morph Acc | Macro Word Acc | Micro Word Acc | Team Rank |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`surprise`** | **0.3495** | 38.60% | 38.33% | 54.96% | 57.77% | **#1 Overall** |
| **`new_set`** | **0.2950** | 57.00% | 54.61% | 59.88% | 60.52% | **#2 Team** |
| **`existing_set`** | **0.1264** | 80.01% | 73.89% | 83.15% | 81.92% | **#4 Team** |

### Development & Out-of-Domain (OOD) Validation Summary

#### Track 1 (`existing_set`)

| Language | Glottocode | ISO | Train IGT | Dev MER | OOD MER | Dev Morph Acc |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Hokkaido Ainu | `ainu1240` | `ain` | 6,653 | 0.1560 | 0.0303 | 0.7916 |
| Gitxsan | `gitx1241` | `git` | 180 | 0.1180 | 0.1759 | 0.7779 |
| Lezgian | `lezg1247` | `lez` | 1,155 | 0.2623 | 0.2316 | 0.5448 |
| Natügu | `natu1246` | `ntu` | 1,202 | 0.1316 | 0.0499 | 0.7169 |
| Nyangbo | `nyan1302` | `nyb` | 2,749 | 0.1383 | 0.0711 | 0.8311 |
| **Macro Average** | — | — | — | **0.1612** | **0.1118** | **0.7325** |

#### Track 2 (`new_set`)

| Language | Glottocode | ISO | Train Pool | Dev MER | OOD MER | Dev Morph Acc |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Amis | `amis1246` | `ami` | 434 | 0.1558 | 0.0684 | 0.7168 |
| Even | `even1260` | `eve` | 753 | 0.1841 | 0.0261 | 0.3819 |
| Japhug | `japh1234` | `jya` | 4,904 | 0.0226 | 0.0851 | 0.9641 |
| Mukri Kurdish | `mukr1239` | `ckb` | 834 | 0.3000 | 0.1705 | 0.6500 |
| Tsou | `tsou1248` | `tsu` | 8,057 | 0.1428 | 0.0598 | 0.7671 |
| **Macro Average** | — | — | — | **0.1610** | **0.0820** | **0.6960** |

#### Surprise Track (`surprise`)

| Language | Glottocode | ISO | Train IGT | Dev MER | Dev Morph Acc |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Sakha | `yaku1245` | `sah` | 931 | 0.0000 | 1.0000 |
| Shughni | `shug1248` | `sgh` | 4,448 (+800 sister Iranian) | 0.2103 | 0.5553 |
| **Macro Average** | — | — | — | **0.1052** | **0.7776** |

### Backbone & Tokenization Ablation (`eval_ood_ablation.py`)

Controlled comparison on identical held-out test-matched OOD splits for low-resource Gitxsan (`git`, 163 train / 25 OOD rows) and higher-resource Shughni (`sgh`, 4,348 train / 100 OOD rows):

| Backbone | Granularity | Gitxsan OOD MER $\downarrow$ | Shughni OOD MER $\downarrow$ | Macro OOD MER $\downarrow$ | Macro Morph Acc $\uparrow$ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `google/mt5-base` | Subword | 0.3440 | **0.0646** | 0.2043 | 67.42% |
| `google/byt5-base` | Byte | 0.3483 | 0.0656 | 0.2069 | 69.13% |
| `lecslab/glosslm` | Byte + IGT | **0.0963** | 0.0738 | **0.0850** | **88.24%** |

---

## Repository Structure

```text
ST2027/
├── harvest_lexicons.py             # Unified lexicon harvester across Track 1, Track 2 & Surprise
├── run_phase1.py                   # Trains & evaluates all 5 Track 1 (existing_set) models
├── run_phase2.py                   # Trains & evaluates all 5 Track 2 (new_set) models
├── run_surprise.py                 # Trains & evaluates both Surprise track models (--base_model supported)
├── run_phase3.py                   # Generates Phase 3 predictions & Codabench ZIPs for all 3 tracks
├── eval_ood_ablation.py            # Controlled OOD & Dev backbone ablation (GlossLM vs ByT5 vs mT5)
├── evaluation.py                   # Official shared task evaluation script (MER, Word & Morpheme Acc)
├── requirements.txt                # Python environment dependencies
├── src/
│   ├── __init__.py
│   ├── data_utils.py               # Corpus loading, CoNLL-U / CLDF / TSV parsers, normalization
│   ├── trainer.py                  # Seq2Seq training & generation loops
│   ├── phase1/
│   │   ├── __init__.py             # Exports LANG_MODULES = {"ain": ain, "git": git, ...}
│   │   ├── common.py               # Shared Track 1 hint lookup, morph pretraining & post-processing
│   │   ├── harvest.py              # Track 1 dictionary, PDF & PMI lexicon harvester
│   │   ├── ain.py                  # Hokkaido Ainu (ainu1240)
│   │   ├── git.py                  # Gitxsan (gitx1241)
│   │   ├── lez.py                  # Lezgian (lezg1247)
│   │   ├── ntu.py                  # Natügu (natu1246)
│   │   └── nyb.py                  # Nyangbo (nyan1302)
│   ├── phase2/
│   │   ├── __init__.py             # Exports LANG_MODULES = {"ami": ami, "eve": eve, ...}
│   │   ├── common.py               # Shared Leipzig normalizer, stem hints & merged lexicon loader
│   │   ├── harvest.py              # Track 2 dictionary, CLDF & cross-variety lexicon harvester
│   │   ├── ami.py                  # Amis (amis1246)
│   │   ├── ckb.py                  # Mukri Kurdish (mukr1239)
│   │   ├── eve.py                  # Even (even1260)
│   │   ├── jya.py                  # Japhug (japh1234)
│   │   └── tsu.py                  # Tsou (tsou1248)
│   └── surprise/
│       ├── __init__.py             # Exports LANG_MODULES = {"sah": sah, "sgh": sgh}
│       ├── harvest.py              # Surprise track Sakha & Shughni lexicon/corpus harvester
│       ├── sah.py                  # Sakha (yaku1245)
│       └── sgh.py                  # Shughni (shug1248)
├── scripts/
│   ├── audit_test_stories.py       # Quarantines any NTU story files matching test sentences
│   ├── convert_ud_mukri.py         # Converts UD Kurdish treebanks into silver IGT
│   ├── parse_ntu_stories_mini.py   # Extracts clean IGT from NTU Formosan XML stories
│   └── leakage_audit.py            # Audits train/dev/external corpora against Phase 3 test splits
├── data/                           # Official shared task datasets (Phase 1 dev, Phase 2 train/dev, Phase 3 test)
├── resources/                      # External dictionaries, parallel corpora & per-language merged lexicons
│   ├── phase_1/                    # Track 1 external resources & <iso>_merged_lexicon.json
│   ├── phase_2/                    # Track 2 external resources & <iso>_merged_lexicon.json
│   └── surprise/                   # Sakha & Shughni resources & <iso>_merged_lexicon.json
├── models/                         # Saved fine-tuned checkpoints (not tracked in Git; generated on run)
└── submission/                     # Generated Phase 3 prediction CSVs and Codabench ZIP archives
```

---

## Environment Setup

1. Create and activate a Python 3.10+ environment with PyTorch (CUDA recommended):
   ```bash
   conda create -n glossing python=3.10 -y
   conda activate glossing
   pip install -r requirements.txt
   ```
2. **Resource Notes:**
   * All harvested per-language lookup lexicons (`resources/*/<iso>_merged_lexicon.json`) are pre-built and tracked directly in the repository.
   * To keep the public repository compact, the 49 MB scanned PDF of John Batchelor's *Ainu–English–Japanese Dictionary* (`resources/phase_1/ain_batchelor_dict.pdf`, public domain on [Archive.org](https://archive.org/details/ainuenglishjapan00batcuoft)) is excluded from Git; its extracted entries are already cached in `resources/phase_1/ain_merged_lexicon.json`, and `harvest_lexicons.py` skips missing PDFs gracefully.
   * `resources/phase_2/acd_cldf/` is filtered to the two target Formosan varieties (`amis1246` and `tsou1248`).

---

## Replication Pipeline

### Step 1: Harvest External Lexicons & Verify Zero Test Leakage
All external corpora and dictionaries are strictly deduplicated against the shared task dev and test splits before training:

```bash
# Build strict train-only merged lexicons for dev evaluation
python harvest_lexicons.py --track all

# Verify zero test-set leakage across all external corpora
python scripts/leakage_audit.py
```

### Step 2: Train & Evaluate Models Across All Three Tracks
Each runner executes Stage 1 warm-up pretraining followed by Stage 2 dictionary-conditioned IGT fine-tuning, evaluates dev splits, and saves checkpoints under `models/glosslm_<iso>_v2/`:

```bash
python run_phase1.py
python run_phase2.py
python run_surprise.py
```

### Step 3: Generate Phase 3 Predictions & Codabench Archives
For final Phase 3 test inference, optionally enrich the lookup lexicons with out-of-vocabulary development entries (`--include_dev`, preserving curated dictionary entries via `setdefault`) and generate Codabench-ready ZIP archives (`submission/existing_set/existing_set.zip`, `submission/new_set/new_set.zip`, and `submission/surprise/surprise.zip`):

```bash
python harvest_lexicons.py --track all --include_dev
python run_phase3.py --track all
```

### Step 4: Reproduce Backbone & Tokenization Ablation
To reproduce the controlled comparison across `lecslab/glosslm`, `google/byt5-base`, and `google/mt5-base` on identical test-matched OOD splits:

```bash
python harvest_lexicons.py --track all
python eval_ood_ablation.py --langs git sgh
```

---

## Zero-Leakage Audit Summary
Running `python scripts/leakage_audit.py` confirms **zero exact overlap** between any Phase 3 test set and external training resources, outside of near-duplicates already present inside the permitted shared task corpora (`GlossLM` and `PolyGloss`):

* **`existing_set`:** 0 matches in external sources (`NTU_Stories`, `Puupankki_Sakha`, `Pamir_Shughni`); 216 near-duplicates in `GlossLM` and 472 in `PolyGloss` (permitted official baselines).
* **`new_set`:** 0 matches in `Puupankki_Sakha` and `Pamir_Shughni`; 18 distinct Pear/Frog Story retellings in `NTU_Stories` sharing story-specific nouns (`takula'` "frog", `patelian` "put"); 11 near-duplicates in `GlossLM` and 6 in `PolyGloss`.
* **`surprise`:** 0 matches in `NTU_Stories` and `Puupankki_Sakha`; 8 function-word/clitic overlaps in `Pamir_Shughni`; 4 near-duplicates in `GlossLM` and 3 in `PolyGloss`.

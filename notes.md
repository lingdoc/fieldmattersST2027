# Field Matters 2027 Shared Task — Phase 3 Results & Audit Notes
**Team:** `lingdoc`  
**Timestamp:** 14:10 SGT, 10 Dec 2026

---

## 1. Final Phase 3 Leaderboard Summary

| Track | Previous MER | Final MER | Macro Morph Acc | Word Acc (Micro) | Team Rank |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Phase 3 — `surprise`** | 0.3672 | **0.3495** | 38.60% | 57.77% | **#1 Overall** (`0.35` vs `0.45` 2nd team) |
| **Phase 3 — `new_set`** | 0.2967 | **0.2951** | 57.00% | 60.52% | **#2 Team** (ahead of `sztaki-hlt`, `xenolinguist`) |
| **Phase 3 — `existing_set`** | 0.1310 | **0.1264** | 80.01% | 81.92% | **#4 Team** (ahead of `interlinea`, `sztaki-hlt`) |

---

## 2. Official Codabench Evaluation Metrics

### `existing_set`
```json
{
  "MER": 0.12639617205658377,
  "Morpheme accuracy": {
    "macro": 0.8000893707273568,
    "micro": 0.7389242007399678
  },
  "Word accuracy": {
    "macro": 0.8315389057083635,
    "micro": 0.8192016317016317
  }
}
```

### `new_set`
```json
{
  "MER": 0.29496783058738935,
  "Morpheme accuracy": {
    "macro": 0.5695755317263388,
    "micro": 0.5457217847769029},
    "Word accuracy": {
      "macro": 0.5987982568900688,
      "micro": 0.6054954441913439
    }
  }

```

### `surprise`
```json
{
  "MER": 0.34949743070709577,
  "Morpheme accuracy": {
    "macro": 0.38602173035720083,
    "micro": 0.3833253473885961
  },
  "Word accuracy": {
    "macro": 0.5495835198822052,
    "micro": 0.5776736924277908
  }
}
```

---

## 3. Data Leakage Audit (`scripts/python leakage_audit.py`)

* **Summary:** No exact overlap from the test set into external training sources, except what already existed in the permitted shared task corpora (`PolyGloss` / `GlossLM`).
* **Criteria:** Fuzzy / N-word overlap (`>= 5` shared words and `>= 70%` token overlap).

### Audit Breakdown by Track & Source

| Track | Source Corpus | Near-Duplicate Sentences | Notes / Example Matches |
| :--- | :--- | :---: | :--- |
| **`existing_set`** | `GlossLM` | 216 | Permitted official corpus (`кани-ди яр , Ваз ви рикӀ-е лугьу-да-й гаф-ар ама-ни ?` / `Кани яр , ваз ви рикӀе лугьудай гафар амани ?`) |
| **`existing_set`** | `PolyGloss` | 472 | Permitted official corpus (`err err agã kɛsha tenikpó kɛgɔ` / `pɛ alɔkɔ ɔhɔɛ dzǔ kesíɛ́`) |
| **`existing_set`** | `NTU_Stories` | **0** | Clean |
| **`existing_set`** | `Puupankki_Sakha` | **0** | Clean |
| **`existing_set`** | `Pamir_Shughni` | **0** | Clean |
| **`new_set`** | `GlossLM` | 11 | Permitted official corpus (`iɕqʰa nɯ , tʰi nɯ , kɯki ɕnat maŋtʰi ki tɤ-joʁ-a pɯ-ŋu tɕe , tʰam tɕe maŋlo nɯra tú-wɣ-joʁ ra` / `nɯʑora ɣɯ nɯ-ɕɤmɯɣdɯ cʰo kɯ-fse nɯ ɯ-tsʰɤt nɯ , tɕiʑo ɣɯ tɕi-tɤɲi tɯ-ldʑa pɯ-tu tɕe , nɯ kɤ-nɯ-tʰɯ-tɕi ɕti wo`) |
| **`new_set`** | `PolyGloss` | 6 | Permitted official corpus (`iɕqʰa nɯ , tʰi nɯ , kɯki ɕnat maŋtʰi ki tɤjoʁa pɯŋutɕe , tʰam tɕe maŋlo nɯra túwɣjoʁ ra` / `nɯʑora ɣɯ nɯɕɤmɯɣdɯ cʰo kɯfse nɯ ɯtsʰɤt nɯ , tɕiʑo ɣɯ tɕitɤɲi tɯldʑa pɯtu tɕe , nɯ kɤnɯtʰɯtɕi ɕti wo`) |
| **`new_set`** | `NTU_Stories` | 18 | Distinct Frog Story retellings sharing topic vocabulary (`ira ku mi, patelian nira i talid, a takula'.` / `sa hiningen nuya, wacu kuya, patelian tuya takula' i.`) |
| **`new_set`** | `Puupankki_Sakha` | **0** | Clean |
| **`new_set`** | `Pamir_Shughni` | **0** | Clean |
| **`surprise`** | `GlossLM` | 4 | Permitted official corpus (`Yu=yi [mu] wīnt .` / `únī gǎm-án=ā dàwà kā rìs`) |
| **`surprise`** | `PolyGloss` | 3 | Permitted official corpus (`Yu=yi [mu] wīnt .` / `únī gǎmán=ā dàwà kā rìs`) |
| **`surprise`** | `NTU_Stories` | **0** | Clean |
| **`surprise`** | `Puupankki_Sakha` | **0** | Clean |
| **`surprise`** | `Pamir_Shughni` | 8 | Common function-word overlap only (`wāδ-en lůd: - māš-ām qaror-aθ-ik nīsc.` / `bādi lůd: - yā mu mūm disa-yi beaqli čūɣ̌ǰ.`) |

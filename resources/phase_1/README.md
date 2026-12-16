# Phase 1 External Lexical & Parallel Resources (`existing_set`)

Documentation and provenance of auxiliary resources used for Stage 1 pretraining and Stage 2 dictionary hint retrieval across the 5 `existing_set` languages (`ainu1240`, `gitx1241`, `lezg1247`, `natu1246`, `nyan1302`).

## Files

| File | Language | Description / Role | Source & Provenance |
| :--- | :--- | :--- | :--- |
| `ain_21_verses.conllu` | Hokkaido Ainu (`ainu1240`) | Morphologically annotated parallel Bible verses used for lexical harvesting and pretraining. | [taggedPBC (`ain-21_verses_annotated.conllu`)](https://raw.githubusercontent.com/lingdoc/taggedPBC/refs/heads/main/corpora/conllu-retagged/annotations/partial/ain-21_verses_annotated.conllu) |
| `ain_pbc_bible.conllu` | Hokkaido Ainu (`ainu1240`) | Word-aligned Ainu–English Parallel Bible Corpus (PBC) sentences used for Stage 1 translation pretraining and lexical extraction. | [taggedPBC (`ain-eng-tagged-ain-x-bible_parsed.conllu`)](https://raw.githubusercontent.com/lingdoc/taggedPBC/refs/heads/main/corpora/conllu/ain-eng-tagged-ain-x-bible_parsed.conllu) |
| `ain_batchelor_dict.pdf` | Hokkaido Ainu (`ainu1240`) | Searchable scan of John Batchelor's *An Ainu-English-Japanese Dictionary* (1905), parsed for vocabulary-filtered lexical hints. | [Internet Archive (`ainuenglishjapan00batcuoft`)](https://archive.org) |
| `git_gitsamnix_lexicon.txt` | Gitxsan (`gitx1241`) | Gitxsan–English TSV lexicon used for morpheme-compositional pretraining and dictionary hints. | [FirstVoices Gitsenimx](https://www.firstvoices.com/gitsenimx/words) |
| `git_hindle_rigsby_dict.pdf` | Gitxsan (`gitx1241`) | Searchable PDF of Lonnie Hindle & Bruce Rigsby's *A Short Practical Dictionary of the Gitksan Language* (1973), parsed for lexical hints. | Hindle & Rigsby (1973), *Northwest Anthropological Research Notes* 7(1) |
| `lez_pbc_bible.conllu` | Lezgian (`lezg1247`) | Word-aligned Lezgian–English Parallel Bible Corpus sentences (romanized) used for Stage 1 translation pretraining and PMI extraction. | [taggedPBC (`lez-eng-tagged-lez-x-bible_parsed_romanized.conllu`)](https://raw.githubusercontent.com/lingdoc/taggedPBC/refs/heads/main/corpora/conllu/lez-eng-tagged-lez-x-bible_parsed_romanized.conllu) |
| `lez_english_dict.pdf` | Lezgian (`lezg1247`) | Searchable Lezgi–English dictionary PDF parsed for Cyrillic/canonical headwords and verb stems. | Compiled Lezgi–English lexical reference |
| `ntu_pbc_bible.conllu` | Natügu (`natu1246`) | Word-aligned Natügu–English Parallel Bible Corpus sentences used for Stage 1 translation pretraining and PMI extraction. | [taggedPBC (`ntu-eng-tagged-ntu-x-bible_parsed.conllu`)](https://raw.githubusercontent.com/lingdoc/taggedPBC/refs/heads/main/corpora/conllu/ntu-eng-tagged-ntu-x-bible_parsed.conllu) |
| `nyb_pbc_bible.conllu` | Nyangbo (`nyan1302`) | Word-aligned Nyangbo–English Parallel Bible Corpus sentences used for Stage 1 translation pretraining and lexical extraction. | [taggedPBC (`nyb-eng-tagged-nyb-x-bible_parsed.conllu`)](https://raw.githubusercontent.com/lingdoc/taggedPBC/refs/heads/main/corpora/conllu/nyb-eng-tagged-nyb-x-bible_parsed.conllu) |
| `nyb_wordlist.csv` | Nyangbo (`nyan1302`) | Curated Nyangbo (Tutrugbu)–English wordlist derived from Roger Blench's comparative Ghana–Togo Mountain wordlists. | [Roger Blench (Academia.edu)](https://independent.academia.edu/RogerBlench) |
| `phase1_merged_lexicons.json` | All 5 `existing_set` languages | Derived unified lexicon mapping surface forms and stems to English gloss hints (deduplicated against dev/test splits). | Generated locally by `python harvest_phase1_lexicons.py` |

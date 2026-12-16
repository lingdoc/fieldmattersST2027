# Surprise Track External Lexical, Morphological & IGT Resources (`surprise`)

Documentation and provenance of auxiliary resources used for Stage 1 lexical/morphological pretraining, Stage 2 dictionary hint retrieval, and zero-overlap IGT augmentation across the 2 surprise languages (`yaku1245`, `shug1248`).

## Files

| File | Language | Description / Role | Source & Provenance |
| :--- | :--- | :--- | :--- |
| `sah_apertium_1000.txt` | Sakha (`yaku1245`) | Constraint-grammar morphologically analyzed Sakha corpus sample (1,000 lines) used for Stage 1 morphological pretraining. | [Apertium `apertium-sah`](https://github.com/apertium/apertium-sah) / [LREC 2022](https://aclanthology.org/2022.lrec-1.550.pdf) |
| `sah_apertium_1500.txt` | Sakha (`yaku1245`) | Constraint-grammar morphologically analyzed Sakha corpus sample (1,500 lines) used for Stage 1 morphological pretraining. | [Apertium `apertium-sah`](https://github.com/apertium/apertium-sah) / [LREC 2022](https://aclanthology.org/2022.lrec-1.550.pdf) |
| `sah_english_dict.pdf` | Sakha (`yaku1245`) | Searchable Sakha–English dictionary PDF parsed for headword glosses and stem-level hint retrieval. | Sakha–English lexical reference |
| `sah_puupankki.conllu` | Sakha (`yaku1245`) | Gloss-annotated Sakha CoNLL-U sentences converted from Latin/IPA to standard Sakha Cyrillic and DOBES Leipzig tags. | Puupankki Sakha CoNLL-U corpus |
| `sah_puupankki_clean.csv` | Sakha (`yaku1245`) | Derived Cyrillic-converted, deduplicated Sakha IGT table (verified 0% overlap with dev/test splits). | Generated locally by `python harvest_surprise_lexicons.py` |
| `sgh_corpus_results_1.csv` | Shughni (`shug1248`) | Glossed Shughni Pamir corpus export (part 1) parsed for IGT fine-tuning and lexicon extraction. | [LingHub Shughni Corpus](https://linghub.ru/shughni_corpus/) |
| `sgh_corpus_results_2.csv` | Shughni (`shug1248`) | Glossed Shughni Pamir corpus export (part 2) parsed for IGT fine-tuning and lexicon extraction. | [LingHub Shughni Corpus](https://linghub.ru/shughni_corpus/) |
| `sgh_corpus_results_47.csv` | Shughni (`shug1248`) | Full glossed Shughni Pamir corpus export parsed for IGT fine-tuning and lexicon extraction. | [LingHub Shughni Corpus](https://linghub.ru/shughni_corpus/) |
| `sgh_corpus_clean.csv` | Shughni (`shug1248`) | Derived unified, deduplicated Shughni IGT table (verified 0% overlap with dev/test splits). | Generated locally by `python harvest_surprise_lexicons.py` |
| `sgh_multilingual_dict.pdf` | Shughni (`shug1248`) | Searchable Shughni–Tajik–Russian–English dictionary PDF parsed for English headword gloss hints. | Shughni–Tajik–Russian–English Dictionary |
| `surprise_merged_lexicons.json` | Sakha (`yaku1245`), Shughni (`shug1248`) | Derived unified lexicon and Apertium analysis payload built by `harvest_surprise_lexicons.py`. | Generated locally by `python harvest_surprise_lexicons.py` |

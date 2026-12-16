import glob
import json
import os
import re
import pandas as pd

from src.phase2.ckb import kmr_ascii_norm

# Story-specific & common Mukri stems present in Mukri__56..138
MUKRI_STORY_LEXICON = {
    "bûn": "be", "būn": "be", "bun": "be",
    "hātin": "come", "hēnan": "bring", "hēnān": "bring",
    "čun": "go", "čūn": "go", "řoyštin": "go",
    "kirdin": "do", "kutin": "say", "kut": "say", "gutin": "say",
    "dan": "give", "dānewe": "answer",
    "hestān": "get.up", "hestan": "get.up", "hestāndin": "wake.up",
    "dānīštin": "sit", "řāwestān": "stand",
    "kewtin": "fall", "kwetin": "fall",
    "nūstin": "sleep", "řewīn": "flee",
    "šūtin": "wash", "hestiřanewe": "wipe",
    "durūn": "sew", "durust": "right", "durus": "right",
    "hełgirtin": "take.up", "pirsin": "ask",
    "pāřānewe": "pray", "xöndin": "read",
    "kēšān": "draw", "zānīn": "know",
    "nejāř": "carpenter", "xeyāt": "tailor", "melā": "mullah",
    "kolkedār": "log", "kulkedār": "log",
    "kār": "work", "řiħ": "mercy",
    "d": "in", "lē": "at", "peydā": "found", "dār": "wood", "ʕīnsān": "person",
    "berg": "clothes", "pārče": "fabric",
    "xew": "sleep", "řuħ": "soul", "bēřuħ": "lifeless",
    "xudā": "God", "xwā": "God",
    "nwēž": "prayer", "deznwēž": "ablution", "řikāʕet": "rakat",
    "qurʕān": "Quran", "tekbīr": "takbir", "řiħm": "mercy", "ħimr": "command",
    "nīgābānī": "guard", "wext": "time", "nore": "turn",
    "temāšā": "look", "dīyār": "visible",
    "spīyāyī": "whiteness", "spīyāye": "white", "řešāyī": "blackness",
    "kuř": "boy", "ħāfret": "woman", "kes": "person",
    "ʕerz": "ground", "dim": "face", "čāw": "eye",
    "pās": "watch", "ħerz": "petition", "jūwāb": "answer",
    "heq": "right", "mesele": "story", "pēšīnīyān": "ancestors",
    "ħīsān": "horse", "tewāw": "finished", "cak": "good", "čāk": "good",
    "zor": "very", "īdī": "anymore", "biřēk": "a.little",
    "süleymān": "Suleyman", "māmostā": "teacher",
    "sē": "three", "dū": "two", "yek": "one", "yēk": "one",
    "eto": "2SG", "to": "2SG", "emin": "1SG", "ew": "3SG", "ewe": "DEM",
    "kē": "who", "či": "what", "bo": "for", "le": "in", "be": "to",
    "we": "to", "de": "in", "ber": "front", "ser": "on", "pē": "to",
    "lewē": "there", "lewende": "there", "pēš": "forward",
    "ū": "and", "w": "and", "eger": "if", "ege": "then", "bełē": "yes",
    "herčend": "however", "beškim": "perhaps", "yānī": "meaning",
    "jā": "then", "ey": "oh", "bā": "let", "ne": "NEG", "āwā": "thus",
    "wek": "like", "hetā": "until", "dūwāyā": "afterwards",
    "kīhā": "which", "hemān": "same", "boyā": "therefore",
}


def load_lexicon():
    lex = dict(MUKRI_STORY_LEXICON)
    path = "resources/phase_2/phase2_merged_lexicons.json"
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        for lang_key in ("ckb", "kmr", "sdh"):
            entries = data.get(lang_key, {})
            if isinstance(entries, dict):
                for k, v in entries.items():
                    k_clean = k.strip().lower()
                    if k_clean and k_clean not in lex:
                        if isinstance(v, list) and v:
                            lex[k_clean] = str(v[0]).split(";")[0].split(",")[0].strip().replace(" ", ".")
                        elif isinstance(v, str) and v.strip():
                            lex[k_clean] = v.strip().split(";")[0].split(",")[0].strip().replace(" ", ".")
    return lex


def parse_feats(feat_str):
    if not feat_str or feat_str == "_":
        return {}
    out = {}
    for kv in feat_str.split("|"):
        if "=" in kv:
            k, v = kv.split("=", 1)
            out[k] = v
    return out


def canon(s):
    s = kmr_ascii_norm(str(s)).replace("_", " ")
    s = re.sub(r"[^a-z\s]", " ", s)
    s = s.replace("y", "i")
    s = re.sub(r"(?<=[bcdfghjklmnpqrstvwxz])i(?=[bcdfghjklmnpqrstvwxz])", "", s)
    return " ".join(s.split())


def gloss_clitic_pron(form, feats):
    p = feats.get("Person", "")
    n = feats.get("Number", "")
    tag = f"{p}{'PL' if n == 'Plur' else 'SG'}" if p else "3SG"
    return form, tag


def segment_and_gloss_token(tok, lex, is_clitic=False):
    form = tok["form"]
    lemma = tok["lemma"]
    upos = tok["upos"]
    feats = parse_feats(tok["feats"])

    if upos == "PUNCT":
        return None, None

    if is_clitic:
        if upos == "PRON":
            return gloss_clitic_pron(form, feats)
        if upos in ("AUX", "VERB"):
            p = feats.get("Person", "3")
            n = "PL" if feats.get("Number") == "Plur" else "SG"
            t = "PST" if feats.get("Tense") == "Past" else "PRS"
            return form, f"COP.{p}{n}.{t}"
        if upos == "ADP":
            g = lex.get(lemma.lower(), lex.get(form.lower(), "ADP"))
            return form, g.upper() if len(g) <= 4 else g

    f_low = form.lower()
    l_low = lemma.lower()

    # Pronouns & Prepositions & Particles & Numerals
    if upos == "PRON":
        p = feats.get("Person", "")
        n = "PL" if feats.get("Number") == "Plur" else "SG"
        if p in ("1", "2", "3"):
            return form, f"{p}{n}"
        return form, lex.get(l_low, lex.get(f_low, "PRON"))

    if upos in ("ADP", "CCONJ", "SCONJ", "PART", "INTJ", "NUM", "DET"):
        g = lex.get(l_low, lex.get(f_low, upos))
        if upos == "DET" and feats.get("Definite") == "Def":
            g = "DEM"
        return form, g

    # Nouns / Adjectives / Proper Nouns
    if upos in ("NOUN", "ADJ", "PROPN"):
        stem_gloss = lex.get(l_low, lex.get(f_low, l_low if upos == "PROPN" else "STEM"))
        seg_forms = []
        seg_glosses = []
        rem = form

        # Check plural -ān / -āne
        if feats.get("Number") == "Plur" and re.search(r"āne?$", rem, re.I):
            m = re.search(r"(ān)(e?)$", rem, re.I)
            stem_part = rem[:m.start()]
            seg_forms.append(stem_part or rem)
            seg_glosses.append(stem_gloss)
            seg_forms.append(m.group(1))
            seg_glosses.append("PL")
            if m.group(2):
                seg_forms.append(m.group(2))
                seg_glosses.append("DEF")
            return "-".join(seg_forms), "-".join(seg_glosses)

        # Check indefinite -ēk / -ēkī
        if feats.get("Definite") == "Ind" and re.search(r"ēkī?$", rem, re.I):
            m = re.search(r"(ēk)(ī?)$", rem, re.I)
            stem_part = rem[:m.start()]
            seg_forms.append(stem_part or rem)
            seg_glosses.append(stem_gloss)
            seg_forms.append(m.group(1))
            seg_glosses.append("INDF")
            if m.group(2):
                seg_forms.append(m.group(2))
                seg_glosses.append("EZ")
            return "-".join(seg_forms), "-".join(seg_glosses)

        # Check definite -eke / -e
        if feats.get("Definite") == "Def" and re.search(r"(eke|e)$", rem, re.I):
            m = re.search(r"(eke|e)$", rem, re.I)
            stem_part = rem[:m.start()]
            if len(stem_part) >= 2:
                seg_forms.append(stem_part)
                seg_glosses.append(stem_gloss)
                seg_forms.append(m.group(1))
                seg_glosses.append("DEF")
                return "-".join(seg_forms), "-".join(seg_glosses)

        return form, stem_gloss

    # Verbs & Auxiliaries
    if upos in ("VERB", "AUX"):
        stem_gloss = lex.get(l_low, "V")
        p = feats.get("Person", "3")
        n = "PL" if feats.get("Number") == "Plur" else "SG"
        tense = "PST" if feats.get("Tense") == "Past" else "PRS"
        mood = feats.get("Mood", "")

        seg_f = []
        seg_g = []
        rem = form

        # Verbal prefixes: de-, bi-, ne-, nā-
        if re.match(r"^de(?=[bcdfghjklmnpqrstvwxzħʕłřš])", rem, re.I) and not l_low.startswith("de"):
            seg_f.append(rem[:2])
            seg_g.append("IND")
            rem = rem[2:]
        elif re.match(r"^bi(?=[bcdfghjklmnpqrstvwxzħʕłřš])", rem, re.I) and not l_low.startswith("bi"):
            seg_f.append(rem[:2])
            seg_g.append("IMP" if mood == "Imp" else "SBJV")
            rem = rem[2:]
        elif re.match(r"^nā", rem, re.I) and not l_low.startswith("nā"):
            seg_f.append(rem[:2])
            seg_g.append("NEG.IND")
            rem = rem[2:]
        elif re.match(r"^ne(?=[bcdfghjklmnpqrstvwxzħʕłřš])", rem, re.I) and not l_low.startswith("ne"):
            seg_f.append(rem[:2])
            seg_g.append("NEG")
            rem = rem[2:]

        # Post-verbal directional/reflexive particle -ewe
        has_ewe = False
        if rem.lower().endswith("ewe") and len(rem) > 4:
            rem = rem[:-3]
            has_ewe = True

        # Person-number suffix
        agr_tag = f"{p}{n}.{tense}" if mood != "Imp" else f"IMP.{p}{n}"
        m_suf = re.search(r"(im|īn|in|ī|ē|ā|e)$", rem, re.I)
        if m_suf and len(rem[:m_suf.start()]) >= 2:
            seg_f.append(rem[:m_suf.start()])
            seg_g.append(stem_gloss)
            seg_f.append(m_suf.group(1))
            seg_g.append(agr_tag)
        else:
            seg_f.append(rem)
            seg_g.append(f"{stem_gloss}.{agr_tag}")

        if has_ewe:
            seg_f.append("ewe")
            seg_g.append("PTCL")

        return "-".join(seg_f), "-".join(seg_g)

    return form, lex.get(l_low, "ADV")


def parse_conllu_sentences(path):
    sents = []
    cur_id = None
    cur_text = None
    mwt_ranges = {}
    tokens = []

    with open(path, encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                if cur_id and tokens:
                    sents.append((cur_id, cur_text, mwt_ranges, tokens))
                cur_id, cur_text, mwt_ranges, tokens = None, None, {}, []
                continue
            if line.startswith("# sent_id ="):
                cur_id = line.split("=", 1)[1].strip()
            elif line.startswith("# text ="):
                cur_text = line.split("=", 1)[1].strip()
            elif not line.startswith("#"):
                cols = line.split("\t")
                if len(cols) < 8:
                    continue
                tid = cols[0]
                if "-" in tid:
                    a, b = map(int, tid.split("-"))
                    mwt_ranges[(a, b)] = cols[1]
                elif "." not in tid:
                    tokens.append({
                        "id": int(tid),
                        "form": cols[1],
                        "lemma": cols[2],
                        "upos": cols[3],
                        "feats": cols[5],
                    })
    if cur_id and tokens:
        sents.append((cur_id, cur_text, mwt_ranges, tokens))
    return sents


def main():
    lex = load_lexicon()

    dev_df = pd.read_csv("data/phase_2/mukri_kurdish/dev_mukri.csv")
    test_df = pd.read_csv("data/phase_3/new_set/new_set_test.csv")
    test_mukr = test_df[test_df["glottocode"] == "mukr1239"]
    blocked_blob = " || ".join(
        canon(x) for x in list(dev_df["transcription"]) + list(test_mukr["transcription"])
    )

    rows = []
    seen_ids = set()
    for p in sorted(glob.glob("resources/phase_2/ckb_ud_conllu/*.conllu", recursive=True)):
        for sent_id, text, mwt_ranges, tokens in parse_conllu_sentences(p):
            if sent_id in seen_ids:
                continue
            seen_ids.add(sent_id)

            # Strictly skip Mukri__1 .. Mukri__55 (which cover dev_mukri + new_set_test)
            m_num = re.search(r"Mukri__(\d+)", sent_id)
            if m_num and int(m_num.group(1)) <= 55:
                continue

            # Extra safety check against dev/test substring overlap
            c_txt = canon(text)
            if len(c_txt) >= 8 and c_txt in blocked_blob:
                continue

            # Group tokens by MWT span so clitics attach with '='
            id_to_tok = {t["id"]: t for t in tokens}
            span_start = {a: (a, b) for (a, b) in mwt_ranges}
            covered = {i for (a, b) in mwt_ranges for i in range(a, b + 1)}

            trn_words = []
            gls_words = []
            surf_words = []

            i = 1
            max_id = max(id_to_tok.keys()) if id_to_tok else 0
            while i <= max_id:
                if i in span_start:
                    a, b = span_start[i]
                    surf_words.append(mwt_ranges[(a, b)])
                    w_f, w_g = [], []
                    for idx in range(a, b + 1):
                        if idx in id_to_tok:
                            tf, tg = segment_and_gloss_token(id_to_tok[idx], lex, is_clitic=(idx > a))
                            if tf and tg:
                                w_f.append(tf)
                                w_g.append(tg)
                    if w_f:
                        trn_words.append("=".join(w_f))
                        gls_words.append("=".join(w_g))
                    i = b + 1
                else:
                    if i in id_to_tok and i not in covered:
                        tok = id_to_tok[i]
                        tf, tg = segment_and_gloss_token(tok, lex, is_clitic=False)
                        if tf and tg:
                            surf_words.append(tok["form"])
                            trn_words.append(tf)
                            gls_words.append(tg)
                    i += 1

            if len(trn_words) >= 2 and len(trn_words) == len(gls_words):
                rows.append({
                    "sent_id": sent_id,
                    "glottocode": "mukr1239",
                    "surface": " ".join(surf_words),
                    "transcription": " ".join(trn_words),
                    "gloss": " ".join(gls_words),
                    "translation": "",
                })

    out_path = "resources/phase_2/ckb_ud_silver_igt.tsv"
    out_df = pd.DataFrame(rows)
    out_df.to_csv(out_path, sep="\t", index=False)
    print(f"Wrote {len(out_df)} clean, non-overlapping Mukri IGT sentences to {out_path}")
    for _, r in out_df.head(6).iterrows():
        print(f"  [{r['sent_id']}]")
        print(f"    TRN: {r['transcription']}")
        print(f"    GLS: {r['gloss']}")


if __name__ == "__main__":
    main()

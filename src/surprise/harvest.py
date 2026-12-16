import csv
import glob
import json
import os
import re
import pandas as pd
from pypdf import PdfReader

from src import norm_clean
from src.surprise import LANG_MODULES
from src.surprise.sah import (
    SAKHA_EXTRA_LEX,
    clean_sakha_target_gloss,
    is_clean_sakha_row,
    normalize_sakha_gloss,
    sakha_latin_to_cyr,
)
from src.surprise.sgh import (
    SHUGHNI_EXTRA_LEX,
    clean_shughni_corpus_trn,
)


def parse_sakha_pdf_dict(pdf_path="resources/surprise/sah_english_dict.pdf"):
    lex = {}
    if not os.path.exists(pdf_path):
        return lex
    reader = PdfReader(pdf_path)
    for pg in reader.pages[1:]:
        txt = pg.extract_text() or ""
        for ln in txt.splitlines():
            m = re.match(r"^([а-яА-ЯёЁҕҥөһү]{2,})\s+(?:[A-Za-z]+\.?\s+)?([a-z][a-z\s,;-]{1,40})$", ln.strip())
            if m:
                w = m.group(1).lower()
                g = "_".join(m.group(2).split(",")[0].split(";")[0].strip().split()[:3])
                if g and len(g) >= 2 and w not in lex:
                    lex[w] = g
    return lex


def parse_puupankki_sakha(conllu_path="resources/surprise/sah_puupankki.conllu"):
    rows = []
    if not os.path.exists(conllu_path):
        return pd.DataFrame(rows)
    with open(conllu_path, encoding="utf-8", errors="replace") as f:
        block = []
        for raw in f:
            line = raw.rstrip("\r\n")
            if not line.strip():
                if block:
                    rows.append(block)
                    block = []
            else:
                block.append(line)
        if block:
            rows.append(block)

    parsed = []
    for blk in rows:
        eng = ""
        toks, gls = [], []
        for ln in blk:
            if ln.startswith("# text[eng] =") or ln.startswith("# text_en ="):
                eng = ln.split("=", 1)[1].strip()
            elif not ln.startswith("#") and "\t" in ln:
                cols = ln.split("\t")
                if len(cols) >= 10 and "-" not in cols[0] and "." not in cols[0]:
                    surf = sakha_latin_to_cyr(cols[1].strip())
                    m = re.search(r"Gloss=([^|]+)", cols[9])
                    g = normalize_sakha_gloss(m.group(1).strip()) if m else ""
                    if surf and g and g != "_":
                        toks.append(surf)
                        gls.append(clean_sakha_target_gloss(g))
        if len(toks) >= 2 and len(toks) == len(gls):
            parsed.append({
                "transcription": " ".join(toks),
                "glosses": " ".join(gls),
                "translation": eng,
                "glottocode": "yaku1245",
            })
    return pd.DataFrame(parsed)


def parse_apertium_sakha(paths=("resources/surprise/sah_apertium_1000.txt", "resources/surprise/sah_apertium_1500.txt")):
    pairs = []
    seen = set()
    for path in paths:
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8", errors="replace") as f:
            cur_w = None
            for raw in f:
                ln = raw.strip()
                m_w = re.match(r'^"<([^>]+)>"$', ln)
                if m_w:
                    cur_w = m_w.group(1).strip()
                    continue
                if cur_w and ln.startswith('"') and len(cur_w) >= 3 and cur_w.lower() not in seen:
                    m_a = re.match(r'^"([^"]+)"\s+(.*)$', ln)
                    if m_a:
                        lemma = m_a.group(1).lower()
                        tags = m_a.group(2).split()
                        mapped = []
                        tset = set(tags)
                        if "pl" in tset:
                            mapped.append("PL")
                        if "px3sg" in tset:
                            mapped.append("POSS.3SG")
                        elif "px1sg" in tset:
                            mapped.append("POSS.1SG")
                        elif "px2sg" in tset:
                            mapped.append("POSS.2SG")
                        for c_src, c_dst in [("acc", "ACC"), ("dat", "DAT"), ("abl", "ABL"), ("ins", "INS"), ("loc", "LOC"), ("gen", "GEN")]:
                            if c_src in tset:
                                mapped.append(c_dst)
                        if "aor" in tset and "p3" in tset and "sg" in tset:
                            mapped.append("PRS[3SG]")
                        elif "past" in tset and "p3" in tset and "sg" in tset:
                            mapped.append("PST[3SG]")
                        elif "aor" in tset:
                            mapped.append("PRS")
                        elif "past" in tset:
                            mapped.append("PST")
                        if mapped:
                            seen.add(cur_w.lower())
                            pairs.append([cur_w, f"{lemma}-{'-'.join(mapped)}"])
                    cur_w = None
    return pairs


def parse_shughni_corpus_csvs():
    rows = []
    for fn in sorted(glob.glob("resources/surprise/sgh_corpus_results_*.csv")):
        if not os.path.exists(fn):
            continue
        with open(fn, encoding="utf-8", errors="replace") as f:
            first_line = f.readline()
            f.seek(0)
            delim = "\t" if first_line.count("\t") >= 10 else ","
            reader = csv.reader(f, delimiter=delim)
            for parts in reader:
                if len(parts) >= 21:
                    trn = clean_shughni_corpus_trn(parts[17])
                    trans = parts[18].strip()
                    seg = parts[19].strip()
                    gls = " ".join(parts[20].strip().split())
                    if trn and gls and len(trn.split()) >= 2:
                        rows.append({
                            "transcription": trn,
                            "segmentation": seg,
                            "glosses": gls,
                            "translation": trans,
                            "glottocode": "shug1248",
                        })
    return pd.DataFrame(rows)


def parse_shughni_pdf_dict(pdf_path="resources/surprise/sgh_multilingual_dict.pdf"):
    lex = {}
    if not os.path.exists(pdf_path):
        return lex
    reader = PdfReader(pdf_path)
    for pg in reader.pages[1:]:
        txt = pg.extract_text() or ""
        for ln in txt.splitlines():
            parts = [p.strip() for p in ln.split("  ") if p.strip()]
            if len(parts) >= 2:
                head = parts[0].split()[0].strip(".,;:()[]").lower()
                eng = parts[-1]
                words = re.findall(r"[A-Za-z]+", eng)
                if len(head) >= 2 and 1 <= len(words) <= 3 and not re.search(r"[а-яА-ЯёЁ]", head):
                    g = "_".join(w.lower() for w in words)
                    if head not in lex and len(g) >= 2:
                        lex[head] = g
    return lex


def harvest_surprise(g_df, p_df, langs_filter=None, include_dev=False):
    sakha_test = pd.read_csv(LANG_MODULES["sah"].CONFIG["test_path"])
    shughni_test = pd.read_csv(LANG_MODULES["sgh"].CONFIG["test_path"])
    sakha_dev = pd.read_csv(LANG_MODULES["sah"].CONFIG["dev_path"])
    shughni_dev = pd.read_csv(LANG_MODULES["sgh"].CONFIG["dev_path"])

    forbidden_frames = [sakha_test, shughni_test]
    if not include_dev:
        forbidden_frames.extend([sakha_dev, shughni_dev])

    forbidden_clean = set(
        pd.concat(forbidden_frames, ignore_index=True)["transcription"]
        .dropna()
        .apply(norm_clean)
    )

    os.makedirs("resources/surprise", exist_ok=True)
    print("=== HARVESTING SURPRISE TRACK PER-LANGUAGE LEXICONS & CLEAN IGT ===")

    if not langs_filter or "sah" in langs_filter:
        cfg = LANG_MODULES["sah"].CONFIG
        sakha_pdf_lex = parse_sakha_pdf_dict()
        puup_df = parse_puupankki_sakha()
        if not puup_df.empty:
            puup_df["clean_t"] = puup_df["transcription"].apply(norm_clean)
            puup_df = puup_df[~puup_df["clean_t"].isin(forbidden_clean)].drop(columns=["clean_t"]).reset_index(drop=True)
            puup_df.to_csv(cfg["puupankki_clean"], index=False)

        yaku_frames = [
            g_df[g_df["glottocode"] == "yaku1245"][["transcription", "glosses", "translation"]],
            p_df[p_df["glottocode"] == "yaku1245"][["transcription", "glosses", "translation"]],
            puup_df[["transcription", "glosses", "translation"]] if not puup_df.empty else pd.DataFrame(),
        ]
        if include_dev:
            yaku_frames.append(sakha_dev[["transcription", "glosses", "translation"]])

        raw_yaku = pd.concat(yaku_frames, ignore_index=True).dropna(subset=["transcription", "glosses"])

        raw_yaku["transcription"] = raw_yaku["transcription"].apply(sakha_latin_to_cyr)
        raw_yaku["glosses"] = raw_yaku["glosses"].apply(normalize_sakha_gloss).apply(clean_sakha_target_gloss)
        raw_yaku = raw_yaku[raw_yaku.apply(lambda r: is_clean_sakha_row(r["transcription"], r["glosses"]), axis=1)].copy()
        raw_yaku["clean_t"] = raw_yaku["transcription"].apply(norm_clean)
        raw_yaku = raw_yaku[~raw_yaku["clean_t"].isin(forbidden_clean)].drop_duplicates(subset=["clean_t"]).reset_index(drop=True)

        yaku_lex = dict(sakha_pdf_lex)
        for _, r in raw_yaku.iterrows():
            t_toks = str(r["transcription"]).lower().split()
            g_toks = str(r["glosses"]).split()
            if len(t_toks) == len(g_toks):
                for w, g in zip(t_toks, g_toks):
                    wc = w.strip(".,?!\"'«»—:;()-")
                    if len(wc) >= 2 and g not in {".", ",", "?", "!"}:
                        yaku_lex[wc] = g
        yaku_lex.update(SAKHA_EXTRA_LEX)

        out_path = cfg["merged_lexicon"]
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(yaku_lex, f, ensure_ascii=False, indent=2)

        apertium_pairs = parse_apertium_sakha()
        with open("resources/surprise/sah_apertium_pairs.json", "w", encoding="utf-8") as f:
            json.dump(apertium_pairs, f, ensure_ascii=False, indent=2)

        print(
            f"  sah (yaku1245) -> {out_path}: {len(yaku_lex)} entries | "
            f"{len(puup_df)} Puupankki rows | {len(apertium_pairs)} Apertium analyses"
        )

    if not langs_filter or "sgh" in langs_filter:
        cfg = LANG_MODULES["sgh"].CONFIG
        shug_pdf_lex = parse_shughni_pdf_dict()
        shug_igt_df = parse_shughni_corpus_csvs()
        if not shug_igt_df.empty:
            shug_igt_df["clean_t"] = shug_igt_df["transcription"].apply(norm_clean)
            shug_igt_df = (
                shug_igt_df[~shug_igt_df["clean_t"].isin(forbidden_clean)]
                .drop_duplicates(subset=["clean_t"])
                .drop(columns=["clean_t"])
                .reset_index(drop=True)
            )
            shug_igt_df.to_csv(cfg["corpus_clean"], index=False)

        shug_lex_df = shug_igt_df
        if include_dev:
            shug_lex_df = pd.concat(
                [shug_igt_df, shughni_dev[["transcription", "glosses", "translation"]]],
                ignore_index=True,
            ).dropna(subset=["transcription", "glosses"])

        shug_lex = dict(shug_pdf_lex)
        for _, r in shug_lex_df.iterrows():
            t_toks = str(r["transcription"]).lower().split()
            g_toks = str(r["glosses"]).split()
            if len(t_toks) == len(g_toks):
                for w, g in zip(t_toks, g_toks):
                    wc = w.strip(".,?!\"'«»—:;()-")
                    if len(wc) >= 2 and g not in {".", ",", "?", "!"}:
                        shug_lex[wc] = g
        shug_lex.update(SHUGHNI_EXTRA_LEX)

        out_path = cfg["merged_lexicon"]
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(shug_lex, f, ensure_ascii=False, indent=2)

        print(f"  sgh (shug1248) -> {out_path}: {len(shug_lex)} entries | {len(shug_igt_df)} Pamir corpus rows")

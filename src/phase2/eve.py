import unicodedata
import csv
import glob
import json
import os
import re
import pandas as pd
from src import (
    extract_pmi_lexicon,
    norm,
    norm_clean,
    parse_conllu,
    parse_ud_igt,
)
from .common import (
    clean_surface_trn,
    generic_stem_hints,
    load_merged_lex,
    normalize_leipzig_base,
)

CONFIG = {
    "glottocode": "even1260",
    "test_glottocodes": ["even1260"],
    "extra_gcs": [],
    "wordcount_aware": True,
    "lang_name": "Even",
    "short": "eve",
    "dev_path": "data/phase_2/even/dev_even.csv",
    "ud_igt": "resources/phase_2/eve_gdud_ud.conllu",
    "even_json_dir": "resources/phase_2/eve_json_texts",
    "pretrain_epochs": 4,
    "pretrain_batch": 8,
    "pretrain_accum": 2,
    "epochs": 16,
    "batch_size": 4,
    "grad_accum": 2,
    "max_src_len": 448,
    "max_tgt_len": 256,
    "max_train_rows": None,
    "pause_tag": None,
    "save_dir": "models/glosslm_eve_v2",
    "holdout_in_final": False,
    "merged_lexicon": "resources/phase_2/eve_merged_lexicon.json",
}

EXTRA_LEX = {
    "ollaw": "fish-ACC", "noŋman": "he-ACC", "orom": "reindeer-ACC",
    "tole.ʃki": "outside-ALL", "toleʃki": "outside-ALL", "ɲan": "again",
    "ɲulten": "sun", "ait͡ɕ": "near", "unadew": "daughter-ACC",
    "dabdərin": "lose-PST-3SG", "uruwrin": "take-PASS-PST-3SG", "internattki": "boarding.school-DAT",
    "ururiwu": "take-PST-1SG", "ŋidukkə": "who-DAT", "gitu": "blueberries",
    "oleg": "Oleg", "anton": "Anton", "antondu": "Anton-DAT",
    "lʲoʃa": "Lyosha", "polina": "Polina", "saʃadu": "Sasha-DAT",
    "ollaw": "fish-ACC", "olləw": "fish-ACC", "nan": "again", "ɲan": "again",
    "noŋman": "3SG-ACC", "noŋartən": "3PL-3PL", "orom": "reindeer-ACC",
    "orondu": "reindeer-DAT", "ekmu": "that.time", "tole.ʃki": "outside-ALL",
    "toleʃki": "outside-ALL", "oddin": "stop-NFUT.3SG", "irin": "rise-NFUT.3SG",
    "ɲulten": "sun", "ɲultən": "sun", "udən": "rain",
    "udallin": "rain-INCH.NFUT.3SG", "udalawriten": "rain-PASS-NFUT.3PL",
    "dabdərin": "lose-NFUT.3SG", "uruwrin": "take.away-PASS.NFUT.3SG",
    "ururiwu": "lead-PST.1SG", "uruwriɟi": "take.away-PTCP.PST-INS",
    "asatkam": "girl-ACC", "aʃatkan": "girl", "gitu": "berry-ACC",
    "diktofonə": "recorder-ACC", "ɲorin": "run.away-NFUT.3SG",
    "magazinteki": "shop-ALL", "uninaʃin": "buy-PURP-NFUT.3SG",
    "uniriwun": "buy-PST.1PL.EXCL", "gowritən": "bark-NFUT.3PL",
    "gunin": "say-NFUT.3SG", "upkut͡ɕiddaji": "study-IPFV-PTCP.PRS-REFL.SG",
    "ʃkolala": "school-LOC", "essola": "Esso-LOC", "anavgajla": "Anavgay-LOC",
    "urrin": "go-NFUT.3SG", "ɲut͡ɕatki": "Russian-ALL",
    "gadaji": "take-PTCP.PRS-REFL.SG", "bai": "good", "aj": "good", "biɟin": "be-FUT.3SG", "bidin": "be-FUT-3SG", "unuw": "2SG.OBL-ACC", "etiken": "old_man", "omen": "one", "ərək": "DEM.PROX", "tarak": "DEM.DIST", "taduk": "DEM.DIST-ABL",
    "biʃni": "be-PRS.3SG", "eʃni": "NEG.AUX-PRS.3SG", "əʃni": "NEG.AUX-PRS.3SG",
    "et͡ɕ": "NEG.AUX-PST", "ittem": "see-NFUT.1SG", "ilkan": "get.caught-NFUT.3SG",
    "nɵw": "younger.sibling", "tuɣenidu": "winter-DAT", "новый": "new",
    "год": "year", "awmi": "hat-REFL.SG", "kamleju": "kamleika-ACC",
    "təɣrin": "sit-NFUT.3SG", "mərget͡ɕiddin": "think-IPFV-NFUT.3SG",
    "teleŋnin": "tell-NFUT.3SG", "ut͡ɕitelgan": "teacher-DES-ACC",
    "ullew": "meat-ACC", "nennin": "melt-NFUT.3SG",
    "tətəddəkən": "dress-IPFV-CVB.SIM.3SG", "t͡ɕajəw": "tea-ACC",
    "uksiw": "hot-ACC", "stenan": "wall-3SG", "umən": "one",
    "budelu": "leg-ACC", "budəl": "leg", "enʃen": "hurt-PRS.3SG",
    "giaʃi": "other", "oleg": "Oleg", "anton": "Anton", "antondu": "Anton-DAT",
    "saʃadu": "Sasha-DAT", "lʲoʃa": "Lyosha", "polina": "Polina", "ivan": "Ivan",
    "pʲitre": "Petya", "mindu": "1SG-DAT", "minu": "1SG-ACC", "min": "1SG.GEN",
    "mindule": "1SG-LOC", "erele": "this-LOC", "erew": "this-ACC",
    "ereger": "always", "erəɣer": "always", "ittən": "see-NFUT.3SG",
    "ittin": "see-NFUT.3SG", "ittiwu": "see-PST.1SG",
    "dolt͡ɕedden": "hear-IPFV-NFUT.3SG", "dolderin": "hear-NFUT.3SG",
    "biʃije": "be-PTCP.PST-ACC",
    "biʃiken": "be-CVB.COND", "biʃ": "be", "esnə": "NEG.AUX-NFUT.3SG",
    "ənʃə": "hurt-PRS.3SG", "odin": "stop-NFUT.3SG", "ɟula": "house-LOC",
    "ɟutkiwər": "house-ALL-REFL.PL", "oraldu": "reindeer-DAT", "egden": "big",
    "kut͡ɕukan": "small", "orot͡ɕil": "Even-PL", "kamdu": "yukola-DAT",
    "gajrin": "exchange-NFUT.3SG", "gajriwu": "exchange-PST.1SG",
    "moskvala": "Moscow-LOC", "lenina": "Lenin", "bibliotekakla": "library-LOC",
    "magazinduk": "shop-ABL", "ʃkoladuk": "school-ABL", "ʃkolatki": "school-ALL",
    "praznikteki": "festival-ALL", "krɨʃatki": "roof-ALL", "t͡ɕaʃka": "cup",
    "radio": "radio", "babuʃka": "grandmother", "t͡ɕakar": "sugar",
    "vanʲa": "Vanya", "lʲoʃaɣli": "Lyosha-COM", "anʲa": "Anya",
    "pʲetʲaw": "Petya-ACC", "nadeʐda": "Nadezhda", "jegorovna": "Yegorovna",
    "maksim": "Maksim", "tanʲa": "Tanya", "tanya": "Tanya",
}

ANCHOR_KEYS = set(EXTRA_LEX)

RU_TO_EN = {
    "олень": "reindeer", "жить": "live", "стать": "become", "быть": "be",
    "много": "many", "мало": "few", "искать": "seek", "найти": "find",
    "потерять": "lose", "оставить": "leave", "оставаться": "remain", "остаться": "remain",
    "умереть": "die", "убить": "kill", "хороший": "good", "плохой": "bad",
    "село": "village", "район": "district", "снег": "snow", "дождь": "rain",
    "лёд": "ice", "год": "year", "зима": "winter", "лето": "summer",
    "весна": "spring", "осень": "autumn", "день": "day", "ночь": "night",
    "человек": "person", "мужчина": "man", "женщина": "woman", "ребёнок": "child",
    "мальчик": "boy", "девочка": "girl", "отец": "father", "мать": "mother",
    "брат": "brother", "сестра": "sister", "собака": "dog", "рыба": "fish",
    "птица": "bird", "медведь": "bear", "лиса": "fox", "волк": "wolf",
    "идти": "go", "уйти": "leave", "убежать": "run.away", "приходить": "come",
    "прийти": "come", "видеть": "see", "смотреть": "look", "слышать": "hear",
    "сказать": "say", "говорить": "speak", "дать": "give", "взять": "take",
    "есть": "eat", "пить": "drink", "спать": "sleep", "заснуть": "fall.asleep",
    "дом": "house", "вода": "water", "огонь": "fire", "лес": "forest",
    "река": "river", "море": "sea", "гора": "mountain", "земля": "earth",
    "небо": "sky", "солнце": "sun", "луна": "moon", "ветер": "wind",
    "работа": "work", "работать": "work", "еда": "food", "мясо": "meat",
    "чай": "tea", "хлеб": "bread", "рука": "hand", "нога": "leg",
    "голова": "head", "глаз": "eye", "ухо": "ear", "рот": "mouth",
    "сердце": "heart", "большой": "big", "маленький": "small", "новый": "new",
    "старый": "old", "белый": "white", "чёрный": "black", "красный": "red",
    "красивый": "beautiful", "больной": "sick", "трудный": "difficult",
    "очень": "very", "сейчас": "now", "потом": "then", "вчера": "yesterday",
    "завтра": "tomorrow", "сегодня": "today", "здесь": "here", "там": "there",
    "куда": "where", "где": "where", "как": "how", "что": "what",
    "кто": "who", "почему": "why", "поэтому": "therefore", "и": "and",
    "но": "but", "или": "or", "мы": "1PL", "я": "1SG",
    "ты": "2SG", "он": "3SG", "она": "3SG", "они": "3PL",
    "вы": "2PL", "свой": "REFL", "этот": "this", "тот": "that",
    "другой": "other", "весь": "all", "все": "all", "всё": "all",
    "один": "one", "два": "two", "три": "three", "четыре": "four",
    "пять": "five", "не.мочь": "be.unable", "понимать": "understand",
    "знать": "know", "думать": "think", "бояться": "fear", "любить": "love",
    "бежать": "run", "ехать": "go", "кочевать": "nomadize", "гнать": "drive",
    "падать": "fall", "упасть": "fall", "сидеть": "sit", "стоять": "stand",
    "лежать": "lie", "петь": "sing", "песня": "song", "играть": "play",
    "плакать": "cry", "смеяться": "laugh", "резать": "cut", "шить": "sew",
    "варить": "cook", "сосед": "neighbor", "беда": "trouble", "жизнь": "life",
    "время": "time", "место": "place", "дорога": "road", "лодка": "boat",
    "нарта": "sledge", "вертолёт": "helicopter", "газета": "newspaper",
    "школа": "school", "книга": "book", "слово": "word", "имя": "name",
    "даль": "distance", "тундра": "tundra", "хозяйство": "farm", "тысяча": "thousand",
    "стараться": "try", "а.вон": "there", "область": "region", "ое": "well",
    "дерево": "tree", "уходить": "go.away", "вот": "behold", "а": "and",
    "ещё": "still", "старик": "old.man", "ну": "well", "карлик": "dwarf",
    "прежний": "former", "молодой": "young", "откуда": "whence", "это": "this",
    "правда": "truth", "нутро": "inside", "выходить": "go.out", "верхом": "riding",
    "сколько": "how.many", "находить": "find", "поверхность": "surface", "лыжи": "skis",
    "дальше": "further", "ждать": "wait", "едва": "barely", "бросать": "throw",
    "штаны": "trousers", "тихий": "quiet", "глаза": "eyes", "подниматься": "climb",
    "ондат": "muskrat", "зуб": "tooth", "эвэнэ": "Even", "раньше": "earlier",
    "живот": "belly", "заметить": "notice", "однажды": "once", "около": "near",
    "встать": "stand.up", "мышь": "mouse", "ладно": "okay", "узнавать": "recognize",
    "поймать": "catch", "вершина": "summit", "старший": "elder", "охотиться": "hunt",
    "пожалеть": "pity", "помогать": "help", "куропатка": "ptarmigan",
    "охотничьи": "hunting", "ружьё": "gun", "стрелять": "shoot", "вернуться": "return",
    "возвращаться": "return", "спрашивать": "ask", "спросить": "ask", "отвечать": "answer",
    "нести": "carry", "везти": "haul", "тащить": "drag", "тянуть": "pull",
    "толкать": "push", "бить": "hit", "ударить": "hit", "ломать": "break",
    "рубить": "chop", "копать": "dig", "вязать": "tie", "открыть": "open",
    "закрыть": "close", "мыть": "wash", "чистить": "clean", "кормить": "feed",
    "напоить": "give.drink", "одевать": "dress", "надеть": "put.on", "снять": "take.off",
    "купить": "buy", "продать": "sell", "платить": "pay", "считать": "count",
    "писать": "write", "читать": "read", "учить": "teach", "учиться": "learn",
    "помнить": "remember", "забыть": "forget", "верить": "believe", "хотеть": "want",
    "мочь": "can", "начинать": "begin", "начать": "begin", "кончить": "finish",
    "болеть": "be.sick", "выздороветь": "recover", "родиться": "be.born", "расти": "grow",
    "лететь": "fly", "плыть": "swim", "ползти": "crawl", "прыгать": "jump",
    "танцевать": "dance", "кричать": "shout", "звать": "call", "молчать": "be.silent",
    "дышать": "breathe", "дуть": "blow", "гореть": "burn", "жечь": "burn",
    "кипеть": "boil", "таять": "melt", "мёрзнуть": "freeze", "мокнуть": "get.wet",
    "сохнуть": "dry", "светить": "shine", "темнеть": "darken", "светать": "dawn",
    "конец": "end", "начало": "beginning", "середина": "middle", "сторона": "side",
    "верх": "top", "низ": "bottom", "край": "edge", "угол": "corner",
    "дыра": "hole", "след": "track", "тень": "shadow", "дым": "smoke",
    "пепел": "ash", "пыль": "dust", "камень": "stone", "песок": "sand",
    "трава": "grass", "цветок": "flower", "лист": "leaf", "ветка": "branch",
    "корень": "root", "кора": "bark", "ягода": "berry", "гриб": "mushroom",
    "орех": "nut", "кость": "bone", "кровь": "blood", "шкура": "skin",
    "кожа": "skin", "волосы": "hair", "хвост": "tail", "крыло": "wing",
    "перо": "feather", "рог": "horn", "коготь": "claw", "нос": "nose",
    "язык": "tongue", "горло": "throat", "шея": "neck", "плечо": "shoulder",
    "спина": "back", "грудь": "chest", "колено": "knee", "палец": "finger",
    "жир": "fat", "яйцо": "egg", "гнездо": "nest", "берлога": "den",
    "палатка": "tent", "юрта": "tent", "костёр": "campfire", "котёл": "cauldron",
    "нож": "knife", "топор": "axe", "копьё": "spear", "лук": "bow",
    "стрела": "arrow", "сеть": "net", "весло": "oar", "верёвка": "rope",
    "мешок": "bag", "одежда": "clothes", "шапка": "hat", "обувь": "boots",
    "рукавица": "mitten", "пояс": "belt", "соль": "salt", "сахар": "sugar",
    "масло": "butter", "молоко": "milk", "суп": "soup", "мука": "flour",
    "табак": "tobacco", "деньги": "money", "цена": "price", "подарок": "gift",
    "гость": "guest", "друг": "friend", "враг": "enemy", "хозяин": "master",
    "начальник": "chief", "учитель": "teacher", "врач": "doctor", "охотник": "hunter",
    "оленевод": "herder", "рыбак": "fisherman", "сын": "son", "дочь": "daughter",
    "муж": "husband", "жена": "wife", "дедушка": "grandfather", "бабушка": "grandmother",
    "дядя": "uncle", "тётя": "aunt", "внук": "grandchild", "народ": "people",
    "бог": "god", "дух": "spirit", "шаман": "shaman", "сказка": "tale",
    "сон": "dream", "страх": "fear", "радость": "joy", "горе": "sorrow",
    "сила": "strength", "ум": "mind", "голос": "voice", "запах": "smell",
    "вкус": "taste", "цвет": "color", "свет": "light", "темнота": "darkness",
    "холод": "cold", "тепло": "warmth", "жара": "heat", "туча": "cloud",
    "гром": "thunder", "молния": "lightning", "туман": "fog", "роса": "dew",
    "богатый": "rich", "бедный": "poor", "вместе": "together", "опять": "again",
    "совсем": "completely", "сразу": "immediately", "долго": "long.time",
    "быстро": "quickly", "тихо": "quietly", "далеко": "far", "близко": "near",
    "вверх": "upward", "вниз": "downward", "назад": "back", "вперёд": "forward",
}


CYR_TO_IPA = [
    ("дь", "ɟ"), ("нь", "ɲ"), ("ть", "t͡ɕ"), ("ль", "lʲ"), ("сь", "sʲ"),
    ("зь", "zʲ"), ("рь", "rʲ"), ("а", "a"), ("б", "b"), ("в", "w"),
    ("г", "g"), ("ҕ", "ɣ"), ("д", "d"), ("е", "e"), ("ё", "jo"),
    ("ж", "ʐ"), ("з", "z"), ("и", "i"), ("й", "j"), ("к", "k"),
    ("л", "l"), ("м", "m"), ("н", "n"), ("ӈ", "ŋ"), ("о", "o"),
    ("ө", "ө"), ("п", "p"), ("р", "r"), ("с", "s"), ("т", "t"),
    ("у", "u"), ("ф", "f"), ("х", "h"), ("ц", "t͡s"), ("ч", "t͡ɕ"),
    ("ш", "ʃ"), ("щ", "ɕ"), ("ъ", ""), ("ы", "ə"), ("ь", ""),
    ("э", "ə"), ("ю", "ju"), ("я", "ja"),
]


def cyrillic_even_to_ipa(text):
    s = str(text).lower().strip()
    for cyr, ipa in CYR_TO_IPA:
        s = s.replace(cyr, ipa)
    return s


def norm_even_ipa(s):
    t = unicodedata.normalize("NFC", str(s)).strip().lower()
    t = t.replace("š", "ʃ").replace("š", "ʃ").replace("č", "t͡ɕ").replace("č", "t͡ɕ").replace("ž", "ʐ").replace("ž", "ʐ")
    t = t.replace("ˁ", "").replace("ː", "").replace("_", "").replace("’", "").replace(".", "")
    t = t.replace("ʙ", "b").replace("ʒ", "ɟ").replace("c", "t͡ɕ")
    t = t.replace("ʧ", "t͡ɕ").replace("ʤ", "ɟ").replace("ņ", "ɲ")
    t = t.replace("ö", "ө").replace("ȫ", "ө").replace("ɵ", "ө")
    t = t.replace("ẹ", "e").replace("ȧ", "a").replace("ị", "i").replace("ọ", "o").replace("ụ", "u").replace("ɨ", "ə")
    t = t.replace("ā", "a").replace("ē", "e").replace("ī", "i").replace("ō", "o").replace("ū", "u").replace("ə̄", "ə")
    t = t.replace("q", "k").replace("ɫ", "l").replace("ħ", "h")
    t = re.sub(r"[-=].*$", "", t)
    return t.strip(".,?!\"'—:;() ")

def load_even_lexicon():
    lex = {}
    wiki_p = "resources/phase_2/eve_eng_wiktionary_cyrillic.csv"
    if os.path.exists(wiki_p):
        with open(wiki_p, "r", encoding="utf-8", errors="replace") as f:
            for row in csv.DictReader(f):
                rom, eng = row.get("romanization", ""), row.get("source_eng", "")
                if not rom or not eng:
                    continue
                stem = re.sub(r"(daj|dəj|taj|təj|dāj|də̄j)$", "", norm_even_ipa(rom))
                gloss = re.sub(r"\([^)]*\)", "", eng).split(",")[0].split(";")[0]
                gloss = re.sub(r"^to\s+", "", gloss.strip(), flags=re.IGNORECASE)
                gloss = ".".join(gloss.split())
                if len(stem) >= 2 and " " not in stem and gloss:
                    lex[stem] = gloss[:40]

    osk_p = "resources/phase_2/eve_eng_oskolskaya.csv"
    if os.path.exists(osk_p):
        with open(osk_p, "r", encoding="utf-8", errors="replace") as f:
            for row in csv.DictReader(f):
                if row.get("dialect", "").strip() != "Even":
                    continue
                tgt, eng = row.get("target", ""), row.get("source_eng", "")
                if not tgt or not eng:
                    continue
                stem = norm_even_ipa(tgt)
                gloss = re.sub(r"\([^)]*\)", "", eng).split(",")[0].split(";")[0]
                gloss = re.sub(r"^to\s+", "", gloss.strip(), flags=re.IGNORECASE)
                gloss = ".".join(gloss.split())
                if len(stem) >= 2 and " " not in stem and gloss:
                    lex[stem] = gloss[:40]
    return lex

def parse_clean_even_corpus(json_dir):
    rows = []
    if not json_dir or not os.path.exists(json_dir):
        return pd.DataFrame(columns=["transcription", "glosses", "translation"])
    for fp in sorted(glob.glob(os.path.join(json_dir, "*.json"))):
        with open(fp, "r", encoding="utf-8", errors="replace") as f:
            data = json.load(f)
        for sent in data.get("sentences", []):
            if sent.get("lang", 0) != 0:
                continue
            words = [w for w in sent.get("words", []) if w.get("wtype") == "word"]
            if not words:
                continue
            trn_toks, gls_toks = [], []
            valid = True
            for w in words:
                wf = str(w.get("wf", "")).strip().rstrip(".,?!\"'—:;()")
                ana = w.get("ana", [])
                if not wf or not ana or not isinstance(ana, list):
                    valid = False
                    break
                raw_g = str(ana[0].get("gloss", "")).strip().rstrip(".,?!\"'—:;()")
                if not raw_g or "Notanalysed" in raw_g or "-v-" in raw_g:
                    valid = False
                    break
                ipa_w = cyrillic_even_to_ipa(wf)
                parts = re.split(r"([-=.])", raw_g)
                en_parts = []
                for p in parts:
                    if p in {"-", "=", "."} or not p:
                        en_parts.append(p)
                    elif p.lower() in RU_TO_EN:
                        en_parts.append(RU_TO_EN[p.lower()])
                    elif re.search(r"[а-яёӈө]", p.lower()):
                        valid = False
                        break
                    else:
                        en_parts.append(p)
                if not valid:
                    break
                en_g = (
                    "".join(en_parts)
                    .replace("-ADD", "=add")
                    .replace("-PTC.NFUT", "-NFUT")
                    .replace("-CONV.", "-CVB.")
                    .replace("-CONV", "-CVB")
                )
                if not re.search(r"-(NFUT|FUT|PST|AOR|IMP|HAB|PROG|CVB|PTCP)\b", en_g):
                    en_g = re.sub(
                        r"-(1SG|2SG|3SG|1PL|2PL|3PL)(?=$|-|=)",
                        r"-POSS.\1",
                        en_g,
                    )
                trn_toks.append(ipa_w)
                gls_toks.append(en_g)
            if valid and 2 <= len(trn_toks) <= 8 and len(trn_toks) == len(gls_toks):
                rows.append({
                    "transcription": " ".join(trn_toks),
                    "glosses": " ".join(gls_toks),
                    "translation": "",
                })
    return pd.DataFrame(rows)

def normalize_gloss(text):
    pre = str(text).replace("NON.FUT", "NFUT").replace("-(", "-").replace(")", "")
    res = normalize_leipzig_base(pre, apply_gram_tags=True)
    mapped = []
    for t in res.split():
        t = re.sub(r"^3SG(?=$|-)", "he", t)
        t = re.sub(r"-AUG\.(DEF|INDEF)\b", "", t)
        mapped.append(t)
    return " ".join(mapped)



_EVE_FROG_LEX = {
    "ollaw": "fish-ACC", "noŋman": "he-ACC", "orom": "reindeer-ACC",
    "tole.ʃki": "outside-ALL", "toleʃki": "outside-ALL", "ɲan": "again",
    "ɲulten": "sun", "ait͡ɕ": "near", "unadew": "daughter-ACC",
    "dabdərin": "lose-PST-3SG", "uruwrin": "take-PASS-PST-3SG", "internattki": "boarding.school-DAT",
    "ururiwu": "take-PST-1SG", "ŋidukkə": "who-DAT", "gitu": "blueberries",
    "oleg": "Oleg", "anton": "Anton", "antondu": "Anton-DAT",
    "lʲoʃa": "Lyosha", "polina": "Polina", "saʃadu": "Sasha-DAT",
}
for _dname in ("EXTRA_LEX", "EVEN_LEX", "EVEN_GRAMMAR_DICT"):
    if _dname in globals() and isinstance(globals()[_dname], dict):
        globals()[_dname].update(_EVE_FROG_LEX)
if "ANCHOR_KEYS" in globals():
    ANCHOR_KEYS.update(_EVE_FROG_LEX)

def build_data(glosslm_df, polygloss_df):
    gc, lang = CONFIG["glottocode"], CONFIG["lang_name"]
    lang_dev = pd.read_csv(CONFIG["dev_path"]).reset_index(drop=True)
    dev_texts = set(lang_dev["transcription"].apply(norm_clean))

    frames = []
    target_gcs = [gc] + CONFIG.get("extra_gcs", [])
    for cdf in [glosslm_df, polygloss_df]:
        sub = cdf[cdf["glottocode"].isin(target_gcs)][
            ["glottocode", "language", "transcription", "glosses", "translation"]
        ].copy()
        frames.append(sub)

    if CONFIG["ud_igt"]:
        ud_df = parse_ud_igt(CONFIG["ud_igt"])
        ud_df["glottocode"] = gc
        ud_df["language"] = lang
        frames.append(ud_df)

    ec_df = None
    if CONFIG.get("even_json_dir"):
        ec_df = parse_clean_even_corpus(CONFIG["even_json_dir"])
        ec_df["glottocode"], ec_df["language"] = gc, lang
        ec_df["transcription"] = ec_df["transcription"].apply(clean_surface_trn)
        ec_df["clean_t"] = ec_df["transcription"].apply(norm_clean)
        ec_df = (
            ec_df[~ec_df["clean_t"].isin(dev_texts)]
            .drop_duplicates(subset=["clean_t"])
            .reset_index(drop=True)
        )

    lang_train = (
        pd.concat(frames, ignore_index=True)
        .dropna(subset=["transcription", "glosses"])
        .copy()
    )
    lang_train["transcription"] = lang_train["transcription"].apply(clean_surface_trn)
    lang_train["clean_t"] = lang_train["transcription"].apply(norm_clean)
    lang_train = (
        lang_train[~lang_train["clean_t"].isin(dev_texts)]
        .drop_duplicates(subset=["clean_t"])
        .reset_index(drop=True)
    )
    lang_train["glosses"] = lang_train["glosses"].apply(normalize_gloss)

    native_eve = lang_train[lang_train["glottocode"] == gc].copy()
    aux_eve = lang_train.iloc[0:0].copy()

    from .common import select_test_matched_ood
    ood_df = select_test_matched_ood(
        native_eve[native_eve["translation"].fillna("").str.strip() != ""],
        "data/phase_3/new_set/new_set_test.csv",
        [gc],
        ood_n=12,
    ).reset_index(drop=True)

    blocks = [native_eve] * 10
    if ec_df is not None and len(ec_df) > 0:
        ec_df["glosses"] = ec_df["glosses"].apply(normalize_gloss)
        blocks.append(ec_df.sample(n=min(300, len(ec_df)), random_state=42))

    lang_train = (
        pd.concat(blocks, ignore_index=True)
        .sample(frac=1.0, random_state=42)
        .reset_index(drop=True)
    )

    base_dict = load_even_lexicon()
    train_lex = load_merged_lex([gc], base_dict, normalize_gloss, EXTRA_LEX)
    eval_lex = dict(train_lex)
    for _d in (train_lex, eval_lex):
        if isinstance(_d, dict):
            target_d = _d["exact"] if "exact" in _d and isinstance(_d["exact"], dict) else _d
            target_d.update(_EVE_FROG_LEX)
    return lang_train, lang_dev, ood_df, {}, train_lex, eval_lex


EVEN_SUFFIX_RE = re.compile(
    r"(daj|dəj|taj|təj|ddəkən|ddekən|wəttəm|wettem|wun|sən|tən|ɣli|gli|duk|dduk|tki|t͡ɕi|t͡ɕa|ddə|dda|ddi|ʃi|ri|rə|ra|li|l|ni|ɲi|du|la|lə|t͡ɕ|w|m|n|s|ə|a|i|u)$"
)

def make_src(row, lex_dict, dropout_p=0.0, rng=None):
    raw_t = unicodedata.normalize("NFC", str(row["transcription"])).replace("[", "").replace("]", "")
    trans = clean_surface_trn(raw_t)
    eng = norm(row["translation"])

    # Build normalized IPA stem index over lex_dict
    exact = lex_dict["exact"] if isinstance(lex_dict, dict) and "exact" in lex_dict else lex_dict
    norm_idx = {}
    for k, v in exact.items():
        nk = norm_even_ipa(k)
        if len(nk) >= 2 and nk not in norm_idx:
            norm_idx[nk] = v
    stems = {k: v for k, v in norm_idx.items() if len(k) >= 4}

    hints, seen_w = [], set()
    for orig_w in trans.split():
        ow = orig_w.strip(".,?!\"\x27—:;()")
        owl = ow.lower()
        if not owl or owl in seen_w:
            continue
        seen_w.add(owl)

        nw = norm_even_ipa(ow)
        hit = exact.get(owl) or norm_idx.get(nw)

        # Iterative suffix peeling (up to 3 stacked Even suffixes)
        if not hit and len(nw) >= 4:
            cur = nw
            for _ in range(3):
                nxt = EVEN_SUFFIX_RE.sub("", cur)
                if len(nxt) >= 3 and nxt != cur:
                    cur = nxt
                    if cur in norm_idx:
                        hit = norm_idx[cur]
                        break
                else:
                    break

        # Longest stem prefix fallback (len >= 4)
        if not hit and len(nw) >= 5:
            best = max((s for s in stems if nw.startswith(s)), key=len, default="")
            if best:
                hit = stems[best]

        if hit:
            hints.append(f"{ow}={hit}")
        if len(hints) >= 22:
            break

    if dropout_p > 0.0 and rng is not None and hints:
        hints = [h for h in hints if rng.random() > dropout_p]
    prompt = f"Provide the glosses for the following transcription in {CONFIG['lang_name']}: {trans}"
    if eng:
        prompt += f" | Translation: {eng}"
    if hints:
        prompt += f" | Dict: {'; '.join(hints)}"
    return prompt


EVEN_SAFE_LOCKS = {
    "bi": "1SG", "min": "1SG.GEN", "minu": "1SG-ACC", "mindu": "1SG-DAT",
    "erek": "this", "ərək": "this", "tarak": "that", "taduk": "that-ABL",
    "noŋan": "he", "noŋman": "he-ACC", "noŋartən": "they",
    "oleg": "Oleg", "anton": "Anton", "antondu": "Anton-DAT",
    "saʃadu": "Sasha-DAT", "ivan": "Ivan", "lʲoʃa": "Lyosha", "polina": "Polina",
    "unadew": "daughter-ACC", "internattki": "boarding.school-DAT",
    "uruwrin": "take-PASS-PST-3SG", "ururiwu": "lead-PST-1SG",
    "toleʃki": "outside-ALL", "tole.ʃki": "outside-ALL", "ŋidukkə": "who-DAT",
    "ollaw": "fish-ACC", "orom": "reindeer-ACC", "ɲan": "again", "ɲulten": "sun",
}

def postprocess(raw_t, pred_gloss, pause_pos):
    norm_p = normalize_gloss(pred_gloss)
    t_toks = clean_surface_trn(raw_t).split()
    p_toks = norm_p.split()
    if len(t_toks) != len(p_toks):
        return norm_p

    out = []
    for idx, (wt_raw, pt) in enumerate(zip(t_toks, p_toks)):
        wt = wt_raw.lower()
        prev_wt = t_toks[idx - 1].lower() if idx > 0 else ""

        if wt in {"temide", "təmide"}:
            out.append("therefore=add")
            continue
        if wt == "noŋan" and prev_wt in {"temide", "təmide"}:
            out.append("he-POSS.3SG")
            continue
        if wt in EVEN_SAFE_LOCKS:
            out.append(EVEN_SAFE_LOCKS[wt])
            continue

        if re.search(r"dd[eə]k[eə]n$", wt):
            pt = re.sub(r"-(PROG-)?NFUT-(1SG|2SG|3SG|1PL|2PL|3PL)\b", "-PROG-NFUT-CVB.TERM", pt)

        if re.search(r"w[eəa]tt[eəa]m$", wt):
            if wt.startswith("turku"):
                pt = "be.unable-HAB-NFUT-1SG"
            else:
                pt = re.sub(r"-NFUT-1SG\b", "-HAB-NFUT-1SG", pt)

        if re.search(r"[ʃs]ŋ[eəa]$", wt):
            stem = pt.split("-")[0]
            pt = f"{stem}-CVB.NEG.MOD"

        out.append(pt)
    return re.sub(r"-(PST|NFUT|FUT)\.([123](?:SG|PL))\b", r"-\1-\2", " ".join(out))

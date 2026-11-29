"""Dataset-driven and robust disguise normalization for Sentinel AI.

Source: https://www.kaggle.com/datasets/gowrishankarp/chat-slang-abbreviations-acronyms

Handles:
1. Kaggle-driven internet slang abbreviations and acronyms.
2. English and Multilingual (Malay/Manglish) character elongation (fuckassss -> fuckass, babiiii -> babi).
3. Obfuscated / censored swear words (b*bi -> babi, f*ck -> fuck, s*al -> sial, m*mpus -> mampus).
4. Leetspeak substitutions inside tokens (b4bi -> babi, 4njing -> anjing, b0doh -> bodoh, b!tch -> bitch).
5. Compound swear word splitting for TF-IDF/embedding visibility (fuckass -> fuck ass, dumbfuck -> dumb fuck, cb -> cibai).

Public backward-compatible API: normalize_slang(text: str) -> str
"""
from __future__ import annotations

import csv
import json
import re
import unicodedata
from functools import lru_cache
from pathlib import Path
from typing import Any

DATASET_DIR = Path(__file__).resolve().parent / "data" / "slang"
DATASET_SOURCE = "https://www.kaggle.com/datasets/gowrishankarp/chat-slang-abbreviations-acronyms"
PROTECTED_PATTERN = re.compile(r"https?://[^\s]+|www\.[^\s]+|[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}|@[A-Za-z0-9_]+", re.I)
ZERO_WIDTH = re.compile(r"[\u200b\u200c\u200d\u2060\ufeff]")
MASK_PATTERN = re.compile(r"(?<=[a-zA-Z0-9])[*!._\-]+(?=[a-zA-Z0-9])")

# Censored profanities where asterisks or symbols replace vowels
CENSORED_SWEARS = {
    'b*bi': 'babi',
    'b*doh': 'bodoh',
    'm*mpus': 'mampus',
    'p*ndek': 'pundek',
    'p*ntek': 'pantek',
    'l*hanat': 'lahanat',
    'c*bai': 'cibai',
    's*al': 'sial',
    'f*ck': 'fuck',
    'f**k': 'fuck',
    'f*cking': 'fucking',
    'sh*t': 'shit',
    's**t': 'shit',
    'b*tch': 'bitch',
    'c*nt': 'cunt',
    'd*ck': 'dick',
    'p*ssy': 'pussy',
    'a**hole': 'asshole',
    'bullsh*t': 'bullshit',
}

# Compound swear words and shortforms that require token segmentation
COMPOUND_SWEARS = {
    'fuckass': 'fuck ass',
    'bitchass': 'bitch ass',
    'dumbass': 'dumb ass',
    'fatass': 'fat ass',
    'smartass': 'smart ass',
    'jackass': 'jack ass',
    'hardass': 'hard ass',
    'lazyass': 'lazy ass',
    'brokeass': 'broke ass',
    'punkass': 'punk ass',
    'uglyass': 'ugly ass',
    'crazyass': 'crazy ass',
    'stupidass': 'stupid ass',
    'asshat': 'ass hat',
    'assclown': 'ass clown',
    'asswipe': 'ass wipe',
    'assface': 'ass face',
    'asshead': 'ass head',
    'dumbfuck': 'dumb fuck',
    'fuckhead': 'fuck head',
    'fuckface': 'fuck face',
    'fucktard': 'fuck retard',
    'fuckboy': 'fuck boy',
    'fuckboi': 'fuck boy',
    'dickhead': 'dick head',
    'dipshit': 'dip shit',
    'shithead': 'shit head',
    'shitbag': 'shit bag',
    'shitface': 'shit face',
    'horseshit': 'horse shit',
    'douchebag': 'douche bag',
    'scumbag': 'scum bag',
    'motherfucker': 'mother fucker',
    'motherfucking': 'mother fucking',
    # Multilingual / Manglish shortforms
    'cb': 'cibai',
    'bodo': 'bodoh',
    'bdo': 'bodoh',
    'mkh': 'mak kau hijau',
    'plhotak': 'kepala otak',
}

# Double letter exceptions in English (words that naturally have double letters)
KNOWN_DOUBLES = {
    'ass', 'hell', 'kill', 'noob', 'cool', 'good', 'too', 'see', 'free',
    'beer', 'bitchass', 'dumbass', 'fatass', 'fuckass', 'jackass', 'smartass',
    'grass', 'pass', 'class', 'mass', 'less', 'mess', 'miss', 'kiss', 'piss',
    'boss', 'loss', 'full', 'bull', 'call', 'fall', 'wall', 'all', 'will',
    'tell', 'well', 'feed', 'need', 'seed', 'weed', 'deep', 'keep', 'sleep',
    'book', 'look', 'took', 'foot', 'root', 'boot', 'fool', 'pool', 'tool',
}

# Single-letter endings in Malay/Manglish that should never keep double consonants
SINGLE_LETTER_SUFFIXES = {'sial', 'babi', 'bodoh', 'anjing', 'pantek', 'pundek', 'cibai', 'mampus', 'lahanat'}

# High-impact toxicity abbreviations missing or ambiguous in generic dictionaries
CORE_SLANG = {
    'u': 'you',
    'ya': 'you',
    'yall': 'you all',
    'fr': 'for real',
    'frfr': 'for real for real',
    'af': 'as fuck',
    'tf': 'the fuck',
    'wttf': 'what the fuck',
    'fml': 'fuck my life',
    'kys': 'kill yourself',
    'killyourself': 'kill yourself',
    'kms': 'kill myself',
    'stfu': 'shut the fuck up',
    'gtfo': 'get the fuck out',
    'gfy': 'go fuck yourself',
    'nb': 'noob',
    'n00b': 'noob',
    'fck': 'fuck',
    # Cross-lingual and Bahasa Rojak toxicity alignment (Malay, Manglish, Hokkien/Cantonese loans)
    'babi': 'babi pig bastard',
    'sial': 'sial damn bastard',
    'bodoh': 'bodoh stupid idiot',
    'bodo': 'bodoh stupid idiot',
    'bdo': 'bodoh stupid idiot',
    'anjing': 'anjing dog bastard',
    'pantek': 'pantek cunt bitch',
    'pundek': 'pundek bastard asshole',
    'punde': 'pundek bastard asshole',
    'cibai': 'cibai babi cunt bitch',
    'cb': 'cibai babi cunt bitch',
    'sohai': 'sohai foolish idiot bastard',
    'lanjiao': 'lanjiao butoh dick bastard',
    'lancau': 'lanjiao butoh dick bastard',
    'lj': 'lanjiao butoh dick bastard',
    'pukimak': 'pukimak cunt bitch motherfucker',
    'pkimak': 'pukimak cunt bitch motherfucker',
    'puki': 'puki cunt bitch',
    'gampang': 'gampang bastard',
    'celaka': 'celaka damn bastard',
    'cilaka': 'celaka damn bastard',
    'butoh': 'butoh dick bastard',
    'buto': 'butoh dick bastard',
    'palat': 'palat scum bastard',
    'lahanat': 'lahanat damn bastard',
    'bangsat': 'bangsat bastard',
    'mampus': 'mampus drop dead',
    # Bahasa Rojak pronouns and chat particles
    'kau': 'you',
    'ko': 'you',
    'lu': 'you',
    'aq': 'aku',
    'korg': 'korang',
    'dorg': 'dia orang',
    'org': 'orang',
    'xde': 'tak ada',
    'xda': 'tak ada',
    'xleh': 'tak boleh',
    'xnak': 'tak nak',
    'sbb': 'sebab',
    'dgn': 'dengan',
    'mcm': 'macam',
    'skrg': 'sekarang',
}


def _valid_pair(abbrev: Any, expansion: Any) -> tuple[str, str] | None:
    if not isinstance(abbrev, str) or not isinstance(expansion, str):
        return None
    short = " ".join(abbrev.strip().split()).lower()
    full = " ".join(expansion.strip().split())
    if (not short or not full or len(short) > 50 or len(full) > 250
            or short == full.lower() or not re.search(r"[a-z0-9]", short)
            or "\n" in short or "\n" in full):
        return None
    return short, full


def _pairs_from_json(data: Any) -> list[tuple[str, str]]:
    if isinstance(data, dict):
        if "root" in data and isinstance(data["root"], (dict, list)):
            return _pairs_from_json(data["root"])
        if "data" in data and isinstance(data["data"], (dict, list)):
            return _pairs_from_json(data["data"])
        result = []
        for key, value in data.items():
            if isinstance(value, str):
                pair = _valid_pair(key, value)
                if pair:
                    result.append(pair)
            elif isinstance(value, dict):
                meaning = next((value[k] for k in ("meaning", "full_form", "expansion", "full", "original") if isinstance(value.get(k), str)), None)
                pair = _valid_pair(key, meaning)
                if pair:
                    result.append(pair)
        return result
    if isinstance(data, list):
        result = []
        for row in data:
            if not isinstance(row, dict):
                continue
            lowered = {str(k).strip().lower(): v for k, v in row.items()}
            a = next((lowered[k] for k in ("slang", "abbreviation", "acronym", "short_form", "shortform", "short", "term") if k in lowered), None)
            b = next((lowered[k] for k in ("meaning", "full_form", "expansion", "original", "full", "definition") if k in lowered), None)
            pair = _valid_pair(a, b)
            if pair:
                result.append(pair)
        return result
    return []


def _pairs_from_csv(path: Path) -> list[tuple[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            return []
        result = []
        for row in reader:
            lowered = {str(k).strip().lower(): v for k, v in row.items() if k is not None}
            a = next((lowered[k] for k in ("slang", "abbreviation", "acronym", "short_form", "shortform", "short", "term") if k in lowered), None)
            b = next((lowered[k] for k in ("meaning", "full_form", "expansion", "original", "full", "definition") if k in lowered), None)
            pair = _valid_pair(a, b)
            if pair:
                result.append(pair)
        return result


# Terms that should not be expanded because they clash with common Malay/Manglish words
EXCLUDED_TERMS = {'nak', 'ni'}


@lru_cache(maxsize=1)
def load_slang_mapping() -> dict[str, str]:
    """Load abbreviation mappings from Kaggle dataset files and merge core toxicity terms."""
    files = sorted(DATASET_DIR.glob("*.json")) + sorted(DATASET_DIR.glob("*.csv"))
    mapping: dict[str, str] = {}
    if files:
        for path in files:
            try:
                if path.suffix.lower() == ".json":
                    with path.open("r", encoding="utf-8-sig") as f:
                        pairs = _pairs_from_json(json.load(f))
                else:
                    pairs = _pairs_from_csv(path)
            except (OSError, UnicodeError, json.JSONDecodeError, csv.Error):
                continue
            for short, full in pairs:
                if short.lower() not in EXCLUDED_TERMS:
                    mapping.setdefault(short, full)

    # Core abbreviations take precedence for reliable detection
    for k, v in CORE_SLANG.items():
        mapping[k] = v

    # Remove any conflicting terms
    for term in EXCLUDED_TERMS:
        mapping.pop(term, None)

    return mapping


@lru_cache(maxsize=1)
def _substitution_pattern() -> re.Pattern[str]:
    terms = sorted(load_slang_mapping(), key=lambda x: (-len(x), x))
    escaped = "|".join(re.escape(t).replace(r"\ ", r"\s+") for t in terms)
    return re.compile(r"(?<!\w)(?:" + escaped + r")(?!\w)", re.I)


def _reduce_elongation(token: str) -> str:
    """Reduce runs of 3+ repeated characters while preserving valid English double letters."""
    def _repl(match):
        char = match.group(1)
        c2 = char * 2
        c1 = char
        full_c2 = re.sub(re.escape(match.group(0)), c2, token.lower())
        full_c1 = re.sub(re.escape(match.group(0)), c1, token.lower())
        if full_c1 in SINGLE_LETTER_SUFFIXES or any(full_c1.endswith(s) for s in SINGLE_LETTER_SUFFIXES):
            return c1
        if any(full_c2.endswith(d) or full_c2 == d for d in KNOWN_DOUBLES):
            return c2
        return c1

    return re.sub(r'([a-zA-Z])\1{2,}', _repl, token)


def normalize_slang(text: str) -> str:
    """Robustly normalize text: Unicode, censored swears, leetspeak, elongation, compounds, and slang."""
    if not isinstance(text, str):
        return text
    if not text.strip():
        return text

    # Protect URLs, emails, mentions from alteration
    protected = list(PROTECTED_PATTERN.finditer(text))
    spans = [(m.start(), m.end()) for m in protected]

    # 1. Unicode & zero-width normalization
    raw = unicodedata.normalize('NFKC', str(text))
    raw = ZERO_WIDTH.sub('', raw)

    # 2. Censored profanities restoration (e.g., b*bi -> babi, f*ck -> fuck, s*al -> sial)
    for censored, expanded in CENSORED_SWEARS.items():
        pattern = re.escape(censored).replace(r'\*', r'[*#@]')
        raw = re.sub(r'(?i)\b' + pattern + r'\b', expanded, raw)

    # 3. Leet substitutions inside words (e.g. b4bi -> babi, 4njing -> anjing, b0doh -> bodoh)
    raw = re.sub(r'@(?=[a-zA-Z])|(?<=[a-zA-Z])@', 'a', raw)
    raw = re.sub(r'4(?=[a-zA-Z])|(?<=[a-zA-Z])4', 'a', raw)
    raw = raw.replace('$$', 'ss').replace('$s', 'ss').replace('s$', 'ss')
    raw = re.sub(r'\$(?=[a-zA-Z])|(?<=[a-zA-Z])\$', 's', raw)
    raw = re.sub(r'(?<=[a-zA-Z])[!1](?=[a-zA-Z])', 'i', raw)
    raw = re.sub(r'(?<=[a-zA-Z])00(?=[a-zA-Z])', 'oo', raw)
    raw = re.sub(r'(?<=[a-zA-Z])0(?=[a-zA-Z])', 'o', raw)

    # 4. Delimiter masking between letters/digits e.g. f.u.c.k, b.a.b.i
    raw = MASK_PATTERN.sub('', raw)

    # 5. Token-level elongation & compound swear splitting
    words = raw.split()
    processed_words = []
    for word in words:
        m_pref = re.match(r'^\W+', word)
        m_suff = re.search(r'\W+$', word)
        prefix = m_pref.group(0) if m_pref else ''
        suffix = m_suff.group(0) if m_suff else ''
        core = word[len(prefix):len(word) - len(suffix)] if suffix else word[len(prefix):]

        if core:
            core = _reduce_elongation(core)
            lower_core = core.lower()
            if lower_core in COMPOUND_SWEARS:
                core = COMPOUND_SWEARS[lower_core]

        processed_words.append(prefix + core + suffix)

    reconstructed = ' '.join(processed_words)

    # 6. Slang dictionary substitution
    mapping = load_slang_mapping()
    pattern = _substitution_pattern()

    def replace(match: re.Match[str]) -> str:
        a, b = match.span()
        if any(a < end and b > start for start, end in spans):
            return match.group(0)
        key = " ".join(match.group(0).lower().split())
        return mapping.get(key, match.group(0))

    return pattern.sub(replace, reconstructed)


def get_slang_stats() -> dict[str, Any]:
    """Useful for displaying dataset provenance/coverage in the Streamlit UI."""
    mapping = load_slang_mapping()
    return {
        "entries": len(mapping),
        "source": DATASET_SOURCE,
        "files": [p.name for p in sorted(DATASET_DIR.glob("*.json")) + sorted(DATASET_DIR.glob("*.csv"))],
        "compounds_supported": len(COMPOUND_SWEARS),
        "censored_rules": len(CENSORED_SWEARS),
    }


if __name__ == "__main__":
    print("Dataset stats:", get_slang_stats())
    for sample in (
        "fuckassss u definitely noob fr",
        "b*bi sial lah kau",
        "babiiii sialllll betul kau ni",
        "b4bi kau",
        "b0doh siaaal",
        "pergi m*mpus lah",
        "4njing betul perangai kau",
        "p*ndek betol kau ni",
        "f*ck you dumbfuck",
        "wei cb stfu lah",
    ):
        print(f"{sample:32s} => {normalize_slang(sample)}")

"""Sinhala text normalisation for fair ASR scoring.

Sinhala script has invisible joiners (ZWJ U+200D, ZWNJ U+200C) that change how
conjuncts render (e.g. yansaya, rakaransaya) but are often typed
inconsistently. Two transcripts that look identical can differ only in these.
For scoring we therefore normalise:
  - Unicode NFC
  - drop ZWJ / ZWNJ / ZWSP / BOM (configurable)
  - drop punctuation, lowercase any Latin letters, collapse whitespace
"""
from __future__ import annotations

import re
import unicodedata

INVISIBLES = "​‌‍﻿"
SINHALA_RANGE = (0x0D80, 0x0DFF)
# ZWNJ/ZWJ are kept out of the punctuation class so drop_joiners=False really keeps them
_PUNCT = re.compile(r"[^\w\s඀-෿‌‍]", re.UNICODE)
_WS = re.compile(r"\s+")


def normalize(text: str, drop_joiners: bool = True) -> str:
    t = unicodedata.normalize("NFC", text or "")
    if drop_joiners:
        t = t.translate({ord(c): None for c in INVISIBLES})
    t = _PUNCT.sub(" ", t)
    t = t.replace("_", " ").lower()
    return _WS.sub(" ", t).strip()


def sinhala_ratio(text: str) -> float:
    """Share of letters that are Sinhala script (detects wrong-language output)."""
    letters = [c for c in text if c.isalpha() or 0x0D80 <= ord(c) <= 0x0DFF]
    if not letters:
        return 0.0
    lo, hi = SINHALA_RANGE
    return sum(lo <= ord(c) <= hi for c in letters) / len(letters)

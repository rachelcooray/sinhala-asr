"""WER / CER and character-level error analysis (no external deps).

CER matters more than WER for Sinhala: words are long and agglutinative, so
one wrong vowel sign makes the whole word wrong under WER.
"""
from __future__ import annotations

from collections import Counter

from .text import normalize


def _align(ref: list, hyp: list):
    """Levenshtein alignment. Returns (distance, ops) with ops in
    ('ok'|'sub'|'del'|'ins', ref_item, hyp_item)."""
    n, m = len(ref), len(hyp)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        ri = ref[i - 1]
        row, prev = d[i], d[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ri == hyp[j - 1] else 1
            row[j] = min(prev[j] + 1, row[j - 1] + 1, prev[j - 1] + cost)
    ops, i, j = [], n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i][j] == d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            ops.append(("ok" if ref[i - 1] == hyp[j - 1] else "sub", ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and d[i][j] == d[i - 1][j] + 1:
            ops.append(("del", ref[i - 1], None))
            i -= 1
        else:
            ops.append(("ins", None, hyp[j - 1]))
            j -= 1
    return d[n][m], ops[::-1]


def edit_distance(ref: list, hyp: list) -> int:
    return _align(ref, hyp)[0]


def corpus_scores(refs: list[str], hyps: list[str], norm: bool = True,
                  drop_joiners: bool = True) -> dict:
    """Corpus-level WER and CER (total edits / total reference units)."""
    we = wn = ce = cn = 0
    for r, h in zip(refs, hyps):
        if norm:
            r, h = normalize(r, drop_joiners), normalize(h, drop_joiners)
        rw, hw = r.split(), h.split()
        we += edit_distance(rw, hw)
        wn += len(rw)
        rc, hc = list(r.replace(" ", "")), list(h.replace(" ", ""))
        ce += edit_distance(rc, hc)
        cn += len(rc)
    return {"wer": we / max(wn, 1), "cer": ce / max(cn, 1),
            "n_utts": len(refs), "ref_words": wn, "ref_chars": cn}


def utterance_scores(ref: str, hyp: str) -> dict:
    r, h = normalize(ref), normalize(hyp)
    rw, rc = r.split(), list(r.replace(" ", ""))
    return {"wer": edit_distance(rw, h.split()) / max(len(rw), 1),
            "cer": edit_distance(rc, list(h.replace(" ", ""))) / max(len(rc), 1)}


def char_confusions(refs: list[str], hyps: list[str], top: int = 20) -> list[tuple]:
    """Most frequent character errors across the corpus.

    Returns [(op, ref_char, hyp_char, count)], e.g. ('sub', 'ණ', 'න', 41):
    the model writes dental na where the reference has retroflex na.
    """
    c = Counter()
    for r, h in zip(refs, hyps):
        r, h = normalize(r).replace(" ", ""), normalize(h).replace(" ", "")
        _, ops = _align(list(r), list(h))
        for op, a, b in ops:
            if op != "ok":
                c[(op, a, b)] += 1
    return [(op, a, b, n) for (op, a, b), n in c.most_common(top)]

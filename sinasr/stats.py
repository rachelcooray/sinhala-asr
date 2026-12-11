"""Statistics for the ASR report.

- speaker_bootstrap_ci: 95% CI for corpus CER/WER, resampling speakers
  (clips from one speaker are not independent).
- paired_test: Wilcoxon signed-rank on per-clip CER for two models on the
  same clips, plus relative reduction with a speaker-bootstrap CI.
"""
from __future__ import annotations

import random

import pandas as pd

from .metrics import edit_distance
from .text import normalize


def _clip_counts(df: pd.DataFrame) -> pd.DataFrame:
    """Per clip: character / word edits and reference lengths."""
    rows = []
    for r, h in zip(df["ref"].fillna(""), df["hyp"].fillna("")):
        r, h = normalize(r), normalize(h)
        rc, hc = r.replace(" ", ""), h.replace(" ", "")
        rows.append({"c_err": edit_distance(list(rc), list(hc)), "c_n": len(rc),
                     "w_err": edit_distance(r.split(), h.split()), "w_n": len(r.split())})
    return pd.concat([df.reset_index(drop=True), pd.DataFrame(rows)], axis=1)


def speaker_bootstrap_ci(pred: pd.DataFrame, iters: int = 1000, seed: int = 0) -> dict:
    d = _clip_counts(pred)
    by = d.groupby("speaker")[["c_err", "c_n", "w_err", "w_n"]].sum()
    spk = list(by.index)
    rng = random.Random(seed)
    cers, wers = [], []
    for _ in range(iters):
        s = by.loc[[rng.choice(spk) for _ in spk]].sum()
        cers.append(s.c_err / max(s.c_n, 1))
        wers.append(s.w_err / max(s.w_n, 1))
    cers.sort(); wers.sort()
    lo, hi = int(0.025 * iters), int(0.975 * iters) - 1
    tot = by.sum()
    return {"cer": tot.c_err / tot.c_n, "cer_lo": cers[lo], "cer_hi": cers[hi],
            "wer": tot.w_err / tot.w_n, "wer_lo": wers[lo], "wer_hi": wers[hi],
            "n_speakers": len(spk)}


def paired_test(before: pd.DataFrame, after: pd.DataFrame, iters: int = 1000, seed: int = 0) -> dict:
    from scipy.stats import wilcoxon

    a = _clip_counts(before).set_index("file_id")
    b = _clip_counts(after).set_index("file_id")
    ids = a.index.intersection(b.index)
    a, b = a.loc[ids], b.loc[ids]
    ca = a.c_err / a.c_n.clip(lower=1)
    cb = b.c_err / b.c_n.clip(lower=1)
    diff = ca - cb
    p = wilcoxon(ca, cb).pvalue if (diff != 0).any() else 1.0
    spk = sorted(set(a.speaker))
    sa = a.groupby("speaker")[["c_err", "c_n"]].sum()
    sb = b.groupby("speaker")[["c_err", "c_n"]].sum()
    rng = random.Random(seed)
    rel = []
    for _ in range(iters):
        pick = [rng.choice(spk) for _ in spk]
        A, B = sa.loc[pick].sum(), sb.loc[pick].sum()
        cer_a, cer_b = A.c_err / A.c_n, B.c_err / B.c_n
        rel.append((cer_a - cer_b) / cer_a if cer_a else 0.0)
    rel.sort()
    cer_a = sa.c_err.sum() / sa.c_n.sum()
    cer_b = sb.c_err.sum() / sb.c_n.sum()
    return {"n_clips": len(ids), "cer_before": cer_a, "cer_after": cer_b,
            "relative_reduction": (cer_a - cer_b) / cer_a if cer_a else 0.0,
            "rel_lo": rel[int(0.025 * iters)], "rel_hi": rel[int(0.975 * iters) - 1],
            "wilcoxon_p": float(p)}

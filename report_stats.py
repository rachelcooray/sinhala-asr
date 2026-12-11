"""Statistics for the report, from the pred_*.csv files eval_asr.py wrote.

  python report_stats.py --results asr_results
  python report_stats.py --results asr_results \
      --compare openai/whisper-small:/content/whisper-small-si \
      --compare openai/whisper-small:facebook/mms-1b-all

Writes asr_results/stats_ci.csv and asr_results/stats_paired.csv.
"""
import argparse
import glob
from pathlib import Path

import pandas as pd

from sinasr.stats import paired_test, speaker_bootstrap_ci


def _file(results: Path, model: str) -> Path:
    return results / f"pred_{model.replace('/', '__').strip('.')}.csv"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="asr_results")
    ap.add_argument("--compare", action="append", default=[],
                    help="BEFORE:AFTER model names, as passed to eval_asr.py")
    a = ap.parse_args()
    res = Path(a.results)

    rows = []
    for f in sorted(glob.glob(str(res / "pred_*.csv"))):
        rows.append({"model": Path(f).stem[5:].replace("__", "/"),
                     **speaker_bootstrap_ci(pd.read_csv(f))})
    ci = pd.DataFrame(rows).sort_values("cer")
    ci.to_csv(res / "stats_ci.csv", index=False)
    print(ci.round(4).to_string(index=False))

    pairs = []
    for spec in a.compare:
        before, after = spec.split(":", 1)
        r = paired_test(pd.read_csv(_file(res, before)), pd.read_csv(_file(res, after)))
        pairs.append({"before": before, "after": after, **r})
    if pairs:
        pt = pd.DataFrame(pairs)
        if len(pt) > 1:
            m = len(pt)
            order = pt.wilcoxon_p.sort_values().index
            running = 0.0
            for rank, i in enumerate(order):
                running = max(running, (m - rank) * pt.loc[i, "wilcoxon_p"])
                pt.loc[i, "p_holm"] = min(1.0, running)
        pt.to_csv(res / "stats_paired.csv", index=False)
        print(pt.round(4).to_string(index=False))


if __name__ == "__main__":
    main()

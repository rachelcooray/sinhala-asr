"""Zero-shot (or fine-tuned) evaluation on a speaker-disjoint OpenSLR 52 test set.

  python eval_asr.py --data /content/slr52 --models openai/whisper-small facebook/mms-1b-all
  python eval_asr.py --data /content/slr52 --models ./whisper-small-si   # your fine-tune

Writes, per model: predictions CSV, and a leaderboard + top character confusions.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from sinasr.data import attach_audio, index_audio, read_tsv, speaker_split
from sinasr.metrics import char_confusions, corpus_scores, utterance_scores
from sinasr.text import sinhala_ratio


def build_split(data_dir: str, **kw):
    utts = read_tsv(Path(data_dir) / "utt_spk_text.tsv")
    utts = attach_audio(utts, index_audio(data_dir))
    if not utts:
        raise SystemExit(f"No audio found under {data_dir}. Did you unzip a shard?")
    return speaker_split(utts, **kw)


def score(model_name: str, refs: list[str], hyps: list[str], ids: list[str], out: Path,
          speakers: list[str] | None = None) -> dict:
    s = corpus_scores(refs, hyps)
    s["cer_keep_joiners"] = corpus_scores(refs, hyps, drop_joiners=False)["cer"]
    s["sinhala_script_share"] = sum(sinhala_ratio(h) for h in hyps) / max(len(hyps), 1)
    s["model"] = model_name
    speakers = speakers or [""] * len(ids)
    rows = [{"file_id": i, "speaker": sp, "ref": r, "hyp": h, **utterance_scores(r, h)}
            for i, sp, r, h in zip(ids, speakers, refs, hyps)]
    safe = model_name.replace("/", "__").strip(".")
    pd.DataFrame(rows).to_csv(out / f"pred_{safe}.csv", index=False)
    conf = char_confusions(refs, hyps, top=25)
    pd.DataFrame(conf, columns=["op", "ref_char", "hyp_char", "count"]).to_csv(
        out / f"confusions_{safe}.csv", index=False)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder with utt_spk_text.tsv and unzipped shard(s)")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--max-test", type=int, default=500)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--out", default="asr_results")
    args = ap.parse_args()

    from sinasr.models import Transcriber

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    test = build_split(args.data, max_test=args.max_test)["test"]
    print(f"test utterances: {len(test)} from {len({u.speaker for u in test})} speakers")
    (out / "test_ids.json").write_text(json.dumps([u.file_id for u in test]))

    board = []
    lb_path = out / "leaderboard.csv"
    for mid in args.models:
        tr = Transcriber(mid, batch_size=args.batch_size)
        hyps = tr.transcribe([u.path for u in test])
        s = score(mid, [u.text for u in test], hyps, [u.file_id for u in test], out,
                  [u.speaker for u in test])
        print(f"{mid:45s} WER {s['wer']:.3f}  CER {s['cer']:.3f}  "
              f"Sinhala-script {s['sinhala_script_share']:.2f}")
        board.append(s)
        old = pd.read_csv(lb_path) if lb_path.exists() else pd.DataFrame()
        if len(old):
            old = old[old.model != mid]
        pd.concat([old, pd.DataFrame([s])]).to_csv(lb_path, index=False)
        del tr
        try:
            import torch; torch.cuda.empty_cache()
        except Exception:
            pass
    print(pd.read_csv(lb_path).sort_values("cer").to_string(index=False))


if __name__ == "__main__":
    main()

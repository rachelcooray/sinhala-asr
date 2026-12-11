import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sinasr.data import attach_audio, index_audio, read_tsv, speaker_split
from sinasr.metrics import char_confusions, corpus_scores, edit_distance, utterance_scores
from sinasr.text import normalize, sinhala_ratio


def test_normalize_joiners_and_punct():
    with_zwj = "ශ්‍රී ලංකාව!"
    assert normalize(with_zwj) == "ශ්රී ලංකාව"
    assert normalize("  ආයුබෝවන් ,  ලෝකය. ") == "ආයුබෝවන් ලෝකය"
    assert normalize("Hello WORLD") == "hello world"
    # vowel signs and virama are kept (they are letters, not punctuation)
    assert "ි" in normalize("කි")
    assert "්" in normalize("ක්")


def test_edit_distance_and_scores():
    assert edit_distance(list("kitten"), list("sitting")) == 3
    s = corpus_scores(["මම ගෙදර යනවා"], ["මම ගෙදර යනව"])
    assert abs(s["wer"] - 1 / 3) < 1e-9
    assert 0 < s["cer"] < 0.2
    assert utterance_scores("අ ආ", "අ ආ") == {"wer": 0.0, "cer": 0.0}
    assert corpus_scores(["අ"], [""])["cer"] == 1.0


def test_confusions():
    conf = char_confusions(["කණ", "මණ"], ["කන", "මන"])
    assert conf[0] == ("sub", "ණ", "න", 2)


def test_sinhala_ratio():
    assert sinhala_ratio("ආයුබෝවන්") == 1.0
    assert sinhala_ratio("hello") == 0.0


def test_tsv_audio_and_speaker_split(tmp_path):
    lines, n = [], 400
    for i in range(n):
        fid = f"{i:08x}"
        lines.append(f"{fid}\tspk{i % 40}\tවාක්‍යය {i}")
        sub = tmp_path / "asr_sinhala" / "data" / fid[:2]
        sub.mkdir(parents=True, exist_ok=True)
        if i % 2 == 0:  # only half the audio "downloaded"
            (sub / f"{fid}.flac").write_bytes(b"")
    (tmp_path / "utt_spk_text.tsv").write_text("\n".join(lines), encoding="utf-8")

    utts = attach_audio(read_tsv(tmp_path / "utt_spk_text.tsv"), index_audio(tmp_path))
    assert len(utts) == n // 2
    sp = speaker_split(utts, test_frac=0.2, dev_frac=0.1, max_test=None, max_dev=None, clean_test=False)
    spk = {k: {u.speaker for u in v} for k, v in sp.items()}
    assert not (spk["train"] & spk["test"]) and not (spk["train"] & spk["dev"])
    assert sum(len(v) for v in sp.values()) == n // 2
    assert sp == speaker_split(utts, test_frac=0.2, dev_frac=0.1, max_test=None, max_dev=None, clean_test=False)


def test_stats(tmp_path):
    import random
    import pandas as pd
    import eval_asr
    from sinasr.stats import paired_test, speaker_bootstrap_ci
    rng = random.Random(0)
    refs = ["මම ගෙදර යනවා" + " අද" * (i % 3) for i in range(60)]
    spk = [f"s{i % 12}" for i in range(60)]
    ids = [f"{i:08x}" for i in range(60)]
    bad = [r.replace("ය", "ද") if rng.random() < 0.8 else r for r in refs]
    good = [r.replace("ය", "ද") if rng.random() < 0.2 else r for r in refs]
    eval_asr.score("before", refs, bad, ids, tmp_path, spk)
    eval_asr.score("after", refs, good, ids, tmp_path, spk)
    b = pd.read_csv(tmp_path / "pred_before.csv")
    a = pd.read_csv(tmp_path / "pred_after.csv")
    ci = speaker_bootstrap_ci(b, iters=200)
    assert ci["cer_lo"] <= ci["cer"] <= ci["cer_hi"] and ci["n_speakers"] == 12
    r = paired_test(b, a, iters=200)
    assert r["cer_after"] < r["cer_before"] and r["wilcoxon_p"] < 0.01
    assert r["rel_lo"] <= r["relative_reduction"] <= r["rel_hi"]


def test_clean_for_test_and_joiners():
    from sinasr.data import is_clean_for_test
    assert is_clean_for_test("මම ගෙදර යනවා")
    assert not is_clean_for_test("hello how are you")
    assert not is_clean_for_test("බස් අංක 138")
    a = corpus_scores(["ශ්\u200dරී"], ["ශ්රී"])["cer"]
    b = corpus_scores(["ශ්\u200dරී"], ["ශ්රී"], drop_joiners=False)["cer"]
    assert a == 0.0 and b > 0

"""OpenSLR 52: Large Sinhala ASR training data set (Google, CC BY-SA 4.0).

~185k crowd-sourced read utterances, split into 16 zip shards
(asr_sinhala_0.zip ... asr_sinhala_f.zip, ~0.9 GB each) plus
utt_spk_text.tsv (file_id <TAB> speaker_id <TAB> transcript).

A single shard holds roughly 1/16 of the data (~11k utterances), which is
plenty for a weekend fine-tune on Colab. We split **by speaker** so no voice
appears in both train and test; otherwise scores are inflated.
"""
from __future__ import annotations

import csv
import hashlib
import os
import re
from dataclasses import dataclass
from pathlib import Path

BASE = "https://www.openslr.org/resources/52"


@dataclass
class Utt:
    file_id: str
    speaker: str
    text: str
    path: str | None = None


def read_tsv(path: str | Path) -> list[Utt]:
    out = []
    with open(path, encoding="utf-8") as f:
        for row in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            if len(row) >= 3 and row[0].strip():
                out.append(Utt(row[0].strip(), row[1].strip(), row[2].strip()))
    return out


def index_audio(root: str | Path, exts=(".flac", ".wav")) -> dict[str, str]:
    """Map file_id -> audio path for every audio file under root."""
    idx = {}
    for dirpath, _, files in os.walk(root):
        for fn in files:
            stem, ext = os.path.splitext(fn)
            if ext.lower() in exts:
                idx[stem] = os.path.join(dirpath, fn)
    return idx


def attach_audio(utts: list[Utt], audio_index: dict[str, str]) -> list[Utt]:
    """Keep only utterances whose audio we actually downloaded."""
    out = []
    for u in utts:
        p = audio_index.get(u.file_id)
        if p:
            out.append(Utt(u.file_id, u.speaker, u.text, p))
    return out


def _bucket(speaker: str) -> float:
    h = hashlib.sha1(speaker.encode()).hexdigest()
    return int(h[:8], 16) / 0xFFFFFFFF


_DIGIT = re.compile(r"[0-9\u0DE6-\u0DEF]")


def is_clean_for_test(text: str, min_sinhala: float = 0.5) -> bool:
    """Exclude clips whose correct transcript is ambiguous (Warusawithana et al., 2022):
    mostly Latin-script (English) utterances, and any clip containing numerals."""
    from .text import sinhala_ratio
    return sinhala_ratio(text) >= min_sinhala and not _DIGIT.search(text)


def speaker_split(utts: list[Utt], test_frac: float = 0.1, dev_frac: float = 0.05,
                  max_test: int | None = 500, max_dev: int | None = 300,
                  max_train: int | None = None, clean_test: bool = True) -> dict[str, list[Utt]]:
    """Deterministic speaker-disjoint split (same result on every machine)."""
    split = {"train": [], "dev": [], "test": []}
    for u in utts:
        b = _bucket(u.speaker)
        key = "test" if b < test_frac else "dev" if b < test_frac + dev_frac else "train"
        split[key].append(u)
    if clean_test:
        split["test"] = [u for u in split["test"] if is_clean_for_test(u.text)]
        split["dev"] = [u for u in split["dev"] if is_clean_for_test(u.text)]
    for key, cap in (("test", max_test), ("dev", max_dev), ("train", max_train)):
        split[key].sort(key=lambda u: hashlib.sha1(u.file_id.encode()).hexdigest())
        if cap:
            split[key] = split[key][:cap]
    return split


def download_commands(shards: str = "0") -> list[str]:
    """Shell commands to fetch the transcript file and the chosen shards."""
    cmds = [f"wget -nc -q {BASE}/utt_spk_text.tsv"]
    for s in shards:
        cmds.append(f"wget -nc -q {BASE}/asr_sinhala_{s}.zip && unzip -nq asr_sinhala_{s}.zip")
    return cmds

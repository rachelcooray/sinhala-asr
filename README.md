# I Taught a Speech Model Sinhala in a Weekend

A reproducible Sinhala speech recognition benchmark and fine-tune on free Colab.

## What it does
1. **Data:** [OpenSLR 52](https://www.openslr.org/52/), Google's crowd-sourced
   Sinhala read speech (~185k utterances in 16 zip shards of ~0.9 GB,
   CC BY-SA 4.0). One shard (~11k utterances) is enough for a weekend.
   A 2026 review lists 12 h of Sinhala in FLEURS, but the google/fleurs
   Hugging Face page (checked 11 Dec 2026) has no Sinhala config, so it is not used.
2. **Speaker-disjoint split** (deterministic hash), so no voice is in both
   train and test. Default test set: 500 utterances. Following Warusawithana
   et al. (LREC 2022), test and dev clips that are mostly Latin script
   (English) or contain numerals are removed, because their correct
   transcript is ambiguous. They stay in training.
3. **Zero-shot benchmark** of open models: Whisper (forced to Sinhala), Meta
   MMS with its Sinhala adapter, and any other HF ASR model (e.g. Cohere
   Transcribe 2 / Nano once you confirm their IDs).
4. **Fine-tune whisper-small** on a T4 (~45 min / 2000 steps).
5. **Error analysis:** WER, CER, share of output in Sinhala script, and the
   most common character confusions.

## Sinhala-specific details
- **CER is the headline metric.** Sinhala words are long; one wrong vowel sign
  makes a whole word wrong under WER.
- **Normalisation** (`sinasr/text.py`): NFC, removes zero-width joiners (ZWJ /
  ZWNJ, used inconsistently in conjuncts like ශ්‍රී), punctuation, extra spaces.
  The leaderboard also reports `cer_keep_joiners`, so the effect of this choice is visible.
- **Script check:** zero-shot Whisper often answers in the wrong script; the
  `sinhala_script_share` column catches this.

## Run it
Open `notebooks/sinhala_asr_colab.ipynb` in Colab (T4 GPU), upload this folder
as `sinhala-asr.zip`, run top to bottom. Or:
```bash
pip install -r requirements.txt
wget https://www.openslr.org/resources/52/utt_spk_text.tsv
wget https://www.openslr.org/resources/52/asr_sinhala_0.zip && unzip asr_sinhala_0.zip
python eval_asr.py --data . --models openai/whisper-small facebook/mms-1b-all
python finetune_whisper.py --data . --out whisper-small-si --max-steps 2000
python eval_asr.py --data . --models ./whisper-small-si
```

## About Cohere Transcribe 2
Announced 7 Dec 2026 as open-weight (Apache 2.0) ASR for 14 languages. I could
not confirm whether Sinhala is one of them or the exact Hugging Face ID, so it
is not hard-coded. Two ways to use it:
- If Sinhala is supported: add its ID to `--models` for the zero-shot table.
- If not: test it anyway. "A new open model claims 14 languages, here is what
  it does with a 15th" is a strong post on its own.

## Statistics
`python report_stats.py --results asr_results --compare BEFORE:AFTER` gives 95% CIs that resample speakers, and paired Wilcoxon tests (Holm-corrected) between two models on the same clips.

## Outputs (`asr_results/`)
- `leaderboard.csv` WER, CER, script share per model
- `pred_<model>.csv` every reference vs hypothesis
- `confusions_<model>.csv` top character errors

## Tests
`python -m pytest tests` checks normalisation, WER/CER, confusions and the
speaker-disjoint split offline (no GPU, no download).

## Paper angle
"How far do general open ASR models get on Sinhala, and how much does one
weekend of fine-tuning buy?" Contribution: speaker-disjoint benchmark on
OpenSLR 52 with Sinhala-aware normalisation, zero-shot vs fine-tuned
comparison, and a character-level error taxonomy (retroflex/dental, vowel
length, joiners). Add a learning curve (1, 2, 4 shards) for a stronger paper.
Venues: low-resource speech workshops (e.g. SIGUL / LoResMT-style) or a
regional IEEE conference.

## Limits to state honestly
- Read speech by crowd volunteers, not conversational or noisy audio.
- Transcripts may contain errors (the dataset notes this).
- Licence is CC BY-SA 4.0: share fine-tuned models under compatible terms
  and credit Kjartansson et al. (SLTU 2018).

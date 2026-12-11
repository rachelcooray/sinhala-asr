"""Fine-tune Whisper on Sinhala (OpenSLR 52, one shard) on a free Colab T4.

  python finetune_whisper.py --data /content/slr52 --model openai/whisper-small \
      --out whisper-small-si --max-steps 2000

whisper-small (244M) fits a T4 with fp16 and batch 16 + grad checkpointing.
Rough time on a T4: ~1.3 s/step, so 2000 steps is about 45 min.
Use whisper-base if you are short on time.

Why Whisper and not Cohere Transcribe 2 Nano? Whisper has a proven, documented
fine-tuning recipe in transformers. If Cohere publishes a fine-tuning recipe
for Transcribe 2 Nano, swap it in and compare: that comparison is itself a
good result for the post.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass

from sinasr.metrics import corpus_scores
from eval_asr import build_split


@dataclass
class Collator:
    processor: object
    decoder_start_token_id: int

    def __call__(self, features):
        inputs = [{"input_features": f["input_features"]} for f in features]
        batch = self.processor.feature_extractor.pad(inputs, return_tensors="pt")
        labels = [{"input_ids": f["labels"]} for f in features]
        lb = self.processor.tokenizer.pad(labels, return_tensors="pt")
        lab = lb["input_ids"].masked_fill(lb.attention_mask.ne(1), -100)
        if (lab[:, 0] == self.decoder_start_token_id).all().cpu().item():
            lab = lab[:, 1:]
        batch["labels"] = lab
        return batch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="openai/whisper-small")
    ap.add_argument("--out", default="whisper-small-si")
    ap.add_argument("--max-steps", type=int, default=2000)
    ap.add_argument("--max-train", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-5)
    args = ap.parse_args()

    import torch
    from datasets import Dataset
    from transformers import (Seq2SeqTrainer, Seq2SeqTrainingArguments,
                              WhisperForConditionalGeneration, WhisperProcessor)
    from sinasr.models import load_audio

    split = build_split(args.data, max_train=args.max_train)
    print({k: len(v) for k, v in split.items()})

    processor = WhisperProcessor.from_pretrained(args.model, language="sinhala", task="transcribe")
    model = WhisperForConditionalGeneration.from_pretrained(args.model)
    model.generation_config.language = "sinhala"
    model.generation_config.task = "transcribe"
    model.generation_config.forced_decoder_ids = None

    def to_ds(utts):
        return Dataset.from_dict({"path": [u.path for u in utts], "text": [u.text for u in utts]})

    def prep(ex):
        audio = load_audio(ex["path"])
        ex["input_features"] = processor.feature_extractor(
            audio, sampling_rate=16000).input_features[0]
        ex["labels"] = processor.tokenizer(ex["text"]).input_ids
        return ex

    train = to_ds(split["train"]).map(prep, remove_columns=["path", "text"], num_proc=2)
    dev = to_ds(split["dev"]).map(prep, remove_columns=["path", "text"], num_proc=2)

    def compute_metrics(pred):
        ids = pred.predictions
        lab = pred.label_ids
        lab[lab == -100] = processor.tokenizer.pad_token_id
        hyps = processor.batch_decode(ids, skip_special_tokens=True)
        refs = processor.batch_decode(lab, skip_special_tokens=True)
        s = corpus_scores(refs, hyps)
        return {"wer": s["wer"], "cer": s["cer"]}

    targs = Seq2SeqTrainingArguments(
        output_dir=args.out,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=8,
        gradient_accumulation_steps=1,
        learning_rate=args.lr,
        warmup_steps=200,
        max_steps=args.max_steps,
        gradient_checkpointing=True,
        fp16=torch.cuda.is_available(),
        eval_strategy="steps",
        eval_steps=500,
        save_steps=500,
        save_total_limit=2,
        logging_steps=50,
        predict_with_generate=True,
        generation_max_length=225,  # Sinhala is byte-heavy in the Whisper tokenizer
        load_best_model_at_end=True,
        metric_for_best_model="cer",
        greater_is_better=False,
        report_to="none",
        remove_unused_columns=False,
    )
    trainer = Seq2SeqTrainer(
        model=model, args=targs, train_dataset=train, eval_dataset=dev,
        data_collator=Collator(processor, model.config.decoder_start_token_id),
        compute_metrics=compute_metrics, processing_class=processor.feature_extractor,
    )
    trainer.train()
    trainer.save_model(args.out)
    processor.save_pretrained(args.out)
    print(f"saved to {args.out}. Now run: python eval_asr.py --data {args.data} --models {args.out}")


if __name__ == "__main__":
    main()

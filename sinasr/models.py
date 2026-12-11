"""Transcribe audio with different open ASR models.

Supported model kinds (auto-detected from the ID):
  - Whisper family (openai/whisper-*, or your fine-tuned checkpoint folder):
    forced to Sinhala transcription.
  - Meta MMS (facebook/mms-1b-all): loads the Sinhala adapter ("sin").
  - Anything else: generic transformers ASR pipeline (trust_remote_code=True).
    Use this for Cohere Transcribe 2 / Nano once you have their exact HF IDs.
"""
from __future__ import annotations


def load_audio(path: str, sr: int = 16000):
    import librosa
    y, _ = librosa.load(path, sr=sr, mono=True)
    return y


class Transcriber:
    def __init__(self, model_id: str, device: str | None = None, batch_size: int = 8):
        import torch
        self.model_id = model_id
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size = batch_size
        mid = model_id.lower()
        if "mms" in mid:
            self.kind = "mms"
            self._load_mms()
        else:
            self.kind = "whisper" if "whisper" in mid or self._is_whisper_dir() else "generic"
            self._load_pipeline()

    def _is_whisper_dir(self) -> bool:
        import json, os
        cfg = os.path.join(self.model_id, "config.json")
        if os.path.exists(cfg):
            return json.load(open(cfg)).get("model_type") == "whisper"
        return False

    def _load_pipeline(self):
        import torch
        from transformers import pipeline
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.pipe = pipeline("automatic-speech-recognition", model=self.model_id,
                             device=self.device, torch_dtype=dtype, trust_remote_code=True)

    def _load_mms(self):
        from transformers import AutoProcessor, Wav2Vec2ForCTC
        self.proc = AutoProcessor.from_pretrained(self.model_id)
        self.model = Wav2Vec2ForCTC.from_pretrained(self.model_id).to(self.device)
        self.proc.tokenizer.set_target_lang("sin")
        self.model.load_adapter("sin")

    def transcribe(self, paths: list[str]) -> list[str]:
        out: list[str] = []
        for i in range(0, len(paths), self.batch_size):
            audio = [load_audio(p) for p in paths[i:i + self.batch_size]]
            out.extend(self._batch(audio))
        return out

    def _batch(self, audio) -> list[str]:
        import torch
        if self.kind == "mms":
            inputs = self.proc(audio, sampling_rate=16000, return_tensors="pt", padding=True)
            with torch.no_grad():
                logits = self.model(**{k: v.to(self.device) for k, v in inputs.items()}).logits
            return self.proc.batch_decode(logits.argmax(-1))
        kw = {}
        if self.kind == "whisper":
            kw["generate_kwargs"] = {"language": "sinhala", "task": "transcribe"}
        res = self.pipe([{"raw": a, "sampling_rate": 16000} for a in audio],
                        batch_size=len(audio), **kw)
        return [r["text"].strip() for r in res]

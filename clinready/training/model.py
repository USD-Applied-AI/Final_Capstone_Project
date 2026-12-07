"""Inference wrapper for a trained readiness classifier (transformer directory or sklearn baseline)."""
from __future__ import annotations

import json
import threading
from pathlib import Path

import numpy as np

from .dataset import LABELS

_CACHE: dict[str, "ReadinessClassifier"] = {}
_LOCK = threading.Lock()


class ReadinessClassifier:
    """Trained chunk classifier (fine-tuned transformer or scikit-learn baseline) for inference."""
    def __init__(self, path: str | Path, device: str = "auto"):
        self.path = Path(path)
        self.kind = "sklearn" if (self.path / "model.joblib").exists() else "transformer"
        info = {}
        if (self.path / "results.json").exists():
            info = json.loads((self.path / "results.json").read_text(encoding="utf-8"))
        self.name = info.get("model", self.path.name)
        if self.kind == "sklearn":
            import joblib

            self.model = joblib.load(self.path / "model.joblib")
            self.device = "cpu"
        else:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            self.device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
            self.tok = AutoTokenizer.from_pretrained(self.path)
            self.model = AutoModelForSequenceClassification.from_pretrained(self.path).to(self.device).eval()
            self.max_len = int(info.get("max_len", 256))

    def predict_proba(self, texts: list[str], batch_size: int = 16) -> np.ndarray:
        """Class probabilities (n_texts x 5) in the order of dataset.LABELS."""
        if not texts:
            return np.zeros((0, len(LABELS)))
        if self.kind == "sklearn":
            return self.model.predict_proba(texts)
        import torch

        out = []
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                enc = self.tok(texts[i:i + batch_size], truncation=True, max_length=self.max_len, padding=True,
                               return_tensors="pt").to(self.device)
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=self.device == "cuda"):
                    logits = self.model(**enc).logits
                out.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
        return np.concatenate(out)


def load_classifier(path: str | Path, device: str = "auto") -> ReadinessClassifier | None:
    """Load (and cache) a classifier; returns None if no trained model exists at `path`."""
    p = Path(path)
    if not p.exists() or not (any(p.glob("*.safetensors")) or any(p.glob("*.bin")) or (p / "model.joblib").exists()):
        return None
    key = str(p.resolve())
    with _LOCK:
        if key not in _CACHE:
            _CACHE[key] = ReadinessClassifier(p, device)
        return _CACHE[key]

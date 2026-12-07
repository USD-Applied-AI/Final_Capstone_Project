"""Training for the AI-readiness chunk classifier.

Two model families are trained on the same weakly-supervised data (see dataset.py):

* Baseline (traditional ML): TF-IDF word + character n-grams -> multinomial logistic regression.
* Neural (deep learning): a pre-trained transformer encoder fine-tuned end-to-end for 5-way sequence
  classification (cross-entropy loss, AdamW, linear warm-up/decay, mixed precision, early stopping on
  validation macro-F1).

    # baseline
    python -m clinready.training.train baseline
    # one transformer run
    python -m clinready.training.train transformer --model distilbert-base-uncased --lr 5e-5 --epochs 3
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np

from .dataset import LABELS, load_split

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "training"
MODELS = ROOT / "models"


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def metrics(y_true, y_pred) -> dict:
    """Accuracy, macro-F1, binary not-ready F1, per-class report and confusion matrix."""
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    bin_true, bin_pred = (y_true != 0).astype(int), (y_pred != 0).astype(int)  # 0 = clean -> "not ready" = 1
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4),
        "binary_not_ready_f1": round(float(f1_score(bin_true, bin_pred)), 4),
        "binary_accuracy": round(float(accuracy_score(bin_true, bin_pred)), 4),
        "per_class": classification_report(y_true, y_pred, labels=list(range(len(LABELS))),
                                           target_names=LABELS, output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=list(range(len(LABELS)))).tolist(),
    }


def _load(data_dir: Path, limit: int = 0):
    out = {}
    for s in ("train", "val", "test"):
        rows = load_split(data_dir / f"readiness_{s}.jsonl")
        if limit:
            rows = rows[:limit]
        out[s] = rows
    return out


# ------------------------------------------------------------------------------------------ baseline
def train_baseline(data_dir: Path = DATA, out_dir: Path = MODELS / "baseline_tfidf_lr", C: float = 4.0) -> dict:
    """TF-IDF (word 1-2 grams + char 2-5 grams) + logistic regression."""
    import joblib
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import FeatureUnion, Pipeline

    d = _load(data_dir)
    pipe = Pipeline([
        ("features", FeatureUnion([
            ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=60000, sublinear_tf=True)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, max_features=120000,
                                     sublinear_tf=True, lowercase=False)),
        ])),
        ("clf", LogisticRegression(C=C, max_iter=3000, class_weight="balanced")),
    ])
    t0 = time.time()
    pipe.fit([r["text"] for r in d["train"]], [r["label_id"] for r in d["train"]])
    train_s = time.time() - t0
    res = {"model": "tfidf+logreg", "C": C, "train_seconds": round(train_s, 1)}
    for split in ("val", "test"):
        X = [r["text"] for r in d[split]]
        t0 = time.time()
        pred = pipe.predict(X)
        res[f"{split}_ms_per_chunk"] = round((time.time() - t0) * 1000 / max(1, len(X)), 3)
        res[split] = metrics([r["label_id"] for r in d[split]], pred)
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, out_dir / "model.joblib")
    (out_dir / "results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


# --------------------------------------------------------------------------------------- transformer
def train_transformer(model_name: str = "distilbert-base-uncased", data_dir: Path = DATA,
                      out_dir: Path | None = None, lr: float = 5e-5, epochs: int = 3, batch_size: int = 8,
                      grad_accum: int = 2, max_len: int = 256, warmup: float = 0.1, weight_decay: float = 0.01,
                      patience: int = 1, seed: int = 42, limit: int = 0, log_every: int = 20) -> dict:
    """Fine-tune a transformer encoder for 5-way chunk classification. Returns results incl. history."""
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    set_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = out_dir or MODELS / f"readiness_{model_name.split('/')[-1]}_lr{lr:g}"
    d = _load(data_dir, limit)
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)),
        label2id={l: i for i, l in enumerate(LABELS)}).to(device)

    def collate(rows):
        enc = tok([r["text"] for r in rows], truncation=True, max_length=max_len, padding=True, return_tensors="pt")
        enc["labels"] = torch.tensor([r["label_id"] for r in rows])
        return enc

    train_dl = DataLoader(d["train"], batch_size=batch_size, shuffle=True, collate_fn=collate)
    eval_dl = {s: DataLoader(d[s], batch_size=batch_size * 2, collate_fn=collate) for s in ("val", "test")}
    steps = math.ceil(len(train_dl) / grad_accum) * epochs
    no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight")
    params = [{"params": [p for n, p in model.named_parameters() if not any(k in n for k in no_decay)],
               "weight_decay": weight_decay},
              {"params": [p for n, p in model.named_parameters() if any(k in n for k in no_decay)],
               "weight_decay": 0.0}]
    opt = torch.optim.AdamW(params, lr=lr)
    sched = get_linear_schedule_with_warmup(opt, int(warmup * steps), steps)
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    @torch.no_grad()
    def evaluate(split):
        model.eval()
        preds, golds, loss_sum, n = [], [], 0.0, 0
        t0 = time.time()
        for batch in eval_dl[split]:
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                out = model(**batch)
            loss_sum += out.loss.item() * batch["labels"].size(0)
            n += batch["labels"].size(0)
            preds += out.logits.argmax(-1).tolist()
            golds += batch["labels"].tolist()
        ms = (time.time() - t0) * 1000 / max(1, n)
        model.train()
        return {"loss": round(loss_sum / max(1, n), 4), "ms_per_chunk": round(ms, 3), **metrics(golds, preds)}

    history = {"step": [], "epoch_eval": []}
    best_f1, bad_epochs, global_step = -1.0, 0, 0
    t_start = time.time()
    model.train()
    for epoch in range(1, epochs + 1):
        running = 0.0
        for i, batch in enumerate(train_dl, start=1):
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                loss = model(**batch).loss / grad_accum
            scaler.scale(loss).backward()
            running += loss.item() * grad_accum
            if i % grad_accum == 0 or i == len(train_dl):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
                global_step += 1
                if global_step % log_every == 0:
                    history["step"].append({"step": global_step, "epoch": epoch, "train_loss": round(running / (log_every * grad_accum), 4),
                                            "lr": sched.get_last_lr()[0]})
                    running = 0.0
        val = evaluate("val")
        history["epoch_eval"].append({"epoch": epoch, "val_loss": val["loss"], "val_accuracy": val["accuracy"],
                                      "val_macro_f1": val["macro_f1"], "elapsed_s": round(time.time() - t_start, 1)})
        print(f"[{model_name}] epoch {epoch}: val loss {val['loss']:.4f} acc {val['accuracy']:.4f} macro-F1 {val['macro_f1']:.4f}")
        if val["macro_f1"] > best_f1:
            best_f1, bad_epochs = val["macro_f1"], 0
            out_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(out_dir)
            tok.save_pretrained(out_dir)
        else:
            bad_epochs += 1
            if bad_epochs > patience:
                print("early stopping")
                break

    # reload the best checkpoint for the final test evaluation
    model = AutoModelForSequenceClassification.from_pretrained(out_dir).to(device)
    test = evaluate("test")
    val = evaluate("val")
    res = {"model": model_name, "lr": lr, "epochs_run": len(history["epoch_eval"]), "batch_size": batch_size,
           "grad_accum": grad_accum, "max_len": max_len, "warmup": warmup, "weight_decay": weight_decay,
           "seed": seed, "device": device,
           "hardware": torch.cuda.get_device_name(0) if device == "cuda" else "cpu", "params_millions": round(sum(p.numel() for p in model.parameters()) / 1e6, 1),
           "train_seconds": round(time.time() - t_start, 1), "best_val_macro_f1": best_f1,
           "val": val, "test": test, "history": history,
           "train_examples": len(d["train"]), "val_examples": len(d["val"]), "test_examples": len(d["test"])}
    (out_dir / "results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    if device == "cuda":
        del model
        torch.cuda.empty_cache()
    return res


def main() -> int:
    """Command-line entry point (baseline or transformer)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["baseline", "transformer"])
    ap.add_argument("--model", default="distilbert-base-uncased")
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--limit", type=int, default=0, help="use only the first N examples per split (smoke test)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.kind == "baseline":
        res = train_baseline()
    else:
        res = train_transformer(a.model, lr=a.lr, epochs=a.epochs, batch_size=a.batch_size, grad_accum=a.grad_accum,
                                max_len=a.max_len, limit=a.limit, out_dir=Path(a.out) if a.out else None)
    print(json.dumps({k: v for k, v in res.items() if k not in ("history", "val")}, indent=2, default=str)[:3000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

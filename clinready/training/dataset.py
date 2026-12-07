"""Weakly-supervised training data for the neural AI-readiness classifier.

Labels come from *controlled corruption* rather than manual annotation: real clinical-trial text is chunked
exactly as the vectorization agent would chunk it (label `clean`), and each clean chunk is paired with a copy
carrying one realistic defect. The model therefore learns to recognise chunks that would harm retrieval.

Classes
    clean      original, sentence-aligned chunk
    ocr_noise  character confusions / glued words / junk symbols (variable severity)
    shuffled   sentence order destroyed (bad multi-column extraction)
    phi        synthetic patient identifiers inserted (randomly generated, varied formats)
    fragment   window cut mid-word at both ends (chunk not self-contained)

Splits are made by *document* so no source text appears in more than one split.

    python -m clinready.training.dataset --src data/raw/ctgov --out data/training
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

from ..eval.degrade import ocr_noise
from ..parsing import parse_file
from ..textutil import chunk_text, text_integrity

LABELS = ["clean", "ocr_noise", "shuffled", "phi", "fragment"]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}

FIRST = ["Maria", "John", "Aisha", "Wei", "Carlos", "Fatima", "James", "Priya", "Olga", "Kwame", "Linda", "Ahmed",
         "Sofia", "Hiroshi", "Grace", "Mateo", "Elena", "David", "Nadia", "Samuel"]
LAST = ["Gonzalez", "Peterson", "Khan", "Zhang", "Silva", "Haddad", "Miller", "Sharma", "Ivanova", "Mensah",
        "Brown", "Rahman", "Rossi", "Tanaka", "Okafor", "Lopez", "Novak", "Cohen", "Ali", "Nguyen"]


def _fake_phi(rnd: random.Random) -> str:
    name = f"{rnd.choice(FIRST)} {rnd.choice(LAST)}"
    mrn = rnd.choice([f"{rnd.randint(10**6, 10**8 - 1)}", f"A{rnd.randint(10**5, 10**7)}", f"MR-{rnd.randint(1000, 99999)}"])
    dob = rnd.choice([f"{rnd.randint(1, 12):02d}/{rnd.randint(1, 28):02d}/{rnd.randint(1940, 2005)}",
                      f"{rnd.randint(1940, 2005)}-{rnd.randint(1, 12):02d}-{rnd.randint(1, 28):02d}"])
    ssn = f"{rnd.randint(100, 665)}-{rnd.randint(10, 99)}-{rnd.randint(1000, 9999)}"
    templates = [
        f"Patient Name: {name}  MRN: {mrn}  DOB: {dob}",
        f"Subject {name} (DOB {dob}) was enrolled at site 104.",
        f"Participant name: {name}, SSN {ssn}",
        f"{name}, medical record number {mrn}, date of birth {dob}",
        f"Contact: {name}, phone ({rnd.randint(200, 999)}) {rnd.randint(200, 999)}-{rnd.randint(1000, 9999)}, MRN {mrn}",
    ]
    return rnd.choice(templates)


def corrupt(text: str, label: str, rnd: random.Random, neighbor: str | None = None) -> str:
    """Apply one defect. Corruptions are length-preserving so text length is not a shortcut feature.

    `neighbor` is the next chunk of the same document (used to build realistic fragments)."""
    if label == "ocr_noise":
        return ocr_noise(text, rate=rnd.uniform(0.04, 0.25), seed=rnd.randint(0, 10**6))
    if label == "shuffled":
        sents = re.split(r"(?<=[.!?;:])\s+", text)
        if len(sents) < 4:  # too few sentences: shuffle clause-sized word spans instead
            words = text.split()
            k = max(4, len(words) // 8)
            sents = [" ".join(words[i:i + k]) for i in range(0, len(words), k)]
        orig = list(sents)
        for _ in range(5):
            rnd.shuffle(sents)
            if sents != orig:
                break
        return " ".join(sents)
    if label == "phi":
        # insert identifiers, then drop the original sentence(s) that best restore the original length,
        # so chunk length is not a shortcut feature
        n = len(text)
        sents = re.split(r"(?<=[.!?])\s+", text)
        phi = [_fake_phi(rnd) for _ in range(rnd.randint(1, 2))]
        for x in phi:
            sents.insert(rnd.randint(0, len(sents)), x)
        while True:
            excess = len(" ".join(sents)) - n
            removable = [i for i, x in enumerate(sents) if x not in phi]
            if excess <= 40 or len(removable) <= 1:
                break
            k = min(removable, key=lambda i: abs(len(sents[i]) - excess))
            if len(sents[k]) > excess + 120:  # removing it would overshoot badly
                break
            sents.pop(k)
        return " ".join(sents)
    if label == "fragment":
        # a window of the SAME length that straddles this chunk and the next one, cut mid-word at both ends:
        # what a naive fixed-size chunker produces
        joined = f"{text} {neighbor or text}"
        n = len(text)
        start = rnd.randint(max(2, n // 5), max(3, int(n * 0.6)))
        while start < len(joined) - 1 and not (joined[start].isalpha() and joined[start - 1].isalpha()):
            start += 1
        end = min(len(joined) - 1, start + n)
        while end > start + n // 2 and not (joined[end - 1].isalpha() and joined[end].isalpha()):
            end -= 1
        return joined[start:end]
    return text


def document_chunks(path: Path, size: int = 1000, min_len: int = 300) -> list[str]:
    """Clean, sentence-aligned chunks of one document (same chunker as the vectorization agent)."""
    doc = parse_file(path, table_scan_pages=0)
    chunks = []
    for c in chunk_text(doc.full_text, size=size, overlap=0):
        c = c.strip()
        if len(c) < min_len:
            continue
        integ = text_integrity(c)
        if integ["garbage_token_ratio"] > 0.05 or integ["stopword_ratio"] < 0.08:
            continue  # tables / reference lists / already-garbled source text are not a reliable "clean" example
        chunks.append(c)
    return chunks


def build(src: Path, out: Path, max_chunks_per_doc: int = 80, seed: int = 13,
          split=(0.7, 0.15, 0.15)) -> dict:
    """Build the train/val/test JSONL files (document-level split) and a dataset summary."""
    rnd = random.Random(seed)
    docs = sorted(p for p in src.iterdir() if p.suffix.lower() in (".pdf", ".docx", ".txt", ".pptx"))
    rnd.shuffle(docs)
    n_train, n_val = int(len(docs) * split[0]), int(len(docs) * split[1])
    assignment = {d.name: ("train" if i < n_train else "val" if i < n_train + n_val else "test")
                  for i, d in enumerate(docs)}
    out.mkdir(parents=True, exist_ok=True)
    files = {s: open(out / f"readiness_{s}.jsonl", "w", encoding="utf-8") for s in ("train", "val", "test")}
    stats = {s: Counter() for s in files}
    per_doc = []
    defects = LABELS[1:]
    try:
        for d in docs:
            split_name = assignment[d.name]
            try:
                chunks = document_chunks(d)
            except Exception as exc:  # unreadable file - report and skip
                print(f"skip {d.name}: {exc}")
                continue
            idx = list(range(len(chunks)))
            if len(idx) > max_chunks_per_doc:
                idx = sorted(rnd.sample(idx, max_chunks_per_doc))
            per_doc.append({"doc": d.name, "split": split_name, "chunks": len(idx)})
            for i, j in enumerate(idx):
                c = chunks[j]
                neighbor = chunks[j + 1] if j + 1 < len(chunks) else (chunks[j - 1] if j else None)
                defect = defects[i % len(defects)] if split_name != "train" else rnd.choice(defects)
                for label, text in (("clean", c), (defect, corrupt(c, defect, rnd, neighbor))):
                    rec = {"text": text, "label": label, "label_id": LABEL2ID[label], "doc": d.name}
                    files[split_name].write(json.dumps(rec) + "\n")
                    stats[split_name][label] += 1
    finally:
        for f in files.values():
            f.close()
    summary = {"documents": {s: sum(1 for v in assignment.values() if v == s) for s in files},
               "examples": {s: dict(c) for s, c in stats.items()}, "labels": LABELS, "seed": seed,
               "per_document": per_doc}
    (out / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def load_split(path: Path) -> list[dict]:
    """Load one JSONL split as a list of records."""
    with open(path, encoding="utf-8") as fh:
        return [json.loads(l) for l in fh]


def main() -> int:
    """Command-line entry point."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/raw/ctgov")
    ap.add_argument("--out", default="data/training")
    ap.add_argument("--max-chunks-per-doc", type=int, default=80)
    ap.add_argument("--seed", type=int, default=13)
    a = ap.parse_args()
    s = build(Path(a.src), Path(a.out), a.max_chunks_per_doc, a.seed)
    print(json.dumps({k: v for k, v in s.items() if k != "per_document"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

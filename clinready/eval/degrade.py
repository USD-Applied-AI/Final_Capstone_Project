"""Controlled degradations that turn an AI-ready document into a labeled 'not ready' variant.

Each function takes clean text and returns degraded text. These create the ground-truth evaluation set
for the readiness gate (precision / recall of catching degraded documents).
"""
from __future__ import annotations

import random
import re

OCR_CONFUSIONS = {"e": "c", "l": "1", "o": "0", "rn": "m", "m": "rn", "i": "!", "s": "5", "a": "@", "t": "f",
                  "h": "b", "n": "ri"}


def ocr_noise(text: str, rate: float = 0.12, seed: int = 0) -> str:
    """Simulate a poor OCR pass: character confusions, dropped spaces, junk symbols."""
    rnd = random.Random(seed)
    out = []
    for word in text.split(" "):
        r = rnd.random()
        if r < rate:
            w = list(word)
            for _ in range(max(1, len(w) // 3)):
                if not w:
                    break
                i = rnd.randrange(len(w))
                ch = w[i].lower()
                w[i] = OCR_CONFUSIONS.get(ch, rnd.choice("~^|}{¦§¤"))
            word = "".join(w)
        elif r < rate * 1.4:
            word = word + rnd.choice(["", "", "~", "|", "°"])
        out.append(word)
    noisy = " ".join(out)
    # randomly glue words together (lost spaces)
    return re.sub(r" (?=[a-z])", lambda m: "" if rnd.random() < rate / 2 else " ", noisy)


def remove_sections(text: str, keywords: tuple[str, ...] = ("inclusion", "exclusion", "statistic", "adverse",
                                                             "endpoint", "objective", "sample size"),
                    seed: int = 0) -> str:
    """Drop paragraphs that contain core-section keywords (simulates an incomplete export)."""
    paras = re.split(r"\n\s*\n", text)
    kept = [p for p in paras if not any(k in p.lower() for k in keywords)]
    return "\n\n".join(kept) if kept else text[: len(text) // 5]


def truncate(text: str, keep: float = 0.15) -> str:
    """Keep only the first part of the text (simulates an incomplete upload)."""
    return text[: max(500, int(len(text) * keep))]


FAKE_PHI = [
    "Patient Name: Maria Gonzalez   MRN: 00483920   DOB: 04/12/1961   SSN: 512-44-8391",
    "Subject Name: John Peterson   Medical Record Number: A7734120   Date of Birth: 1975-09-30",
    "Participant name: Aisha Khan   MRN: 9928341   DOB: 11/02/1988   SSN: 287-65-4432",
]


def inject_phi(text: str, n: int = 6, seed: int = 0) -> str:
    """Insert synthetic patient-identifier lines at random paragraph positions."""
    rnd = random.Random(seed)
    paras = re.split(r"\n\s*\n", text)
    for _ in range(n):
        i = rnd.randrange(len(paras))
        paras.insert(i, rnd.choice(FAKE_PHI))
    return "\n\n".join(paras)


def shuffle_sentences(text: str, seed: int = 0) -> str:
    """Destroy logical order (e.g. a bad multi-column PDF extraction)."""
    rnd = random.Random(seed)
    sents = re.split(r"(?<=[.!?])\s+", text)
    rnd.shuffle(sents)
    return " ".join(sents)


def strip_structure(text: str) -> str:
    """Remove line breaks / headings (e.g. a text dump with all formatting lost)."""
    return re.sub(r"\s+", " ", text)


DEGRADATIONS = {
    "ocr_noise": ocr_noise,
    "missing_sections": remove_sections,
    "truncated": truncate,
    "phi_injected": inject_phi,
    "shuffled": shuffle_sentences,
    "structure_lost": strip_structure,
}

"""Text utilities shared by agents: normalisation, MinHash, quality signals, PHI patterns, chunking."""
from __future__ import annotations

import hashlib
import re
from collections import Counter

WORD = re.compile(r"[A-Za-z][A-Za-z'\-]*")
TOKEN = re.compile(r"\S+")
NCT = re.compile(r"\bNCT\d{8}\b")
STOPWORDS = set("""a an the of and or to in on for with by at from as is are was were be been will shall
may must should can this that these those it its which who whom whose not no any all each if than then
there their they he she we you your our his her be have has had do does did such other into during
after before between within per""".split())

# --- PHI / PII patterns: (name, regex, severity) ----------------------------------------------
PHI_PATTERNS: list[tuple[str, re.Pattern, str]] = [
    ("US SSN", re.compile(r"\b(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b"), "high"),
    ("Medical record number", re.compile(r"\b(?:MRN|medical record (?:number|no\.?|#))\s*[:#]?\s*[A-Z0-9-]{5,}\b", re.I), "high"),
    ("Date of birth", re.compile(r"\b(?:DOB|date of birth)\s*[:\-]?\s*\d{1,4}[/\-.]\d{1,2}[/\-.]\d{1,4}\b", re.I), "high"),
    ("Patient name", re.compile(r"\b(?:patient|subject|participant)(?: full)? name\s*[:\-]\s*[A-Z][a-z]+(?:\s+[A-Z]\.)?\s+[A-Z][a-z]+\b"), "high"),
    ("Email address", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "low"),
    ("Phone number", re.compile(r"(?:\+?1[\s.-]?)?\(?\b\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}\b"), "low"),
]

DATE_PATTERNS = [
    re.compile(r"\b(\d{1,2})[\s-](Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*[\s,-]+(\d{4})\b", re.I),
    re.compile(r"\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?\s+(\d{1,2}),?\s+(\d{4})\b", re.I),
    re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b"),
]


def sha256_bytes(data: bytes) -> str:
    """SHA-256 hex digest of raw bytes (file fingerprint)."""
    return hashlib.sha256(data).hexdigest()


def normalize(text: str) -> str:
    """Lower-case, strip punctuation and collapse whitespace (for hashing and matching)."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def text_sha256(text: str) -> str:
    """SHA-256 of the normalised text (same content in any format gives the same hash)."""
    return hashlib.sha256(normalize(text).encode("utf-8")).hexdigest()


def minhash_signature(text: str, num_perm: int = 128, shingle: int = 5) -> list[int]:
    """MinHash signature over word shingles, used for near-duplicate detection."""
    from datasketch import MinHash

    words = normalize(text).split()
    m = MinHash(num_perm=num_perm)
    if len(words) < shingle:
        m.update(" ".join(words).encode())
    else:
        for i in range(len(words) - shingle + 1):
            m.update(" ".join(words[i:i + shingle]).encode())
    return [int(v) for v in m.hashvalues]


def minhash_similarity(a: list[int], b: list[int]) -> float:
    """Estimated Jaccard similarity of two MinHash signatures."""
    if not a or not b or len(a) != len(b):
        return 0.0
    return sum(1 for x, y in zip(a, b) if x == y) / len(a)


# --- quality signals ----------------------------------------------------------------------------
def text_integrity(text: str, sample_chars: int = 200_000) -> dict:
    """Signals of extraction / OCR quality."""
    sample = text[:sample_chars]
    tokens = TOKEN.findall(sample)
    n = max(1, len(tokens))
    words = [t.lower().strip(".,;:()[]\"'") for t in tokens]
    stop_ratio = sum(1 for w in words if w in STOPWORDS) / n
    garbage = 0
    for t in tokens:
        core = t.strip(".,;:()[]\"'%")
        if not core:
            continue
        weird = sum(1 for ch in core if not (ch.isalnum() or ch in "-/'.,%+<>=±≥≤°µ&"))
        has_alpha = any(ch.isalpha() for ch in core)
        if weird / len(core) > 0.3:
            garbage += 1
        elif has_alpha and any(ch in "!@^~|{}¦§¤�" for ch in core):
            garbage += 1  # OCR symbol substitutions inside words, e.g. "!nflamm@t0~y"
        elif core.isalpha() and core.islower() and len(core) > 18:
            garbage += 1  # words glued together by lost spaces
        elif core.isalpha() and len(core) > 4 and not re.search(r"[aeiouyAEIOUY]", core):
            garbage += 1
        elif core.isalpha() and len(core) > 3 and re.search(r"[a-z][A-Z][a-z]", core):
            garbage += 1
        elif len(core) > 30 and not core.startswith("http"):
            garbage += 1
    garbage_ratio = garbage / n
    replacement = sample.count("�") + len(re.findall(r"\(cid:\d+\)", sample))
    hyphen_breaks = len(re.findall(r"[a-z]-\n[a-z]", sample))
    return {
        "tokens_sampled": len(tokens),
        "stopword_ratio": round(stop_ratio, 3),
        "garbage_token_ratio": round(garbage_ratio, 4),
        "replacement_chars": replacement,
        "hyphenation_breaks": hyphen_breaks,
    }


def detect_phi(text: str) -> list[dict]:
    """Find patient identifiers (high risk) and contact details (low risk); examples are masked."""
    hits = []
    for name, rx, severity in PHI_PATTERNS:
        matches = rx.findall(text)
        if matches:
            examples = [m if isinstance(m, str) else " ".join(m) for m in matches[:3]]
            hits.append({"type": name, "severity": severity, "count": len(matches),
                         "examples": [mask(e) for e in examples]})
    return hits


def mask(s: str) -> str:
    """Mask the middle of a sensitive string, e.g. 'Ma****ez'."""
    s = str(s)
    if len(s) <= 4:
        return "*" * len(s)
    return s[:2] + "*" * (len(s) - 4) + s[-2:]


def find_dates(text: str) -> list[str]:
    """Return ISO dates found in text (best effort)."""
    months = {m: i for i, m in enumerate(
        ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], start=1)}
    out = []
    for rx in DATE_PATTERNS:
        for m in rx.finditer(text):
            g = m.groups()
            try:
                if rx is DATE_PATTERNS[0]:
                    d, mo, y = int(g[0]), months[g[1][:3].lower()], int(g[2])
                elif rx is DATE_PATTERNS[1]:
                    mo, d, y = months[g[0][:3].lower()], int(g[1]), int(g[2])
                else:
                    y, mo, d = int(g[0]), int(g[1]), int(g[2])
                if 1980 <= y <= 2100 and 1 <= mo <= 12 and 1 <= d <= 31:
                    out.append(f"{y:04d}-{mo:02d}-{d:02d}")
            except (KeyError, ValueError):
                continue
    return out


def nct_ids(text: str) -> Counter:
    """Count the ClinicalTrials.gov identifiers mentioned in the text."""
    return Counter(NCT.findall(text))


def paragraph_duplication(text: str) -> dict:
    """Share of (long) paragraphs that are repeated within the document."""
    paras = [normalize(p) for p in re.split(r"\n\s*\n", text)]
    paras = [p for p in paras if len(p) >= 80]
    if not paras:
        return {"paragraphs": 0, "duplicate_ratio": 0.0}
    counts = Counter(paras)
    dups = sum(c - 1 for c in counts.values() if c > 1)
    return {"paragraphs": len(paras), "duplicate_ratio": round(dups / len(paras), 4)}


def grounded(value, text_norm: str) -> bool | None:
    """Is an extracted metadata value lexically supported by the document text?"""
    if value in (None, "", [], {}):
        return None
    if isinstance(value, (list, tuple)):
        checks = [grounded(v, text_norm) for v in value]
        checks = [c for c in checks if c is not None]
        return (sum(checks) / len(checks) >= 0.5) if checks else None
    v = normalize(str(value))
    if not v:
        return None
    if v in text_norm:
        return True
    toks = [t for t in v.split() if t not in STOPWORDS and len(t) > 2]
    if not toks:
        return v in text_norm
    present = sum(1 for t in toks if f" {t} " in f" {text_norm} ")
    return present / len(toks) >= 0.7


# --- chunking -------------------------------------------------------------------------------------
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\[])|\n{2,}")


def chunk_text(text: str, size: int = 1200, overlap: int = 150) -> list[str]:
    """Sentence-aware chunking with character overlap."""
    pieces = [p.strip() for p in SENT_SPLIT.split(text) if p and p.strip()]
    chunks, cur = [], ""
    for p in pieces:
        while len(p) > size:  # very long sentence/table row block
            head, p = p[:size], p[size - overlap:]
            if cur:
                chunks.append(cur)
                cur = ""
            chunks.append(head)
        if len(cur) + len(p) + 1 <= size:
            cur = f"{cur} {p}".strip()
        else:
            if cur:
                chunks.append(cur)
            tail = cur[-overlap:] if overlap and cur else ""
            cur = f"{tail} {p}".strip()
    if cur:
        chunks.append(cur)
    return chunks

"""Shared agent plumbing."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from ..db import Store
from ..llm import LLMClient


@dataclass
class Ctx:
    """Everything an agent needs besides the pipeline state."""
    settings: dict
    schema: dict
    store: Store
    llm: LLMClient
    run_id: str
    vectorstore_factory: Callable[[], Any]
    _vs: Any = None

    @property
    def vs(self):
        """Vector store, created lazily on first use."""
        if self._vs is None:
            self._vs = self.vectorstore_factory()
        return self._vs


@dataclass
class AgentResult:
    """What an agent returns: state updates plus a human-readable trace entry."""
    updates: dict
    summary: str
    status: str = "ok"            # ok | warning | skipped | error
    details: dict = field(default_factory=dict)


# Display metadata for the UI (also documents each agent's responsibility).
AGENT_INFO: dict[str, dict] = {
    "registry": {"label": "Registry Agent", "icon": "🗂️",
                 "role": "Checks the file fingerprint against the shared registry so documents that are already "
                         "vectorized are reused instead of re-embedded.", "uses_llm": False},
    "ingestion": {"label": "Ingestion Agent", "icon": "📥",
                  "role": "Parses PDF, Word, PowerPoint and text files into pages, headings, tables and sections; "
                          "flags scanned or empty pages.", "uses_llm": False},
    "dedup": {"label": "Near-Duplicate Agent", "icon": "🧬",
              "role": "Compares the content (MinHash over 5-word shingles) to every registered document to detect "
                      "the same content in another format or a new version.", "uses_llm": False},
    "extraction": {"label": "Metadata Extraction Agent", "icon": "🏷️",
                   "role": "Extracts business metadata (NCT ID, phase, sponsor, endpoints...) and domain keywords "
                           "against the clinical metadata schema, with supporting evidence quotes.", "uses_llm": True},
    "classic_dq": {"label": "Classic DQ Agent", "icon": "📏",
                   "role": "Scores classical data-quality dimensions: completeness, validity, accuracy, consistency, "
                           "uniqueness, timeliness, readability and privacy (PHI/PII).", "uses_llm": False},
    "context_dq": {"label": "Context DQ Agent", "icon": "🧠",
                   "role": "LLM-as-a-judge assessment of contextual quality: semantic coherence, section coverage, "
                           "metadata faithfulness, chunk self-containedness, terminology and clarity.", "uses_llm": True},
    "neural_dq": {"label": "Neural Readiness Classifier", "icon": "🧪",
                  "role": "Fine-tuned transformer that classifies each chunk as clean / OCR noise / shuffled / PHI / "
                          "fragment; its mean P(clean) is a learned, independent readiness signal.", "uses_llm": False},
    "scoring": {"label": "Readiness Scoring Agent", "icon": "⚖️",
                "role": "Combines both assessments into the AI-Readiness Score, applies hard rules and decides "
                        "Approve / Remediate / Reject, with remediation advice.", "uses_llm": True},
    "vectorization": {"label": "Vectorization Agent", "icon": "🧊",
                      "role": "Section-aware chunking with contextual headers, embedding, and storage with full "
                              "metadata in the shared vector database.", "uses_llm": False},
}

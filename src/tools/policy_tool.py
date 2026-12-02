"""
Policy-lookup tool (Week 1).

Minimal retrieval-augmented lookup over `src/data/policy_docs/travel_policy.md`
using TF-IDF cosine similarity (scikit-learn) — no embedding API required, so
this tool works fully offline and is cheap to call hundreds of times in the
Week 4 eval harness.

Swap `_retrieve` for a real embedding-based vector store (e.g., Chroma/FAISS
+ an embeddings API) if richer semantic retrieval is needed later; the
public function signature (`check_travel_policy`) would not need to change.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

_POLICY_PATH = Path(__file__).resolve().parents[1] / "data" / "policy_docs" / "travel_policy.md"

# Per-category spend ceilings, mirrored from the policy doc so
# `check_travel_policy` can return a hard allow/deny signal in addition to
# the retrieved policy text (used by the Week 4 tool-call-correctness scorer).
CATEGORY_LIMITS = {
    "flight": 600.00,
    "hotel": 250.00,
    "meals": 75.00,
    "ground_transport": 80.00,
}
_CATEGORY_LIMITS = CATEGORY_LIMITS  # backwards-compatible alias


def _chunk_policy(text: str) -> list[str]:
    """Split the policy doc into one chunk per markdown `## ` section."""
    chunks = re.split(r"\n(?=## )", text)
    return [c.strip() for c in chunks if c.strip()]


def _load_chunks() -> list[str]:
    if not _POLICY_PATH.exists():
        return ["## General\nNo policy document found."]
    return _chunk_policy(_POLICY_PATH.read_text(encoding="utf-8"))


_CHUNKS = _load_chunks()
_VECTORIZER = TfidfVectorizer(stop_words="english")
_MATRIX = _VECTORIZER.fit_transform(_CHUNKS) if _CHUNKS else None


def _retrieve(query: str, top_k: int = 2) -> list[str]:
    if _MATRIX is None:
        return []
    query_vec = _VECTORIZER.transform([query])
    scores = cosine_similarity(query_vec, _MATRIX).flatten()
    ranked = sorted(range(len(_CHUNKS)), key=lambda i: scores[i], reverse=True)
    return [_CHUNKS[i] for i in ranked[:top_k]]


def check_travel_policy(category: str, amount: float) -> dict[str, Any]:
    """
    Check a spend amount against the company travel policy.

    Returns:
        {"category", "amount", "limit", "within_policy": bool, "policy_excerpt": str}
    """
    category = str(category).lower().strip()
    amount = float(amount)
    limit = CATEGORY_LIMITS.get(category)
    excerpts = _retrieve(f"{category} spending limit policy")

    if limit is None:
        return {
            "category": category,
            "amount": amount,
            "limit": None,
            "within_policy": None,
            "policy_excerpt": "\n\n".join(excerpts) or "No matching policy category found.",
            "note": "Unknown category — flagged for human review.",
        }

    return {
        "category": category,
        "amount": amount,
        "limit": limit,
        "within_policy": amount <= limit,
        "policy_excerpt": "\n\n".join(excerpts),
    }


TOOL_SCHEMA = {
    "name": "check_travel_policy",
    "description": (
        "Check whether a proposed spend amount for a category "
        "(flight, hotel, meals, ground_transport) complies with company travel policy."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "category": {"type": "string"},
            "amount": {"type": "number"},
        },
        "required": ["category", "amount"],
    },
}

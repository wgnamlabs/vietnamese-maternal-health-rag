"""Parse explicit source references and match them against indexed filenames."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping
from typing import Any


def _normalize(value: str) -> str:
    value = value.lower().replace("đ", "d")
    value = unicodedata.normalize("NFD", value)
    return "".join(char for char in value if unicodedata.category(char) != "Mn")


_REFERENCE_PATTERNS = (
    re.compile(r"\b(?:tai\s+lieu|quyet\s+dinh|van\s+ban|qd|decision|document|doc)\s*(?:so|no\.?|number)?\s*[-:#]?\s*(\d{3,6})\b"),
    re.compile(r"\b(?:qd|doc)[-_ ](\d{3,6})\b"),
)


def extract_document_references(query: str) -> tuple[str, ...]:
    """Return only numbers syntactically tied to a source/document label.

    Ordinary medical quantities, gestational weeks, ages and dosages are not
    interpreted as document references.
    """
    normalized = _normalize(str(query or ""))
    numbers = {match.group(1) for pattern in _REFERENCE_PATTERNS for match in pattern.finditer(normalized)}
    return tuple(sorted(numbers))


def source_matches_document_reference(source: str, number: str) -> bool:
    """Match a reference only against a document-number token in its filename."""
    normalized = _normalize(str(source or "")).replace("\\", "/")
    filename = normalized.rsplit("/", 1)[-1]
    stem = filename.rsplit(".", 1)[0]
    tokens = [token for token in re.split(r"[^a-z0-9]+", stem) if token]
    # Corpus filenames use the stable form qd_<number>_<year>_....
    return any(tokens[index] == "qd" and index + 1 < len(tokens) and tokens[index + 1] == str(number)
               for index in range(len(tokens)))


def chunk_matches_document_references(chunk: Any, references: tuple[str, ...]) -> bool:
    if not references:
        return True
    metadata: Mapping[str, Any] = getattr(chunk, "metadata", {}) or {}
    source = metadata.get("source_file") or metadata.get("source") or ""
    if not source:
        chunk_id = str(getattr(chunk, "chunk_id", ""))
        source = chunk_id.split("::", 1)[0]
    return any(source_matches_document_reference(str(source), number) for number in references)

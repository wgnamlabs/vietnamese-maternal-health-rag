"""Conservative retrieval-only normalization for informal Vietnamese questions.

The original user query is never replaced: callers use these variants only to
propose additional candidates, then rerank and verify against the untouched
query.
"""
from __future__ import annotations

import re


def retrieval_query_variants(query: str, *, limit: int = 2) -> list[str]:
    """Return bounded, meaning-preserving variants for common colloquialisms.

    Expansions target spelling/abbreviation and controlled reproductive/newborn
    terminology. They never add clinical facts, numbers, units, eligibility, or
    recommendations.
    """
    original = re.sub(r"\s+", " ", str(query or "")).strip()
    if not original or limit <= 0:
        return []

    normalized = original
    substitutions = (
        (r"(?<!\w)(\d{1,2})\s*w(?!\w)", r"\1 tuần"),
        (r"(?<!\w)j(?!\w)", "gì"),
        (r"(?<!\w)(?:ko|hok|hong)(?!\w)", "không"),
        (r"(?<!\w)dc(?!\w)", "được"),
        (r"(?<!\w)ji(?!\w)", "gì"),
        (r"(?<!\w)bầu(?!\w)", "mang thai"),
    )
    for pattern, replacement in substitutions:
        normalized = re.sub(pattern, replacement, normalized, flags=re.IGNORECASE)
    if re.search(r"mang thai", normalized, flags=re.IGNORECASE):
        normalized = re.sub(r"\bđi khám\b", "khám thai", normalized, flags=re.IGNORECASE)

    variants: list[str] = []
    if normalized.casefold() != original.casefold():
        variants.append(normalized)

    # Map user vocabulary to terminology used in the source corpus. Keep the
    # colloquial terms too, so dense retrieval retains the user's phrasing.
    expanded = normalized
    if re.search(r"đặt\s+vòng", normalized, flags=re.IGNORECASE):
        expanded += " dụng cụ tử cung DCTC"
    if re.search(r"khám\s+thai", normalized, flags=re.IGNORECASE):
        expanded += " lịch khám thai theo tuổi thai xét nghiệm siêu âm sàng lọc"
    if re.search(r"rụng\s+rốn", normalized, flags=re.IGNORECASE) and re.search(
        r"tắm", normalized, flags=re.IGNORECASE
    ):
        expanded += " tắm trẻ sơ sinh chăm sóc rốn"
    if expanded.casefold() not in {original.casefold(), *(v.casefold() for v in variants)}:
        variants.append(expanded)

    unique: list[str] = []
    seen = {original.casefold()}
    for variant in variants:
        variant = re.sub(r"\s+", " ", variant).strip()
        key = variant.casefold()
        if key not in seen and variant and len(variant) <= 240:
            unique.append(variant)
            seen.add(key)
        if len(unique) >= limit:
            break
    return unique

"""Conservative query-scope and clarifying-question checks for maternal RAG."""

from __future__ import annotations

import re
import unicodedata
from typing import Any


_MATERNAL_SCOPE_PHRASES = (
    "mang thai", "thai ky", "thai phu", "thai nhi", "tuan thai", "bau", "co bau",
    "truoc khi co thai", "truoc sinh", "sau sinh", "hau san", "cho con bu",
    "me cho con bu", "tre so sinh", "be so sinh", "be moi de", "em be", "day ron", "ron",
    "tien san giat", "dai thao duong thai ky", "tieu duong thai ky", "duong huyet thai ky",
    "kham thai", "xet nghiem thai ky", "xet nghiem duong huyet", "dat vong", "tranh thai",
    "ke hoach hoa gia dinh", "thuoc tranh thai", "rubella", "vac xin khi mang thai",
)


def _fold(value: str) -> str:
    text = str(value or "").casefold().replace("đ", "d")
    text = unicodedata.normalize("NFD", text)
    text = "".join(char for char in text if unicodedata.category(char) != "Mn")
    return re.sub(r"\s+", " ", text).strip()


def _has_phrase(text: str, phrase: str) -> bool:
    pattern = r"(?<![a-z0-9])" + re.escape(phrase).replace(r"\ ", r"\s+") + r"(?![a-z0-9])"
    return re.search(pattern, text) is not None


def is_maternal_scope_query(query: str) -> bool:
    """Return true only for explicit pregnancy, postpartum, newborn or reproductive cues."""
    folded = _fold(query)
    # Expand only common lexical abbreviations; preserve the untouched query
    # for retrieval, verification and generation.
    scope_text = re.sub(r"(?<![a-z0-9])xn(?![a-z0-9])", "xet nghiem", folded)
    # Conversational shorthand often omits "ky" (for example, "thai 3
    # thang giua"). Require a gestational trimester phrase so standalone
    # mentions of "thai" do not widen the maternal scope.
    if re.search(
        r"(?<![a-z0-9])thai\s+(?:\d{1,2}\s*)?(?:thang\s*(?:dau|giua|cuoi)|tam ca nguyet)(?![a-z0-9])",
        scope_text,
    ):
        return True
    return any(_has_phrase(scope_text, phrase) for phrase in _MATERNAL_SCOPE_PHRASES)


_TOKEN_ALIASES = {
    "bau": {"bau", "thai", "mang"},
    "thai": {"thai", "bau", "mang"},
    "mang": {"mang", "thai", "bau"},
    "xn": {"xn", "xet", "nghiem"},
    "dctc": {"dctc", "dat", "vong"},
}
_CLARIFICATION_STOPWORDS = {
    "ban", "minh", "toi", "em", "co", "la", "duoc", "khong", "gi", "nao",
    "bao", "nhieu", "khi", "vi", "voi", "cho", "mot", "theo", "hay",
    "can", "nen", "muon", "hoi", "lieu", "phai", "khong",
}


def _overlap_tokens(value: str) -> set[str]:
    tokens = {
        token for token in re.findall(r"[a-z0-9]+", _fold(value))
        if len(token) >= 3 and token not in _CLARIFICATION_STOPWORDS
    }
    # A repeated number is an entity overlap, not permission to infer whether
    # it means age, gestational week, dose, or another quantity.
    tokens.update(re.findall(r"\d+(?:[.,]\d+)?", _fold(value)))
    expanded = set(tokens)
    for token in tokens:
        expanded.update(_TOKEN_ALIASES.get(token, ()))
    return expanded


def assess_safe_clarifying_question(query: str, audit: Any) -> tuple[str | None, str]:
    """Validate a bounded question-only clarification and return a safe reason code."""
    if not is_maternal_scope_query(query) or not isinstance(audit, dict):
        return None, "out_of_scope_or_invalid_audit"
    if audit.get("needs_clarification") is not True:
        return None, "audit_did_not_request_clarification"
    candidate = audit.get("clarifying_question")
    if not isinstance(candidate, str):
        return None, "question_missing"
    candidate = re.sub(r"\s+", " ", candidate).strip().strip('"“”')
    if not candidate or len(candidate) > 280 or not candidate.endswith("?"):
        return None, "question_malformed_or_overlong"
    if any(mark in candidate for mark in ("\n", "\r", "*", "`", "<", ">", "•")):
        return None, "question_not_plain_text"
    folded = _fold(candidate)
    blocked_phrases = (
        "provide a passage", "provide passage", "allow external", "external source",
        "cung cap passage", "cung cap doan trich", "cho phep su dung nguon khac",
        "hay uong", "hay dung thuoc", "hay ngung thuoc", "den benh vien ngay", "goi cap cuu ngay",
    )
    if any(phrase in folded for phrase in blocked_phrases):
        return None, "question_contains_advice_or_external_source_request"
    # A postpartum interval is a safe, relevant missing detail when the query
    # concerns breastfeeding/postpartum IUD use. Require the question to ask
    # for that interval; same-topic overlap alone is insufficient.
    folded_query = _fold(query)
    postpartum_query = any(
        _has_phrase(folded_query, phrase)
        for phrase in ("cho con bu", "me cho con bu", "sau sinh", "hau san")
    )
    folded_audit = _fold(" ".join(str(item) for item in audit.get("missing_facets", [])))
    # Some audits describe the postpartum gap as a range (for example,
    # "between 48 hours and 4 weeks after birth") instead of explicitly saying
    # that the user's time since birth is missing. Asking that interval is a
    # relevant clarification for breastfeeding/postpartum questions, even
    # though the original colloquial query may not contain the word "sinh".
    postpartum_range_gap = (
        re.search(r"(?<!\d)48\s*(?:gio|hours?)(?![a-z])", folded_audit) is not None
        and re.search(r"(?<!\d)4\s*(?:tuan|weeks?)(?![a-z])", folded_audit) is not None
        and any(phrase in folded_audit for phrase in ("sau sinh", "after birth", "postpartum"))
    )
    missing_postpartum_interval = (
        "sinh" in folded_audit
        and ("bao lau" in folded_audit or "thoi diem" in folded_audit or "sau sinh" in folded_audit)
    ) or postpartum_range_gap
    folded_candidate = _fold(candidate)
    asks_postpartum_interval = (
        "sinh" in folded_candidate
        and any(phrase in folded_candidate for phrase in ("bao lau", "may ngay", "may tuan", "may thang"))
    )
    if missing_postpartum_interval:
        if not (postpartum_query and asks_postpartum_interval):
            return None, "no_safe_entity_or_topic_overlap"
    elif not _overlap_tokens(query).intersection(_overlap_tokens(candidate)):
        return None, "no_safe_entity_or_topic_overlap"
    return candidate, "accepted"


def select_safe_clarifying_question(query: str, audit: Any) -> str | None:
    """Select a bounded question-only clarification; reject advice or source requests."""
    return assess_safe_clarifying_question(query, audit)[0]

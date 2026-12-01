"""Safe recall of facts explicitly reported by the user in this conversation.

This module never treats assistant prose or retrieved material as user history.
It returns a quoted prior user message only for explicit memory/recall requests.
"""

from __future__ import annotations

import re
import unicodedata


def _fold(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text.casefold())
    plain = "".join(char for char in decomposed if not unicodedata.combining(char))
    return plain.replace("đ", "d")


_RECALL_MARKERS = (
    "ban hieu", "toi da noi", "minh da noi",
    "toi da cung cap", "minh da cung cap", "thong tin toi cung cap",
    "thong tin minh cung cap", "tinh trang hien tai toi", "tinh trang toi da",
    "tuoi thai hien tai", "toi dang mang thai bao nhieu", "toi mang thai bao nhieu",
    "ai vua sinh", "nguoi toi dang hoi", "tinh trang benh toi",
    "toi da dinh chinh", "thong tin da chinh", "chi tom tat thong tin da neu",
    "nhac lai ai", "xac nhan lai nguoi toi dang hoi thay",
    "thong tin nao toi da cung cap",
)
_SUBJECT_RECALL_MARKERS = (
    "ap dung cho ai", "ap dung voi ai", "cua ai toi da noi", "tinh trang cua ai",
    "dang tra loi cho tinh trang cua ai", "doi tuong dang duoc hoi",
    "cau dau la ve ai", "cau dau ve ai", "cau dau hoi ve ai", "nguoi nao dang duoc hoi",
)


def _is_subject_recall_request(question: str) -> bool:
    folded = _fold(question)
    return any(marker in folded for marker in _SUBJECT_RECALL_MARKERS)


def _is_recall_request(question: str) -> bool:
    folded = _fold(question)
    if _is_subject_recall_request(question):
        return True
    if any(marker in folded for marker in _RECALL_MARKERS):
        return True
    asks_week = any(term in folded for term in ("bao nhieu tuan", "may tuan", "tuan thai"))
    personal_reference = any(term in folded for term in ("toi", "minh", "vo toi", "chi toi", "be nha toi"))
    return asks_week and personal_reference


def _select_user_statements(question: str, history: list[dict]) -> list[str]:
    folded_question = _fold(question)
    user_messages = [str(turn.get("user", "")).strip() for turn in history if turn.get("user")]
    user_messages = [message for message in user_messages if message]
    if not user_messages:
        return []

    # Do not answer a request to restate previous assistant guidance by
    # quoting the user's old question. Those belong to normal RAG follow-up.
    if not _is_subject_recall_request(question) and any(
        term in folded_question for term in ("cau tra loi", "ten xet nghiem", "tai lieu", "y vua noi")
    ):
        return []

    asks_week = any(term in folded_question for term in ("tuan", "thai", "bao nhieu"))
    asks_health_status = any(term in folded_question for term in ("tinh trang", "chan doan", "benh", "cho con bu", "mang thai"))
    asks_subject = _is_subject_recall_request(question) or any(
        re.search(rf"\b{re.escape(term)}\b", folded_question)
        for term in ("ai", "nguoi", "doi tuong")
    )

    correction_markers = ("dinh chinh", "sua lai", "khong phai", "xin sua")
    last_correction = max(
        (index for index, message in enumerate(user_messages) if any(marker in _fold(message) for marker in correction_markers)),
        default=-1,
    )
    current_messages = user_messages[last_correction:] if last_correction >= 0 else user_messages

    fact_terms = (
        "mang thai", "tuan", "cho con bu", "da sinh", "vua sinh", "sau sinh", "sinh em be", "chan doan",
        "chi gai", "em gai", "vo toi", "chong toi", "me toi", "con toi", "con gai toi",
        "khong mang thai", "hoi thay", "khong hoi thay", "dinh chinh", "sua lai", "nguoi vua sinh",
    )
    current_messages = [message for message in current_messages if any(term in _fold(message) for term in fact_terms)]
    if not current_messages:
        return []

    if asks_subject:
        if "cau dau" in folded_question:
            return user_messages[:1]
        if any(term in folded_question for term in ("vua sinh", "nguoi sinh", "sinh em be")):
            birth_statements = [message for message in current_messages if "sinh" in _fold(message)]
            if birth_statements:
                return birth_statements[-2:]
        subject_statements = [
            message for message in current_messages
            if any(term in _fold(message) for term in ("toi", "vo toi", "chong toi", "chi gai", "em gai", "me toi", "con gai toi", "con toi"))
        ]
        if subject_statements:
            return subject_statements[-2:]

    if asks_week and asks_health_status:
        week_messages = [message for message in current_messages if re.search(r"\b\d{1,2}\s*tuan\b", _fold(message))]
        diagnosis_messages = [message for message in current_messages if any(term in _fold(message) for term in ("chan doan", "tieu duong", "tien san giat"))]
        selected = []
        if week_messages:
            selected.append(week_messages[-1])
        if diagnosis_messages and diagnosis_messages[-1] not in selected:
            latest_diagnosis = diagnosis_messages[-1]
            week_already_contains_status = bool(
                week_messages
                and "chan doan" in _fold(week_messages[-1])
                and any(term in _fold(week_messages[-1]) for term in ("chua", "khong"))
            )
            if not week_already_contains_status:
                selected.append(latest_diagnosis)
        if selected:
            return selected

    patterns: list[str] = []
    if asks_week:
        patterns = [r"\b\d{1,2}\s*(?:tuan|tuan\s*\d+)(?:\s*\d+\s*ngay)?\b"]
        matches = [message for message in current_messages if re.search(patterns[0], _fold(message))]
        if matches:
            # A later explicit correction supersedes the earlier user report.
            return [matches[-1]]
    if asks_health_status:
        terms = ("chan doan", "chua co chan doan", "cho con bu", "da sinh", "mang thai", "tuan")
        matches = [message for message in current_messages if any(term in _fold(message) for term in terms)]
        if matches:
            return [matches[-1]]
    if asks_subject:
        subject_terms = ("chi gai", "chi toi", "em gai", "vo toi", "me toi", "con gai", "con toi", "toi khong mang thai", "nguoi vua sinh")
        matches = [message for message in current_messages if any(term in _fold(message) for term in subject_terms)]
        if matches:
            return matches[-1:]
    return [current_messages[-1]]


def _first_subject_and_substance_summary(question: str, user_messages: list[str]) -> str | None:
    """Summarize explicit subject/substance details from the user's first question."""
    folded = _fold(question)
    if "cau dau" not in folded or not any(term in folded for term in ("chat gi", "thuoc gi", "loai gi")):
        return None
    first = next((message for message in user_messages if message.strip()), "")
    if not first:
        return None

    subject_patterns = (
        (r"\b(vợ|chồng|chị gái|em gái|anh trai|em trai|con gái|con trai|con|mẹ|bố|ba)\s+tôi\b", "bạn"),
        (r"\b(tôi|mình)\b", "bạn"),
    )
    subject = None
    for pattern, possessive in subject_patterns:
        match = re.search(pattern, first, flags=re.IGNORECASE)
        if match:
            phrase = match.group(1).casefold()
            subject = f"{phrase} của {possessive}" if phrase not in {"tôi", "mình"} else possessive
            break

    substance_pattern = r"\b(?:vitamin\s+[a-z0-9-]+|axit\s+folic|folate|omega\s*[- ]?\s*3|sắt|canxi|kẽm|i-ốt|iod)\b"
    substance_match = re.search(substance_pattern, first, flags=re.IGNORECASE)
    if not subject or not substance_match:
        return None
    substance = substance_match.group(0)
    return (
        f"Trong câu đầu, bạn nhắc đến {subject} và hỏi về {substance}. "
        "Đây là phần tóm tắt câu bạn đã nhập; tôi chưa xác minh thông tin này."
    )


def recall_user_context(question: str, history: list[dict] | None) -> str | None:
    """Return an exact, bounded quote for an explicit user-history question."""
    if not history or not _is_recall_request(question):
        return None
    statements = _select_user_statements(question, history)
    if not statements:
        return None
    if _is_subject_recall_request(question):
        user_messages = [str(turn.get("user", "")).strip() for turn in history if turn.get("user")]
        summary = _first_subject_and_substance_summary(question, user_messages)
        if summary:
            return summary
    folded_question = _fold(question)
    rendered_statements = []
    for message in statements:
        folded_message = _fold(message)
        if any(term in folded_question for term in ("tuan thai", "bao nhieu tuan", "tuoi thai")) and any(
            marker in folded_message for marker in ("dinh chinh", "sua lai", "khong phai")
        ):
            corrected_week = re.search(r"\b(\d{1,2})\s*tuần\b", message, flags=re.IGNORECASE)
            if corrected_week:
                rendered_statements.append(f"Bạn vừa đính chính tuổi thai hiện tại là {corrected_week.group(1)} tuần.")
                continue
        rendered_statements.append(f"“{message[:400]}”")
    quoted = "\n".join(f"- {message}" for message in rendered_statements)
    return (
        "Theo thông tin bạn đã tự chia sẻ trong cuộc trò chuyện này:\n"
        f"{quoted}\n"
        "Đây là lời bạn cung cấp, tôi chưa xác minh thông tin này."
    )

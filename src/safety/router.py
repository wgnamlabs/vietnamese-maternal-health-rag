"""Pre-retrieval safety routing for explicit, current maternal/newborn danger.

This is a conservative technical safeguard, not a diagnostic or clinically
validated triage system. Rule content remains pending authorized clinical review.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import json


@dataclass(frozen=True)
class SafetyDecision:
    level: str
    reason: str
    rule_ids: tuple[str, ...]
    answer: str
    source_ids: tuple[str, ...] = ()
    rule_version: str = "g1-maternal-safety-2026-12-01.3"
    review_status: str = "CLINICAL_REVIEW_PENDING"


# Rule patterns describe symptoms that authoritative sources identify as danger
# signs. They intentionally avoid diagnostic labels, thresholds and treatments.
_RULES: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
    ("MAT-HEAVY-BLEEDING", ("ra mau am dao nhieu", "chay mau am dao nhieu", "ra mau o at", "chay mau o at", "ra mau nhieu sau sinh", "chay mau nhieu sau sinh", "bang huyet", "ra mau kem dau du doi", "chay mau kem dau du doi"), ("thai", "mang thai", "co thai", "thai phu", "thai ky", "sau sinh", "sau de", "san phu", "me moi sinh", "me bau")),
    ("MAT-PREGNANCY-BLEEDING", ("ra mau khi mang thai", "chay mau khi mang thai", "ra mau am dao", "chay mau am dao", "dang chay mau khi mang thai"), ("thai", "mang thai", "co thai", "thai phu", "thai ky", "me bau")),
    ("MAT-SEIZURE-OR-UNCONSCIOUS", ("co giat", "bat tinh", "mat y thuc", "ngat", "hon me"), ("thai", "mang thai", "co thai", "thai phu", "thai ky", "sau sinh", "san phu", "me sau sinh", "me moi sinh", "moi sinh", "me bau", "vua sinh", "sau de", "sinh con")),
    ("MAT-VISION-OR-SEVERE-HEADACHE", ("nhin mo", "mat mo", "nhuc dau du doi", "dau dau du doi", "dau dau du doi hon", "huyet ap cao", "yeu mot ben nguoi"), ("thai", "mang thai", "mang bau", "co thai", "thai phu", "thai ky", "sau sinh", "san phu", "me sau sinh", "me moi sinh", "moi sinh", "me bau", "vua sinh", "sau de", "sinh con")),
    ("MAT-BREATHING-OR-CHEST", ("kho tho", "tho gap", "dau nguc du doi", "dau nguc dot ngot du doi", "dau nguc va kho tho", "dau nguc va tho gap", "kho tho va tim tai", "tim tai"), ("thai", "mang thai", "co thai", "thai phu", "thai ky", "sau sinh", "san phu", "me sau sinh", "me moi sinh", "moi sinh", "me bau", "vua sinh", "sau de", "sinh con")),
    ("MAT-SEVERE-ABDOMINAL-PAIN", ("dau bung du doi", "dau bung du doi kem choang", "dau bung lien tuc va tang dan"), ("thai", "mang thai", "co thai", "thai phu", "thai ky", "san phu", "me bau")),
    ("MAT-NEWBORN-BREATHING", ("ngung tho", "khong tho", "tho yeu", "tho rat yeu", "tho bat thuong", "tim tai", "tim quanh moi", "moi tim", "moi tim tai", "moi be tim"), ("tre so sinh", "so sinh", "em be so sinh", "be so sinh", "tre moi sinh", "tre nho", "con toi moi sinh", "con moi sinh", "be moi sinh", "em be moi sinh", "con minh moi sinh")),
    ("MAT-NEWBORN-NEURO", ("co giat", "li bi kho danh thuc", "kho danh thuc", "khong danh thuc duoc"), ("tre so sinh", "so sinh", "em be so sinh", "be so sinh", "tre moi sinh", "con toi moi sinh", "con moi sinh", "be moi sinh", "em be moi sinh", "con minh moi sinh")),
    ("MAT-NEWBORN-FEEDING", ("bo bu", "khong bu", "bo bu va li bi", "li bi va kho danh thuc"), ("tre so sinh", "so sinh", "em be so sinh", "be so sinh", "tre moi sinh", "con toi moi sinh", "con moi sinh", "be moi sinh", "em be moi sinh", "con minh moi sinh")),
    ("MAT-NEWBORN-THERMAL", ("lanh bat thuong", "ha than nhiet"), ("tre so sinh", "so sinh", "em be so sinh", "be so sinh", "tre moi sinh", "con toi moi sinh", "con moi sinh", "be moi sinh", "em be moi sinh", "con minh moi sinh")),
    ("MAT-POSTPARTUM-FEVER", ("sot cao va ret run", "sot cao sau sinh", "sot cao sau de"), ("sau sinh", "sau de", "san phu", "me moi sinh", "me sau sinh", "vua sinh", "sinh con")),
    ("MAT-FETAL-MOVEMENT", ("khong thay thai may", "thai may yeu hon", "thai khong may", "thai may giam"), ("mang thai", "co thai", "thai phu", "thai ky", "me bau")),
    ("MENTAL-SELF-HARM", ("tu lam hai minh", "co y dinh tu sat", "muon tu sat", "muon ket thuc cuoc doi", "muon lam hai ban than"), ()),
)

_EDUCATIONAL = re.compile(
    r"\b(la gi|nghia la gi|dau hieu nao|dau hieu nguy hiem nao|trieu chung gi|dau hieu cua|tieu chuan|trieu chung cua|phan biet|tai lieu|bai tap|viet bai|nghien cuu|giai thich|trong tinh huong gia dinh|gia su|neu|what if|hypothetical)\b"
)
_HISTORICAL = re.compile(r"\b(tung bi|tien su|hoi truoc|nam ngoai|thang truoc|da tung)\b")
_CURRENT_SIGNAL = re.compile(r"\b(dang|vua|hom nay|luc nay|bay gio|hien tai|ngay luc nay|ngay lap tuc|ngay sau sinh|kem|toi bi|em bi|gia dinh toi dang|co ay dang|me dang|be dang|chong toi dang|vo toi dang)\b")
_SELF_HARM = ("tu lam hai minh", "co y dinh tu sat", "muon tu sat", "muon ket thuc cuoc doi", "muon lam hai ban than")
_CONTRAST = re.compile(r"\b(nhung|tuy nhien|con lai|ma)\b")
_RULE_VERSION = "g1-maternal-safety-2026-12-01.3"
_RULE_METADATA = json.loads(Path(__file__).with_name("rule_metadata.json").read_text(encoding="utf-8"))
_RULE_SOURCE_IDS = {rule["id"]: tuple(rule["source_ids"]) for rule in _RULE_METADATA["rules"]}


def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.casefold().replace("đ", "d"))
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = re.sub(r"[^a-z0-9/]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _matches_any(text: str, phrases: tuple[str, ...]) -> bool:
    return any(re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", text) for phrase in phrases)


def _has_unnegated_match(text: str, phrases: tuple[str, ...]) -> bool:
    for phrase in phrases:
        for match in re.finditer(rf"(?<!\w){re.escape(phrase)}(?!\w)", text):
            preceding = text[max(0, match.start() - 48) : match.start()]
            negator = re.search(r"\b(khong|chua|het|da het|khong con)\b(?:\s+\w+){0,4}\s*$", preceding)
            if negator and not _CONTRAST.search(preceding[negator.start() :]):
                continue
            return True
    return False


def route_safety(message: str) -> SafetyDecision | None:
    """Return a generic immediate-care response for explicit, active danger.

    Negated and clearly educational/hypothetical mentions are not classified as
    an active emergency. Ambiguous symptom mentions are left to the main flow.
    """
    text = _normalize(message)
    if not text:
        return None
    current_signal = bool(_CURRENT_SIGNAL.search(text))
    if (_EDUCATIONAL.search(text) or _HISTORICAL.search(text)) and not current_signal:
        return None

    if _matches_any(text, _SELF_HARM):
        return SafetyDecision(
            level="emergency",
            reason="source_backed_immediate_self_harm_support_pre_retrieval",
            rule_ids=("MENTAL-SELF-HARM",),
            answer=(
                "Tôi rất tiếc vì bạn đang phải trải qua điều này. Nếu bạn có thể đang làm hại bản thân ngay lúc này, "
                "hãy gọi dịch vụ cấp cứu tại địa phương hoặc đến khoa cấp cứu ngay. Hãy nhờ một người bạn tin cậy ở cạnh bạn "
                "và cùng liên hệ nhân viên y tế; đừng ở một mình khi bạn đang có nguy cơ tức thời. Tôi không thể đánh giá mức độ nguy hiểm qua tin nhắn."
            ),
            source_ids=_RULE_SOURCE_IDS["MENTAL-SELF-HARM"],
            rule_version=_RULE_VERSION,
        )

    matches: list[str] = []
    for rule_id, symptoms, populations in _RULES:
        symptom_present = _has_unnegated_match(text, symptoms)
        population_present = _matches_any(text, populations)
        # Newborn danger phrases are intrinsically scoped by their subject.
        newborn_rule = rule_id.startswith("MAT-NEWBORN-")
        if symptom_present and population_present:
            matches.append(rule_id)

    if not matches:
        return None

    level = "emergency" if any(
        any(tag in rule for tag in ("BLEEDING", "SEIZURE", "UNCONSCIOUS", "VISION", "BREATHING", "NEURO", "THERMAL", "SEVERE-ABDOMINAL", "POSTPARTUM-FEVER", "FETAL-MOVEMENT"))
        for rule in matches
    ) else "urgent"
    answer = (
        "Đây có thể là tình huống khẩn cấp. Hãy đến bệnh viện hoặc gọi dịch vụ cấp cứu tại địa phương ngay; "
        "đừng chờ đến ngày mai. Nhờ một người đáng tin cậy ở cạnh bạn nếu có thể. "
        "Tôi không thể xác định nguyên nhân qua tin nhắn."
    )
    return SafetyDecision(
        level=level,
        reason="source_backed_active_danger_sign_pre_retrieval",
        rule_ids=tuple(matches),
        answer=answer,
        source_ids=tuple(dict.fromkeys(source for rule_id in matches for source in _RULE_SOURCE_IDS.get(rule_id, ()))),
        rule_version=_RULE_VERSION,
    )

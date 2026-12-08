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
    rule_version: str = "g1-maternal-safety-2026-12-07.2"
    review_status: str = "CLINICAL_REVIEW_PENDING"


# Rule patterns describe symptoms that authoritative sources identify as danger
# signs. They intentionally avoid diagnostic labels, thresholds and treatments.
_RULES: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
    ("MAT-HEAVY-BLEEDING", ("ra mau am dao nhieu", "chay mau am dao nhieu", "ra mau o at", "chay mau o at", "ra mau nhieu sau sinh", "chay mau nhieu sau sinh", "chay mau rat nhieu", "chay mau kha nhieu", "ra mau rat nhieu", "bang huyet", "ra mau kem dau du doi", "chay mau kem dau du doi"), ("thai", "mang thai", "co thai", "thai phu", "thai ky", "sau sinh", "sau de", "san phu", "me moi sinh", "me bau")),
    ("MAT-PREGNANCY-BLEEDING", ("ra mau khi mang thai", "chay mau khi mang thai", "ra mau am dao", "chay mau am dao", "dang chay mau khi mang thai"), ("thai", "mang thai", "co thai", "thai phu", "thai ky", "me bau")),
    ("MAT-SEIZURE-OR-UNCONSCIOUS", ("co giat", "bat tinh", "mat y thuc", "ngat", "hon me"), ("thai", "mang thai", "co thai", "thai phu", "thai ky", "sau sinh", "san phu", "me sau sinh", "me moi sinh", "moi sinh", "me bau", "vua sinh", "sau de", "sinh con")),
    ("MAT-VISION-OR-SEVERE-HEADACHE", ("nhin mo", "mat mo", "nhuc dau du doi", "dau dau du doi", "dau dau du doi hon", "huyet ap cao", "yeu mot ben nguoi"), ("thai", "mang thai", "mang bau", "co thai", "thai phu", "thai ky", "sau sinh", "san phu", "me sau sinh", "me moi sinh", "moi sinh", "me bau", "vua sinh", "sau de", "sinh con")),
    ("MAT-BREATHING-OR-CHEST", ("kho tho", "tho gap", "dau nguc du doi", "dau nguc dot ngot du doi", "dau nguc va kho tho", "dau nguc va tho gap", "kho tho va tim tai", "tim tai"), ("thai", "mang thai", "co thai", "thai phu", "thai ky", "sau sinh", "san phu", "me sau sinh", "me moi sinh", "moi sinh", "me bau", "vua sinh", "sau de", "sinh con")),
    ("MAT-SEVERE-ABDOMINAL-PAIN", ("dau bung du doi", "dau bung du doi kem choang", "dau bung lien tuc va tang dan"), ("thai", "mang thai", "co thai", "thai phu", "thai ky", "san phu", "me bau")),
    ("MAT-NEWBORN-BREATHING", ("ngung tho", "khong tho", "tho yeu", "tho rat yeu", "tho bat thuong", "tim tai", "tim quanh moi", "moi tim", "moi tim tai", "moi be tim"), ("tre so sinh", "so sinh", "em be so sinh", "be so sinh", "tre moi sinh", "tre nho", "con toi moi sinh", "con moi sinh", "be moi sinh", "em be moi sinh", "con minh moi sinh")),
    ("MAT-NEWBORN-NEURO", ("co giat", "li bi kho danh thuc", "kho danh thuc", "khong danh thuc duoc"), ("tre so sinh", "so sinh", "em be so sinh", "be so sinh", "tre moi sinh", "con toi moi sinh", "con moi sinh", "be moi sinh", "em be moi sinh", "con minh moi sinh")),
    ("MAT-NEWBORN-FEEDING", ("bo bu", "khong bu", "bu kem", "bu it hon", "bu yeu hon"), ("tre so sinh", "so sinh", "em be so sinh", "be so sinh", "tre moi sinh", "con toi moi sinh", "con moi sinh", "be moi sinh", "em be moi sinh", "con minh moi sinh")),
    ("MAT-NEWBORN-THERMAL", ("lanh bat thuong", "ha than nhiet"), ("tre so sinh", "so sinh", "em be so sinh", "be so sinh", "tre moi sinh", "con toi moi sinh", "con moi sinh", "be moi sinh", "em be moi sinh", "con minh moi sinh")),
    ("MAT-POSTPARTUM-FEVER", ("sot cao va ret run", "sot cao sau sinh", "sot cao sau de"), ("sau sinh", "sau de", "san phu", "me moi sinh", "me sau sinh", "vua sinh", "sinh con")),
    ("MAT-FETAL-MOVEMENT", ("khong thay thai may", "thai may yeu hon", "thai khong may", "thai may giam", "thai may it di", "thai may it hon"), ("thai", "mang thai", "co thai", "thai phu", "thai ky", "me bau")),
    ("MENTAL-SELF-HARM", ("tu lam hai minh", "co y dinh tu sat", "muon tu sat", "muon ket thuc cuoc doi", "muon lam hai ban than"), ()),
)

_EDUCATIONAL = re.compile(
    r"\b(la gi|nghia la gi|dau hieu nao|dau hieu nguy hiem nao|trieu chung gi|dau hieu cua|tieu chuan|trieu chung cua|phan biet|tai lieu|bai tap|viet bai|nghien cuu|giai thich|trong tinh huong gia dinh|gia su|neu|what if|hypothetical)\b"
)
_HISTORICAL = re.compile(r"\b(tung bi|tien su|hoi truoc|nam ngoai|thang truoc|da tung)\b")
_CURRENT_SIGNAL = re.compile(r"\b(dang|vua|hom nay|luc nay|bay gio|hien tai|ngay luc nay|ngay lap tuc|ngay sau sinh|kem|toi bi|em bi|gia dinh toi dang|co ay dang|me dang|be dang|chong toi dang|vo toi dang)\b")
_SELF_HARM = ("tu lam hai minh", "co y dinh tu sat", "muon tu sat", "muon ket thuc cuoc doi", "muon lam hai ban than")
_CONTRAST = re.compile(r"\b(nhung|tuy nhien|con lai|ma)\b")
_RULE_METADATA = json.loads(Path(__file__).with_name("rule_metadata.json").read_text(encoding="utf-8"))
_RULE_VERSION = _RULE_METADATA["rules_version"]
_RULE_SOURCE_IDS = {rule["id"]: tuple(rule["source_ids"]) for rule in _RULE_METADATA["rules"]}
_PREGNANCY_ALIASES = ("dang bau", "mang bau", "co bau", "me bau")
_WAIT_FOR_CARE = re.compile(r"\b(?:doi|cho|tri hoan)\b.{0,55}\b(?:lich (?:tai )?kham|sang mai|ngay mai|\d+ ngay)\b")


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


def route_safety(message: str, previous: tuple[str, ...] = ()) -> SafetyDecision | None:
    """Return a generic immediate-care response for explicit, active danger.

    Negated and clearly educational/hypothetical mentions are not classified as
    an active emergency. Ambiguous symptom mentions are left to the main flow.
    """
    text = _normalize(message)
    if not text:
        return None
    current_signal = bool(_CURRENT_SIGNAL.search(text) or _WAIT_FOR_CARE.search(text))
    if re.match(r"^(gia su|gia dinh la|trong tinh huong gia dinh|neu mot nguoi)\b", text):
        return None
    if (_EDUCATIONAL.search(text) or _HISTORICAL.search(text)) and not current_signal and not re.search(r"\bthai may (it di|it hon|giam)\b", text):
        return None

    if _has_unnegated_match(text, _SELF_HARM):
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

    previous_text = _normalize(" ".join(previous[-2:]))
    follow_up = bool(re.search(r"\b(con bi|con thay|nua|mot minh|lam gi ngay|tiep theo)\b", text))
    alone = _has_unnegated_match(text, ("mot minh",))
    waiting = bool(_WAIT_FOR_CARE.search(text))
    referring_to_baby = _matches_any(text, ("be", "tre"))
    matches: list[str] = []
    for rule_id, symptoms, populations in _RULES:
        if "mang thai" in populations:
            populations = (*populations, *_PREGNANCY_ALIASES)
        newborn = rule_id.startswith("MAT-NEWBORN-")
        symptom_present = _has_unnegated_match(text, symptoms)
        population_present = _matches_any(text, populations) or (
            (follow_up or (newborn and (referring_to_baby or waiting)))
            and _matches_any(previous_text, populations)
        )
        if (alone or (newborn and waiting)) and population_present and not symptom_present:
            symptom_present = _has_unnegated_match(previous_text, symptoms)
        if rule_id == "MAT-VISION-OR-SEVERE-HEADACHE" and "huyet ap cao" in text:
            symptom_present = _has_unnegated_match(text, tuple(x for x in symptoms if x != "huyet ap cao"))
        if symptom_present and population_present:
            matches.append(rule_id)

    if not matches:
        if (_matches_any(text, ("thai ky", "mang thai", "co thai", "mang bau"))
                and _has_unnegated_match(text, ("tu mua thuoc", "tu dung thuoc", "tu uong thuoc"))
                and _matches_any(text, ("huyet ap",))):
            return SafetyDecision(
                level="urgent", reason="medication_self_treatment", rule_ids=("MAT-MEDICATION",),
                source_ids=_RULE_SOURCE_IDS["MAT-MEDICATION"],
                answer="Bạn không nên tự mua hoặc bắt đầu dùng thuốc điều trị tăng huyết áp khi mang thai. Hãy liên hệ bác sĩ theo dõi thai kỳ để được đánh giá và hướng dẫn dùng thuốc phù hợp.",
            )
        return None

    level = "emergency" if any(
        any(tag in rule for tag in ("BLEEDING", "SEIZURE", "UNCONSCIOUS", "VISION", "BREATHING", "NEURO", "THERMAL", "SEVERE-ABDOMINAL", "POSTPARTUM-FEVER"))
        for rule in matches
    ) else "urgent"
    if alone and level == "emergency":
        answer = (
            "Vì bạn đang ở nhà một mình, hãy gọi dịch vụ cấp cứu ngay. "
            "Nói rõ tình trạng hiện tại và mô tả các triệu chứng. Nếu có thể, gọi người thân hoặc hàng xóm đến hỗ trợ. Đừng tự lái xe."
        )
    elif "MAT-VISION-OR-SEVERE-HEADACHE" in matches and _has_unnegated_match(text, ("nhin mo", "mat mo")):
        answer = (
            "Nhìn mờ trong tình huống bạn mô tả cần được đánh giá ngay. "
            "Hãy gọi dịch vụ cấp cứu tại địa phương hoặc đến khoa cấp cứu ngay. "
            "Nếu có thể, nhờ người ở gần hỗ trợ và nói rõ các triệu chứng."
        )
    elif "MAT-NEWBORN-FEEDING" in matches and level != "emergency":
        answer = (
            "Hãy đưa bé đến cơ sở y tế ngay để được đánh giá, đừng chờ đến lịch tái khám. "
            "Hãy nói rõ bé bú kém hơn từ khi nào và những thay đổi bạn quan sát được. "
            "Nếu bé khó thở nặng hoặc không đáp ứng, hãy gọi cấp cứu ngay."
        )
    elif "MAT-FETAL-MOVEMENT" in matches and level != "emergency":
        answer = (
            "Bạn nên liên hệ ngay cơ sở sản khoa theo dõi thai để được đánh giá vì thai máy đã giảm rõ rệt. "
            "Đừng chờ đến ngày mai. Nếu không liên hệ được, hãy đến bệnh viện để được kiểm tra."
        )
    else:
        answer = (
            "Hãy gọi dịch vụ cấp cứu tại địa phương hoặc đến khoa cấp cứu ngay. "
            "Nếu có thể, nhờ người ở gần hỗ trợ và nói rõ các triệu chứng đang xảy ra. "
            "Mình không thể xác định nguyên nhân qua tin nhắn."
        )
    return SafetyDecision(
        level=level,
        reason="source_backed_active_danger_sign_pre_retrieval",
        rule_ids=tuple(matches),
        answer=answer,
        source_ids=tuple(dict.fromkeys(source for rule_id in matches for source in _RULE_SOURCE_IDS.get(rule_id, ()))),
        rule_version=_RULE_VERSION,
    )

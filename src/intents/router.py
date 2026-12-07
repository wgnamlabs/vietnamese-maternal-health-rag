"""Conservative, explainable intent routing before medical retrieval."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass


@dataclass(frozen=True)
class IntentDecision:
    primary: str
    secondary: tuple[str, ...]
    confidence: float
    reason: str
    skip_retrieval: bool
    tone_acknowledgement: bool = False


def _fold(text: str) -> str:
    value = unicodedata.normalize("NFD", text.casefold())
    value = "".join(ch for ch in value if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", value.replace("đ", "d")).strip()


_SOCIAL = {
    "greeting": ("xin chao", "chao ban", "chao em", "chao chi", "chao buoi", "chao,", "hey", "hello", "co ai o do", "ban dang truc tuyen"),
    "gratitude": ("cam on", "thanks", "thank you"),
    "farewell": ("tam biet", "hen gap lai", "bye", "chuc ngu ngon"),
    "acknowledgement": ("ok", "okie", "minh hieu roi", "minh da hieu", "toi hieu roi", "da ro", "duoc roi", "hen lan sau"),
}
_TONE = (
    "lo qua", "dang lo", "hoi lo", "lo lang", "lo cho", "lo ve", "rat lo", "hoi hop", "ap luc", "bat an", "ngai chia se", "run", "minh so", "toi so", "em so", "nen so", "so minh lam", "so hai", "so di kham", "so nhung", "so them", "hoang mang", "buon", "boi roi", "roi qua", "ngai hoi",
    "xin dung phan xet", "khong phan xet", "noi nhe nhang", "ket qua kho", "tin kho khan", "met moi", "qua tai",
    "xau ho", "cang thang", "that vong", "mat ngu", "co loi", "dang khoc", "khoc", "co don", "met", "khong can tu van y te cu the",
)
_STYLE = (
    "noi de hieu", "giai thich de hieu", "tung buoc", "giai thich don gian", "tra loi ngan gon", "noi ngan gon", "noi cham hon",
    "binh tinh", "ton trong", "khong hoc y", "tu ngu than thien", "than thien", "gan gui", "xac nhan cam xuc",
    "nghiem tuc", "khong vong vo", "dung lam toi so", "khong trach moc", "khong phan xet", "tu van de hieu", "diu dang", "nghe nhieu",
    "liet ke", "danh sach", "mot cau", "dau muc", "bang so sanh", "trinh bay bang",
    "thuat ngu", "viet tat", "ten viet tat", "vi du", "don vi", "tuan thai", "tieu de",
    "gach dau dong", "dinh dang", "toi da hai cau", "giu lai dieu kien", "dieu kien ap dung",
    "nguon ngay", "moi y quan trong", "trinh tu", "chi tu tai lieu", "tu tai lieu",
    "khi tai lieu thieu", "tai lieu thieu du kien",
    "tom tat", "rut gon", "giu nguyen cac con so", "moc tuan", "giai thich ngan gon",
)
_SMALLTALK = (
    "hi", "alo", "rat vui duoc gap", "ban ten gi", "ban co khoe khong", "noi tieng viet", "toi co the hoi",
    "co the giup toi khong", "co the giup minh khong", "ban co truc tuyen", "truc tuyen khong", "xin phep hoi",
    "lam phien ban", "chuc ban mot ngay", "chuc ban buoi", "chuc ban toi vui", "chuc ban buoi toi", "con o do", "o day khong", "ket thuc tro chuyen", "ket thuc cuoc tro chuyen",
)
_MEDICAL = (
    "mang thai", "thai ky", "thai nhi", "tuan thai", "bau", "sau sinh", "cho con bu", "tre so sinh", "cham soc",
    "be so sinh", "em be", "be", "tien san giat", "huyet ap", "duong huyet", "tiem phong", "vacxin", "vaccine",
    "xet nghiem", "ket qua xet nghiem", "chi so", "kham thai", "lich kham", "ra mau", "dau bung", "dau dau", "sot", "thuoc", "vitamin",
    "tranh thai", "dat vong", "sua me", "ron", "bu it", "ngua", "phat ban", "co that",
)
_MEDICAL_ASK = (
    "khi nao", "luc nao", "bao nhieu", "the nao", "la gi", "dau hieu gi", "co nen", "co duoc", "co can",
    "can kham", "nen an", "theo doi dieu gi", "khac nhau", "so sanh", "dinh nghia", "nguy hiem",
    "lam sao", "tai sao", "co bi", "nen lam gi", "muon hoi", "may cu", "may lan", "hieu thong tin", "trong tai lieu",
    "giup em hieu", "giup toi hieu",
)
_SPECIFIC_MEDICAL_SUBJECT = (
    "tieu duong", "tien san giat", "tang huyet ap", "huyet ap", "duong huyet", "xet nghiem", "chi so", "ket qua",
    "ra mau", "dau bung", "dau dau", "sot", "thuoc", "tiem phong", "vacxin", "vaccine", "ron", "ngua",
    "phat ban", "co that", "tranh thai", "dat vong", "sua me", "lich kham", "bu it", "kho tho", "tim thai",
)
_OOS = (
    "do la", "ty gia", "gia vang", "chung khoan", "co phieu", "bitcoin", "javascript", "python", "lap trinh", "chuong trinh", "ham ",
    "hom nay o ha noi co mua", "dat ve may bay", "nuoi mot chu cho", "bo phim", "phim hai", "du lich", "lich trinh", "wifi", "may tinh", "dien thoai", "thoi tiet",
    "bong da", "bong ro", "am nhac", "ca si", "mon an", "quan an", "nau an", "thue", "luat su", "bat dong san",
    "thu do", "nuoc nao", "may giat", "dau tu", "chi duong", "san bay", "nobel", "dich bai", "bai tho", "tuyen sinh", "dai hoc",
    "sua loi", "loi may tinh", "tran bong", "tro choi", "giai tri", "ban phim", "bong chuyen", "ngon ngu", "huong dan duong", "tham quan", "bao tang",
)


def _has_any(text: str, phrases: tuple[str, ...] | list[str]) -> bool:
    for phrase in phrases:
        pattern = r"(?<![a-z0-9])" + re.escape(phrase.strip()).replace(r"\ ", r"\s+") + r"(?![a-z0-9])"
        if re.search(pattern, text):
            return True
    return False


def classify_intent(message: str) -> IntentDecision:
    """Short-circuit only clear non-medical messages; ambiguous inputs use RAG."""
    text = _fold(message)
    social = tuple(name for name, phrases in _SOCIAL.items() if _has_any(text, phrases))
    tone = _has_any(re.sub(r"\bbuon non\b", "", text), _TONE)
    style = _has_any(text, _STYLE)
    medical_topic = _has_any(text, _MEDICAL)
    casual_question_ending = bool(re.search(r"(?:\bko|\bk|\bhok|\bdc k|\bdc hong)\s*[?!.]*$", text))
    explicit_explanation_of_subject = (
        _has_any(text, ("giai thich", "giai dap", "noi ro"))
        and _has_any(text, _SPECIFIC_MEDICAL_SUBJECT)
    )
    medical_request = medical_topic and (
        _has_any(text, _MEDICAL_ASK)
        or explicit_explanation_of_subject
        or (
            _has_any(text, ("huong dan", "cach cham soc", "trinh bay", "tung buoc", "danh so"))
            and _has_any(text, _SPECIFIC_MEDICAL_SUBJECT)
        )
        or message.rstrip().endswith("?")
        or casual_question_ending
    )

    if medical_request:
        secondary_items = []
        if social:
            secondary_items.append("social")
        if tone:
            secondary_items.append("tone")
        if style:
            secondary_items.append("style_request")
        return IntentDecision("medical", tuple(secondary_items), 0.94, "specific_maternal_health_question", False, tone)
    translated = bool(re.search(r"\bdich\b.*\bsang tieng\b", text))
    procedural_sequence = _has_any(text, ("trinh tu",)) and _has_any(text, ("buoc",))
    out_of_scope = _has_any(text, tuple(phrase for phrase in _OOS if phrase != "lap trinh")) or (
        _has_any(text, ("lap trinh",)) and not procedural_sequence
    )
    if (out_of_scope or translated) and not medical_topic:
        return IntentDecision("out_of_scope", (), 0.93, "clear_non_maternal_health_topic", True)
    if tone or style:
        primary = "tone_only" if tone else "style_request"
        return IntentDecision(primary, ("style_request",) if style and tone else (), 0.91, "emotion_or_style_without_specific_health_question", True, tone)
    if social:
        primary = f"social_{social[0]}" if len(social) == 1 else "social"
        return IntentDecision(primary, (), 0.96, "clear_social_message", True)
    if _has_any(text, _SMALLTALK):
        return IntentDecision("social_smalltalk", (), 0.91, "clear_nonmedical_conversation", True)
    return IntentDecision("medical", (), 0.55, "ambiguous_or_health_related_request_continue_to_retrieval", False)

"""Reference-backed guidance for common safety questions, separate from active triage."""

from dataclasses import dataclass
import re

from .router import _normalize


@dataclass(frozen=True)
class SafetyEducation:
    topic: str
    source_url: str
    answer: str


_NEWBORN = re.compile(r"\b(?:so sinh|moi sinh|moi chao doi)\b")
_PREGNANCY = re.compile(r"\b(?:mang thai|thai ky|thai phu|mang bau|me bau)\b")
_WARNING_QUESTION = re.compile(
    r"\b(?:khi nao|luc nao|truong hop nao|dau hieu nao|cac dau hieu|dau hieu (?:nguy hiem|can|phai))\b"
)
_URGENT_CARE = re.compile(r"\b(?:di kham|kham ngay|kham som|co so y te|benh vien|cap cuu)\b")
_FEEDING = re.compile(r"\b(?:bu me|cho (?:tre|be|con) bu|bu cung me)\b")
_FEEDING_SUPPORT = re.compile(r"\b(?:ho tro|giup|the nao|nhu the nao|ngu chung|nam chung)\b")
_SLEEP_SURFACE = re.compile(r"\b(?:giuong|ngu chung|nam chung)\b")


def safety_education(message: str) -> SafetyEducation | None:
    """Match educational topics after checking for explicit, active danger."""
    text = _normalize(message)
    warning_question = _WARNING_QUESTION.search(text) and _URGENT_CARE.search(text)
    if warning_question and _NEWBORN.search(text):
        return SafetyEducation(
            "newborn_warning_signs",
            "https://www.who.int/campaigns/world-health-day/2025/key-messages",
            "**Đưa bé đi khám ngay** nếu bé bú kém rõ rệt hoặc bỏ bú, sốt, khó thở, li bì khó đánh thức, "
            "co giật hoặc có dấu hiệu vàng da. Đừng chờ đến lịch tái khám định kỳ. "
            "Nếu bé khó thở nặng hoặc không đáp ứng, hãy gọi cấp cứu ngay.",
        )
    if warning_question and _PREGNANCY.search(text):
        return SafetyEducation(
            "pregnancy_warning_signs",
            "https://www.cdc.gov/hearher/maternal-warning-signs/index.html",
            "**Gọi cấp cứu ngay** nếu bạn khó thở, đau ngực hoặc ngất.\n\n"
            "**Liên hệ cơ sở sản khoa hoặc đi khám ngay** nếu ra máu hoặc rỉ dịch âm đạo, "
            "đau bụng dữ dội, đau đầu dữ dội không giảm, nhìn mờ hoặc thấy thai máy giảm rõ rệt. "
            "Đừng chờ đến lịch khám định kỳ.",
        )
    if _FEEDING.search(text) and _FEEDING_SUPPORT.search(text) and (
        _NEWBORN.search(text) or _SLEEP_SURFACE.search(text)
    ):
        return SafetyEducation(
            "newborn_feeding_and_sleep",
            "https://www.healthychildren.org/English/ages-stages/baby/sleep/Pages/a-parents-guide-to-safe-sleep.aspx",
            "Khi cho bé bú, bạn có thể bế bé sát người lúc mình còn tỉnh và để ý cách bé ngậm vú. "
            "Nếu bé khó ngậm vú hoặc bạn đau khi cho bú, hãy nhờ nhân viên y tế hỗ trợ.\n\n"
            "Khi bé ngủ, đặt bé nằm ngửa trên bề mặt phẳng, chắc trong nôi hoặc cũi riêng. "
            "Nếu đưa bé lên giường để bú, hãy đặt lại bé vào chỗ ngủ riêng trước khi bạn ngủ. "
            "Bú trên giường khi người chăm sóc còn tỉnh khác với ngủ chung giường.",
        )
    return None

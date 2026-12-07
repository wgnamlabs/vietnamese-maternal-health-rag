"""Find pregnancy age in firsthand statements within a conversation."""
import re

from generation.public_boundary import fold

WEEK = re.compile(r"\b(\d{1,2})\s*(?:tuần|tuan|w)\b", re.I)
SELF_REPORTED = re.compile(
    r"\b(?:toi|minh|em)\s+(?:dang\s+)?(?:mang thai|co thai|bau)\s+(\d{1,2})\s*(?:tuan|w)\b"
)

def reported_week(message: str) -> str | None:
    text = fold(message)
    for match in reversed(list(SELF_REPORTED.finditer(text))):
        clause = re.split(r"[,.;!?]", text[:match.start()])[-1]
        if re.search(r"\b(?:khong phai|gia su|vi du|neu)\b", clause):
            continue
        if 1 <= int(match[1]) <= 45:
            return str(int(match[1]))
    return None

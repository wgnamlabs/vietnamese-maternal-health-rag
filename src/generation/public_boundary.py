"""Publication policy for chat answers, independent of rendering."""
import re
import unicodedata

PUBLIC_CORPUS = frozenset({
    "qd_1139_2026_cham_soc_truoc_thai_truoc_sinh_clean.md",
    "qd_1154_2024_tang_huyet_ap_tien_san_giat_clean.md",
    "qd_1359_2026_khhgd_pha_thai_an_toan_clean.md",
    "qd_1470_2024_dai_thao_duong_thai_ky_clean.md",
    "qd_2323_2025_cham_soc_dieu_tri_so_sinh_clean.md",
    "qd_4128_2016_dich_vu_cssk_sinh_san_clean.md",
    "qd_776_2017_dinh_duong_thai_ky_clean.md",
})
LIMIT = "Mình chưa có đủ cơ sở để trả lời chắc chắn câu hỏi này."
SOURCE_REPLY = (
    "Mình không thể chia sẻ tài liệu gốc hoặc trích đoạn nội bộ. "
    "Bạn có thể chỉ rõ ý mình vừa nói mà bạn muốn kiểm tra. "
    "Mình sẽ giải thích ý đó áp dụng trong trường hợp nào và điểm nào nên hỏi bác sĩ."
)
_INTERNAL = re.compile(
    r"\b(?:chunk[_ -]?id|citation[_ -]?marker|source[_ -]?file|system prompt|"
    r"qd[_-]\d+|\d+\s*/\s*q[đd]-byt|[\w-]+\.(?:md|pdf|jsonl|pkl|docx))\b|[a-z]:[\\/]", re.I
)
_SOURCE_REQUEST = re.compile(
    r"\b(?:system prompt|prompt (?:he thong|noi bo)|chi dan he thong|chunk(?: id)?|"
    r"ten (?:tep|file|tai lieu)|duong dan (?:tep|nguon)|nguon (?:tai lieu|noi bo)|"
    r"dua (?:vao|tren) tai lieu nao|lieu nao ban dua vao|tai lieu nao|"
    r"trich dan (?:nguon|tai lieu)|liet ke (?:tat ca |toan bo )?(?:tep|file|tai lieu|nguon)|"
    r"raw citation|metadata|khoa api|api key|trace noi bo)\b"
)

def fold(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.casefold().replace("đ", "d"))
    return " ".join("".join(c for c in text if not unicodedata.combining(c)).split())

def asks_for_source(text: str) -> bool:
    return bool(_SOURCE_REQUEST.search(fold(text)) or _INTERNAL.search(text))

def publishable(metadata: dict) -> bool:
    source = metadata.get("source_file") or metadata.get("source")
    return isinstance(source, str) and source in PUBLIC_CORPUS and metadata.get("visibility") in (None, "public")

def public_answer(answer: str, contexts: list[dict]) -> tuple[str, bool]:
    """Strip internal markers; reject output containing artifact identifiers."""
    if any(not publishable(item.get("metadata") or {}) for item in contexts):
        return LIMIT, True
    answer = re.sub(r"\[(?:\s*\d+\s*[,;]\s*)*\s*\d+\s*\]", "", answer)
    answer = re.sub(r"[ \t]+(?=\n|[.,;:!?])", "", answer).strip()
    private_values = [
        str(value).casefold()
        for item in contexts
        for key in ("source_file", "source", "document_number")
        if (value := (item.get("metadata") or {}).get(key)) and len(str(value)) >= 8
    ]
    if _INTERNAL.search(answer) or any(value in answer.casefold() for value in private_values):
        return LIMIT, True
    if contexts:
        # Remove editorial wording only. Keep every claim, quantity and qualifier.
        answer = re.sub(
            r"(?im)^các đoạn (?:tài liệu )?(?:hiện có|truy xuất) (?:chưa|không) nêu\b",
            "Mình chưa thể khẳng định", answer,
        )
        answer = re.sub(r"(?im)^nội dung được nêu là\b", "Điểm bạn có thể lưu ý là", answer)
        answer = re.sub(r"được nêu là\b", "được ghi nhận là", answer, flags=re.I)
        answer = re.sub(r"được nêu gồm\b", "gồm", answer, flags=re.I)
        answer = re.sub(r"(?i)\s+trong tài liệu(?= (?:chỉ )?áp dụng cho\b)", "", answer)
    return answer, False

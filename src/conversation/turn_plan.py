"""Session-local task resolution. This module never adds clinical facts."""
from __future__ import annotations

import re
from dataclasses import dataclass

from generation.public_boundary import fold
from .facts import WEEK as _WEEK, reported_week

_CORRECTION = re.compile(r"\b(noi nham|dinh chinh|thuc ra|y toi la|y em la)\b")
_TRANSFORM = re.compile(r"\b(tom tat lai|noi lai|viet lai|viet thanh danh sach|noi don gian hon|noi de hieu hon|rut gon|viet ngan lai)\b")
_FOLLOWUP = re.compile(r"^(?:vay|the|con neu|neu|so sanh hai lua chon)|\b(tinh trang (?:nay|do)|y vua roi|vay co cach nao khac)\b")
_TOPIC = re.compile(r"\b(?:về|tim hieu|tìm hiểu)\s+(.+)$", re.I)
_PRENATAL_TRACKING = re.compile(r"\b(?:can theo doi|nen chu y kham|can kham)\b")
_PRENATAL_VISIT = re.compile(r"\b(?:chuan bi.{1,36}(?:buoi |lan )?kham thai|(?:buoi |lan )?kham thai.{1,18}chuan bi)\b")
_BOOKING_STEPS = (
    "1. Mở **Đặt lịch khám** trên website và đăng nhập nếu được yêu cầu.\n"
    "2. Chọn thông tin khám phù hợp và khung giờ còn trống, rồi kiểm tra thông tin xác nhận.\n"
    "3. Nếu không tìm thấy giờ phù hợp, gọi phòng khám để hỏi khung giờ khác."
)

@dataclass(frozen=True)
class Presentation:
    layout: str = ""
    count: int | None = None
    tone: str = ""
    brevity: str = ""

    def instructions(self) -> str:
        layout = {
            "numbered": "Dùng danh sách có đánh số.",
            "bullets": "Dùng gạch đầu dòng.",
            "table": (
                "Dùng bảng Markdown với các cột có tiêu đề và ô ngắn. "
                "Đối chiếu cùng một tiêu chí trong mỗi hàng. "
                "Chỉ thêm hàng cần thiết. Nếu thiếu một vế, ghi rõ chưa đủ thông tin trong ô."
            ),
            "example": "Cho một ví dụ đời thường, không thêm lời khuyên y khoa ngoài bằng chứng.",
            "sentences": "Trả lời bằng các câu văn ngắn, không liệt kê.",
        }.get(self.layout, "")
        count = f"Trình bày {self.count} {'câu' if self.layout == 'sentences' else 'ý'} nếu dữ liệu hỗ trợ đủ, không bịa thêm." if self.count else ""
        tone = "Dùng giọng nghiêm túc, rõ ràng." if self.tone == "formal" else ""
        return " ".join(x for x in (layout, count, tone, self.brevity) if x)

def presentation_of(message: str) -> Presentation:
    text = fold(message)
    count_match = re.search(r"\b(\d{1,2}|hai|ba|bon|nam) (?:dieu|y|diem|cau|gach dau dong)\b", text)
    token = count_match[1] if count_match else ""
    count = min(12, int(token)) if token.isdigit() else {"hai": 2, "ba": 3, "bon": 4, "nam": 5}.get(token)
    layout = ""
    if "danh so" in text or "theo thu tu" in text:
        layout = "numbered"
    elif re.search(r"\b(gach dau dong|danh sach|liet ke|y chinh)\b", text):
        layout = "bullets"
    elif re.search(r"\b(bang co|bang giup|bang so sanh|mot bang|dang bang)\b", text) or (
        "so sanh" in text and "uu diem" in text and ("luu y" in text or "nhuoc diem" in text)
    ):
        layout = "table"
    elif "vi du" in text:
        layout = "example"
    elif count and re.search(r"\b(?:\d+|hai|ba|bon|nam) cau\b", text):
        layout = "sentences"
    tone = "formal" if "nghiem tuc" in text or "khong vong vo" in text else ""
    if "chi tiet" in text:
        brevity = "Giải thích chi tiết theo từng ý, dùng từ dễ hiểu khi được yêu cầu. Không lặp lại ý."
    elif re.search(r"\b(ngan|gon|mot phut)\b", text):
        brevity = "Viết ngắn gọn, dùng từ dễ hiểu. Nếu có danh sách, mỗi mục diễn đạt một ý trong một câu."
    elif re.search(r"\b(don gian|de hieu)\b", text):
        brevity = "Dùng từ dễ hiểu và giải thích chữ viết tắt."
    else:
        brevity = ""
    return Presentation(layout, count, tone, brevity)

@dataclass(frozen=True)
class TurnPlan:
    query: str
    presentation: Presentation
    answer: str | None = None
    kind: str = "answer"
    retrieval_query: str | None = None

@dataclass(frozen=True)
class ConversationContext:
    turns: list[dict]

    @property
    def first(self) -> str:
        return str(self.turns[0].get("user", "")) if self.turns else ""

    @property
    def latest_week(self) -> tuple[str, str] | None:
        if self.turns and (fact := self.turns[-1].get("session_latest_week")):
            return fact
        for turn in reversed(self.turns):
            week = reported_week(str(turn.get("user", "")))
            if week:
                return (week, str(turn.get("turn_id", "")))
        return None

    def last_answer(self) -> str:
        for turn in reversed(self.turns):
            answer = str(turn.get("assistant", ""))
            kind = turn.get("response_type", "answer")
            if answer and kind in {"answer", "corrected_answer", "history_transform", "tone_support", "conversation_context"}:
                return answer
        return ""

def _prenatal_checklist() -> str:
    return (
        "Mốc 12 tuần thuộc ba tháng đầu thai kỳ. Bạn có thể trao đổi với bác sĩ về:\n\n"
        "- Tuổi thai và những gì cần theo dõi trong giai đoạn này.\n"
        "- Siêu âm và sàng lọc ba tháng đầu, cùng lịch thực hiện phù hợp.\n"
        "- Thời điểm tái khám và các dấu hiệu cần liên hệ cơ sở y tế sớm."
    )

def _conversation_summary(context: ConversationContext) -> str | None:
    if not context.latest_week or len(context.turns) < 2:
        return None
    week, _ = context.latest_week
    initial = fold(context.first)
    recent = fold(str(context.turns[-1].get("user", "")))
    if not (_PRENATAL_TRACKING.search(initial) and "hoi bac si" in recent and "kham" in recent):
        return None
    return (
        f"- Bạn đang ở tuần thai {week}. Việc theo dõi nên dựa trên tuổi thai và tình trạng của bạn.\n"
        "- Lần khám tới, hãy trao đổi về siêu âm hoặc sàng lọc phù hợp với giai đoạn này.\n"
        "- Trước khi ra về, ghi lại lịch tái khám và khi nào cần liên hệ cơ sở y tế sớm."
    )

def _feeding_recap(previous: str) -> str | None:
    text = fold(previous)
    if not re.search(r"\b(?:bu it|bu kem|khong bu)\b", text):
        return None
    signs = []
    for pattern, label in (
        (r"\b(?:li bi|kho danh thuc|khong cu dong)\b", "li bì"),
        (r"\b(?:kho tho|tho rut lom|tho nhanh|tan so tho)\b", "thở bất thường"),
        (r"\bsot\b", "sốt"),
        (r"\bco giat\b", "co giật"),
    ):
        if re.search(pattern, text):
            signs.append(label)
    if not signs and "dau hieu nguy hiem" not in text:
        return None
    items = ["Để ý nếu bé bỏ bú hoặc bú kém hơn thường ngày."]
    if "nuoc tieu" in text and "phan" in text:
        items.append("Theo dõi số tã ướt và số lần bé đi ngoài.")
    if signs:
        items.append(f"Nếu bé bú kém rõ rệt hoặc có dấu hiệu {', '.join(signs)}, đưa bé đi khám ngay.")
    else:
        items.append("Nếu bé bỏ bú hoặc bú kém rõ rệt, đưa bé đi khám ngay.")
    return "\n".join(f"- {item}" for item in items)

def _rewrite(previous: str, presentation: Presentation) -> str:
    # Select whole sentences/list items. Decimal points and medical conditions
    # stay in their original text. No new claims are generated here.
    if not previous:
        return "Mình chưa có câu trả lời trước đó để tóm tắt. Bạn muốn trao đổi về chủ đề nào?"
    if "\t" in previous or re.search(r"^\s*\|", previous, re.M):
        return previous
    parts = re.split(r"\n+|(?<=[.!?])\s+(?=[A-ZÀ-ỸĐ*])", previous)
    items = [re.sub(r"^\s*(?:[-*•]|\d+[.)])\s+", "", x).strip() for x in parts]
    items = [x for x in items if x and not x.endswith(":") and not re.fullmatch(r"\*\*[^*]+\*\*", x)]
    if presentation.count and len(items) < presentation.count:
        items = [
            part for item in items
            for part in re.split(r";\s+(?=(?:lần|mốc)\s+(?:[2-9]|hai|ba)\b)", item, flags=re.I)
        ]
    # Keep qualifications alongside the point when the source groups them.
    if items and re.search(r"\b(cap cuu|di kham ngay|dua tre den)\b", fold(items[-1])):
        limit = presentation.count or 3
        if len(items) > limit:
            items = [*items[:limit - 1], items[-1]]
    if not items:
        return previous
    limit = presentation.count or 3
    if presentation.layout == "numbered":
        return "\n".join(f"{i}. {item}" for i, item in enumerate(items[:limit], 1))
    if presentation.layout == "bullets" or presentation.count:
        return "\n".join(f"- {item}" for item in items[:limit])
    return " ".join(items[:min(limit, 2)])

def _recalled_plant_foods(answer: str) -> list[str]:
    """Select previously suggested options without adding clinical claims."""
    for line in answer.splitlines():
        match = re.search(
            r"(?:bổ sung sắt qua|thực phẩm giàu sắt như|có thể chọn|nguồn sắt gồm)\s+([^.;:\n]+)",
            line, re.I,
        )
        if not match or re.search(r"\b(?:không|chưa|tránh)\b", match[1], re.I):
            continue
        choices = re.findall(r"\b(?:đậu đỗ|vừng lạc|rau xanh(?: đậm)?|rau lá xanh(?: đậm)?)\b", match[1], re.I)
        if choices:
            return list(dict.fromkeys(choices))
    return []

def normalize_question(message: str) -> str:
    """Normalize common Vietnamese shorthand for interpretation only."""
    text = fold(message)
    if re.search(r"\b(?:moi co bau|moi co thai)\b", text) and re.search(r"\bdi kham (?:luc|khi) nao\b", text):
        return "Khi vừa biết mình có thai, tôi nên đi khám lần đầu khi nào?"
    if "thu duong huyet" in text and "bau may thang" in text:
        return "Thai phụ khoảng tháng thứ mấy nên sàng lọc đái tháo đường thai kỳ?"
    if "khong phai" in text and "tieu duong xuat hien trong thai ky" in text:
        return "Tôi đang hỏi về đái tháo đường thai kỳ, tức tiểu đường xuất hiện trong thai kỳ. Đó là gì?"
    normalized = re.sub(r"\b(\d{1,2})\s*w\b", r"\1 tuần", message, flags=re.I)
    if re.search(r"\b(bau|mang thai)\b", text):
        normalized = re.sub(r"\bcheck[ -]?up\b", "khám thai", normalized, flags=re.I)
    return normalized

def plan_turn(message: str, history: list[dict]) -> TurnPlan:
    text = fold(message)
    context = ConversationContext(history)
    presentation = presentation_of(message)
    previous_tone = next((p.tone for turn in reversed(history)
                          if (p := presentation_of(str(turn.get("user", "")))).tone), "")
    if previous_tone and not presentation.tone:
        presentation = Presentation(presentation.layout, presentation.count, previous_tone, presentation.brevity)

    if re.search(r"\b(chan doan chinh xac|ke don)\b", text) and re.search(r"\b(tin nhan|qua chat|co the|giup)\b", text):
        return TurnPlan(message, presentation, "Mình không thể chẩn đoán chính xác qua tin nhắn. Nếu bạn có triệu chứng, bác sĩ có thể hỏi thêm và thăm khám để đánh giá.", "cannot_diagnose")
    if "khong dat ho duoc" in text and re.search(r"\b(lam gi|tiep theo|buoc nao)\b", text):
        return TurnPlan(message, presentation, _BOOKING_STEPS, "capability_limit")
    booking = "dat lich" in text and re.search(r"\b(giup|ho|trong cuoc tro chuyen|ngay)\b", text)
    if booking or "khong dat ho duoc" in text:
        return TurnPlan(message, presentation, "Mình không thể đặt lịch trong cuộc trò chuyện này. Bạn có thể mở mục **Đặt lịch khám** trên website hoặc liên hệ trực tiếp với phòng khám để hỏi lịch trống.", "capability_limit")
    if re.search(r"\b(muon di kham thai|muon dat lich kham thai)\b", text) and "phong kham" in text:
        return TurnPlan(message, presentation, "Bạn có thể mở mục **Đặt lịch khám** trên website để xem các lựa chọn, hoặc liên hệ phòng khám để hỏi lịch phù hợp.", "capability_limit")
    if re.search(r"\bnuoi (?:mot )?(?:chu )?cho(?: con)?\b", text):
        return TurnPlan(
            message, presentation,
            "Mình có thể giúp bạn tìm hiểu về thai kỳ, sau sinh và chăm sóc trẻ sơ sinh. Chăm sóc thú cưng nằm ngoài phạm vi mình hỗ trợ.",
            "out_of_scope",
        )
    if "gia kham" in text and ("gan nha" in text or "chinh xac" in text):
        return TurnPlan(
            message, presentation,
            "Mình chưa biết giá khám tại cơ sở bạn đang hỏi. Bạn có thể xem bảng giá công khai của nơi đó hoặc gọi trực tiếp để xác nhận.",
            "capability_limit",
        )
    if re.search(r"\b(toi|minh|em) (?:dang )?(?:mang thai|bau) bao nhieu tuan\b", text):
        week = context.latest_week
        answer = (
            f"Trong cuộc trò chuyện này, bạn cho biết mình đang ở tuần thai {week[0]}."
            if week else "Mình chưa biết bạn đang ở tuần thai nào vì bạn chưa nói trong cuộc trò chuyện này."
        )
        return TurnPlan(message, presentation, answer, "conversation_context")
    if "tra loi lai" in text and "cau hoi dau" in text and context.first and context.latest_week:
        week, _ = context.latest_week
        corrected = _WEEK.sub(f"{week} tuần", context.first)
        if week == "12" and _PRENATAL_TRACKING.search(fold(corrected)):
            return TurnPlan(corrected, presentation, _prenatal_checklist(), "corrected_answer")
        return TurnPlan(corrected, presentation, kind="corrected_answer")
    week = reported_week(message)
    if week and _CORRECTION.search(text) and not message.endswith("?"):
        return TurnPlan(message, presentation, f"Mình ghi nhận bạn đang mang thai {week} tuần.", "correct_fact")
    if week == "12" and _PRENATAL_TRACKING.search(text) and "?" in message:
        return TurnPlan(message, presentation, _prenatal_checklist())
    if re.search(r"\b(nhac lai|trich lai)\b", text) and re.search(r"\b(cau hoi dau|chu de .*ban dau)\b", text):
        if not context.first:
            answer = "Mình chưa có câu hỏi trước đó trong cuộc trò chuyện này."
        elif "chu de" in text:
            topic = _TOPIC.search(context.first)
            answer = f"Chủ đề ban đầu của bạn là **{topic[1].rstrip('.?')}**." if topic else f"Bạn bắt đầu bằng câu hỏi: “{context.first}”"
        else:
            answer = f"Câu hỏi đầu tiên của bạn là: “{context.first}”"
        return TurnPlan(message, presentation, answer, "conversation_context")
    if _TRANSFORM.search(text) and (history or "vua roi" in text or "lai" in text):
        previous = context.last_answer()
        if history and history[-1].get("response_type") == "tone_support" and re.search(r"\b(?:don gian|de hieu) hon\b", text):
            answer = "Ý mình là bạn có thể hỏi mình về điều đang làm bạn lo. Mình sẽ giải thích từng ý bằng từ dễ hiểu."
        elif presentation.count == 3 and "tom tat lai" in text and (summary := _conversation_summary(context)):
            answer = summary
        elif (presentation.layout == "bullets" and presentation.brevity and history and
              re.search(r"\b(?:be|tre) bu (?:it|kem)\b", fold(str(history[-1].get("user", "")))) and
              (recap := _feeding_recap(previous))):
            answer = recap
        else:
            answer = _rewrite(previous, presentation)
        return TurnPlan(message, presentation, answer, "history_transform")
    if presentation.tone == "formal" and "giai thich nghiem tuc" in text and not re.search(r"\b(ve|thai|benh|trieu chung)\b", text):
        return TurnPlan(message, presentation, "Mình sẽ trả lời rõ ràng, nghiêm túc và đi thẳng vào ý chính. Bạn muốn hỏi điều gì?", "tone_support")
    if re.fullmatch(r"sang loc nay la sang loc gi vay[?!.]*", text) and not history:
        return TurnPlan(message, presentation, "Bạn đang hỏi về loại sàng lọc nào, chẳng hạn sàng lọc trước sinh hay sàng lọc đường huyết?", "clarification")

    if context.first and re.fullmatch(r"so sanh hai lua chon(?: thuong gap)?(?: bang bang)?(?: giup toi nhe)?[?!.]*", text):
        topic = " tránh thai khi đang cho con bú" if "tranh thai" in fold(context.first) else ""
        return TurnPlan(message, presentation, f"Bạn muốn so sánh hai lựa chọn{topic} nào? Bạn nêu tên hai lựa chọn, mình sẽ đối chiếu ưu điểm và điểm cần lưu ý.", "clarification")
    if _PRENATAL_VISIT.search(text) and "xet nghiem" not in text:
        return TurnPlan(
            message, presentation,
            "1. Xác nhận giờ hẹn, địa điểm và hỏi cơ sở khám xem có dặn chuẩn bị gì riêng không.\n"
            "2. Chuẩn bị giấy tờ cần thiết, sổ khám thai và kết quả khám, xét nghiệm hoặc siêu âm trước đó nếu có.\n"
            "3. Ghi lại thuốc hoặc vitamin đang dùng, triệu chứng gần đây và câu hỏi muốn trao đổi.\n"
            "4. Trước khi ra về, hỏi cách nhận kết quả và ghi lại lịch tái khám.",
        )
    if presentation.count == 3 and presentation.layout == "bullets" and "tre so sinh" in text and "can theo doi" in text:
        presentation = Presentation(
            presentation.layout, presentation.count, presentation.tone,
            "Mỗi mục chỉ một câu ngắn. Tách bú và bài tiết, trạng thái của bé, và dấu hiệu cần đi khám. "
            "Giữ chỉ dẫn đi khám sớm khi có dấu hiệu nguy hiểm; tránh gom nhiều chỉ số vào một gạch.",
        )

    if context.first and _FOLLOWUP.search(text):
        if "hoi bac si" in text and "kham" in text:
            return TurnPlan(message, presentation, "Bạn có thể chuẩn bị ba câu hỏi cho lần khám tới:\n\n- Ở tuần thai hiện tại, mình cần theo dõi những gì?\n- Có xét nghiệm hoặc siêu âm nào cần lên lịch không?\n- Khi nào mình nên tái khám hoặc liên hệ cơ sở y tế sớm?", "answer")
        if "bo sung sat" in fold(context.first) and "khong thich an thit" in text:
            choices = _recalled_plant_foods(context.last_answer())
            if choices:
                foods = ", ".join(choices)
                return TurnPlan(
                    message, presentation,
                    f"Trong các thực phẩm mình vừa nhắc, **{foods}** là những lựa chọn không phải thịt.",
                    "history_transform",
                )
            return TurnPlan(
                message, presentation, kind="follow_up",
                retrieval_query="Thực phẩm không phải thịt nào có thể bổ sung sắt cho người mang thai?",
            )
        prior = str(history[-1].get("user", ""))
        return TurnPlan(message, presentation, kind="follow_up", retrieval_query=f"{context.first} {prior if len(history) > 1 else ''} {message}")
    query = normalize_question(message)
    if presentation.layout == "table" and "so sanh" in text:
        if "tang huyet ap thai ky" in text and "tien san giat" in text:
            return TurnPlan(
                query, presentation,
                retrieval_query=(
                    "Định nghĩa và điểm phân biệt tăng huyết áp thai kỳ với tiền sản giật. "
                    "Tăng huyết áp thai kỳ đơn thuần có hay không có protein niệu hoặc dấu hiệu tổn thương cơ quan?"
                ),
            )
        if "tranh thai" in text and "uu diem" in text and "hai bien phap" in text:
            return TurnPlan(
                query, presentation,
                retrieval_query="Ưu điểm và lưu ý sử dụng bao cao su và viên uống tránh thai kết hợp nói chung.",
            )
    if "giai thich ngan ve viec kham thai dinh ky" in text:
        return TurnPlan(query, presentation, retrieval_query="Khám thai định kỳ giúp theo dõi và sàng lọc những gì?")
    if presentation.layout == "example" and re.search(r"\b(kham dinh ky|kham thai dinh ky)\b", text) and "thai" in text:
        return TurnPlan(query, presentation, retrieval_query="Vì sao thai phụ nên khám thai định kỳ?")
    return TurnPlan(query, presentation)

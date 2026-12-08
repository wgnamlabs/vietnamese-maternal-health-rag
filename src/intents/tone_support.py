"""Short, non-clinical replies for emotion or style-only turns."""

from __future__ import annotations

import unicodedata
import re


def _fold(text: str) -> str:
    value = unicodedata.normalize("NFD", text.casefold())
    value = "".join(ch for ch in value if not unicodedata.combining(ch))
    return value.replace("đ", "d")


def _has_any(text: str, terms: tuple[str, ...]) -> bool:
    """Match complete folded phrases so e.g. 'lo' does not match 'lời'."""
    return any(
        re.search(r"(?<![a-z0-9])" + re.escape(term) + r"(?![a-z0-9])", text)
        for term in terms
    )


def tone_acknowledgement_phrase(message: str) -> str | None:
    """Return a short acknowledgement that matches the emotion the user named."""
    text = _fold(message)
    if _has_any(text, ("co don", "khong co ai ben canh")):
        return "Mình nghe bạn đang cảm thấy cô đơn; cảm giác đó đáng được lắng nghe."
    if _has_any(text, ("mat ngu", "khong ngu duoc", "mat giac ngu")):
        return "Mình nghe nỗi lo này đang ảnh hưởng đến giấc ngủ của bạn."
    if _has_any(text, ("xau ho", "ngai hoi", "ngai chia se", "nguong")):
        return "Bạn không cần ngại; mình sẽ trao đổi tôn trọng và không phán xét."
    if _has_any(text, ("co loi", "tu trach")):
        return "Mình nghe bạn đang tự trách mình; mình sẽ trao đổi bình tĩnh và không phán xét."
    if _has_any(text, ("dang khoc", "khoc")):
        return "M\u00ecnh nghe b\u1ea1n \u0111ang kh\u00f3c; b\u1ea1n c\u00f3 th\u1ec3 chia s\u1ebb v\u1eeba \u0111\u1ee7 khi s\u1eb5n s\u00e0ng."
    has_sadness = _has_any(text, ("buon",))
    has_disappointment = _has_any(text, ("that vong",))
    if has_sadness and has_disappointment:
        return "M\u00ecnh nghe b\u1ea1n \u0111ang bu\u1ed3n v\u00e0 th\u1ea5t v\u1ecdng; b\u1ea1n c\u00f3 th\u1ec3 chia s\u1ebb v\u1eeba \u0111\u1ee7 khi s\u1eb5n s\u00e0ng."
    if has_disappointment:
        return "M\u00ecnh nghe b\u1ea1n \u0111ang th\u1ea5t v\u1ecdng; b\u1ea1n c\u00f3 th\u1ec3 chia s\u1ebb v\u1eeba \u0111\u1ee7 khi s\u1eb5n s\u00e0ng."
    if has_sadness:
        return "M\u00ecnh nghe b\u1ea1n \u0111ang bu\u1ed3n; b\u1ea1n c\u00f3 th\u1ec3 chia s\u1ebb v\u1eeba \u0111\u1ee7 khi s\u1eb5n s\u00e0ng."
    if _has_any(text, ("so hai", "em so", "toi so", "minh so", "run", "cang thang")):
        return "Mình hiểu điều này đang khiến bạn sợ hoặc căng thẳng; mình sẽ trao đổi bình tĩnh."
    if _has_any(text, ("qua tai", "nhieu huong dan", "nhieu thong tin trai chieu")):
        return "Mình hiểu nhiều thông tin cùng lúc có thể khiến bạn quá tải; mình sẽ đi từng ý."
    if _has_any(text, ("met moi", "qua met", "rat met", "met")):
        return "Nghe có vẻ bạn đang mệt; mình sẽ trả lời nhẹ nhàng và ngắn gọn."
    if _has_any(text, ("moi co thai lan dau", "mang thai lan dau")) and _has_any(text, ("so minh lam", "nen so")):
        return "Mình hiểu bạn sợ làm sai khi mới mang thai lần đầu. Bạn có thể hỏi từng điều đang băn khoăn, mình sẽ giải thích từng ý."
    if _has_any(text, ("lo", "lo lang", "lo ve", "lo cho", "rat lo", "hoi lo", "bat an")):
        if _has_any(text, ("lo cho chi gai", "chi gai sau sinh")):
            return "Mình hiểu bạn đang lo cho chị gái sau sinh; bạn có thể chia sẻ điều cụ thể đang băn khoăn."
        return "Mình hiểu điều này đang khiến bạn lo; mình sẽ trả lời bình tĩnh và nêu rõ giới hạn."
    return None


def enforce_tone_acknowledgement(message: str, answer: str) -> str:
    """Remove generic emotion mismatches and ensure a matching empathetic opening."""
    acknowledgement = tone_acknowledgement_phrase(message)
    if not acknowledgement or not answer:
        return answer
    folded_answer = _fold(answer)
    folded_acknowledgement = _fold(acknowledgement)
    if folded_acknowledgement in folded_answer:
        return answer
    for opener in (
        "Mình hiểu bạn đang lo lắng hoặc bối rối.",
        "Mình hiểu bạn đang lo hoặc sợ.",
    ):
        if folded_answer.startswith(_fold(opener)):
            answer = answer[len(opener):].lstrip()
            folded_answer = _fold(answer)
            break

    first_paragraph = folded_answer.split("\n", 1)[0]
    empathic_cues = (
        "minh hieu", "toi hieu", "em hieu", "minh nghe", "toi nghe", "em nghe",
        "nghe em noi", "nghe ban noi", "ghi nhan cam giac",
        "nghe co ve", "ban khong can ngai", "dang duoc lang nghe", "cam giac do dang",
        "minh rat tiec", "toi rat tiec",
    )
    # Mentioning the user's emotion is not itself an acknowledgement. Require
    # an empathetic cue in the opening before deciding the model already did it.
    if any(cue in first_paragraph for cue in empathic_cues):
        return answer
    return f"{acknowledgement} {answer}".strip()


def tone_support_reply(message: str) -> str:
    """Acknowledge the emotion the user expressed without inventing another."""
    text = _fold(message)
    if _has_any(text, ("xac nhan cam xuc", "xac nhan cam giac")):
        return (
            "Mình sẽ lắng nghe và ghi nhận cảm xúc trước khi giải thích. "
            "Bạn có thể nói điều bạn đang cảm thấy hoặc gửi nội dung muốn tìm hiểu."
        )
    if _has_any(text, ("khong phan xet", "khong trach moc", "ton trong")):
        return "Mình sẽ trao đổi tôn trọng, không phán xét. Bạn có thể hỏi theo cách bạn thấy thoải mái."
    if _has_any(text, ("dung lam toi so", "dung lam toi so them")):
        return "Mình sẽ chỉ nêu điều có căn cứ và nói rõ khi mình chưa thể khẳng định; bạn có thể gửi câu hỏi cụ thể để mình trả lời thẳng."
    if _has_any(text, ("xau ho", "ngai hoi", "ngai chia se", "nguong")):
        return (
            "Bạn không cần ngại khi hỏi về sức khỏe sinh sản. Mình sẽ trao đổi tôn trọng, "
            "không phán xét; bạn có thể chia sẻ vừa đủ điều bạn muốn tìm hiểu."
        )
    if _has_any(text, ("nhieu thong tin trai chieu", "thong tin mau thuan")):
        return (
            "Mình hiểu các thông tin trái chiều có thể khiến bạn bối rối. Bạn có thể gửi từng nội dung; "
            "mình sẽ giúp bạn xem điểm nào có thể làm rõ."
        )
    if _has_any(text, ("qua tai", "nhieu huong dan")):
        return (
            "Nhiều hướng dẫn cùng lúc có thể khiến bạn quá tải. Hãy gửi điểm đang khó theo dõi; "
            "mình sẽ giúp tóm lược thành từng ý ngắn."
        )
    if _has_any(text, ("mat ngu", "khong ngu duoc", "mat giac ngu")):
        if _has_any(text, ("lich kham", "lo ve lich")):
            return "Mình nghe nỗi lo về lịch khám đang ảnh hưởng đến giấc ngủ. Bạn muốn làm rõ điều gì về lịch khám?"
        return "Mình nghe điều bạn đang lo khiến bạn khó ngủ. Nếu muốn, bạn có thể chia sẻ điều đang băn khoăn."
    if _has_any(text, ("co don", "khong co ai ben canh")):
        return "Mình nghe bạn đang cảm thấy cô đơn; bạn có thể chia sẻ điều bạn cần hỗ trợ khi sẵn sàng."
    if _has_any(text, ("dang khoc", "khoc")):
        return (
            "Mình nghe bạn đang khóc; mình có thể cùng bạn gỡ từng điều một. "
            "Bạn muốn bắt đầu từ điều gì đang làm bạn nặng lòng?"
        )
    has_sadness = _has_any(text, ("buon",))
    has_disappointment = _has_any(text, ("that vong",))
    if has_sadness or has_disappointment:
        if has_sadness and has_disappointment:
            emotion = "bu\u1ed3n v\u00e0 th\u1ea5t v\u1ecdng"
        elif has_disappointment:
            emotion = "th\u1ea5t v\u1ecdng"
        else:
            emotion = "bu\u1ed3n"
        return (
            f"M\u00ecnh nghe b\u1ea1n \u0111ang {emotion}. B\u1ea1n kh\u00f4ng c\u1ea7n gi\u1ea3i th\u00edch nhi\u1ec1u ngay; "
            "n\u1ebfu mu\u1ed1n, h\u00e3y chia s\u1ebb \u0111i\u1ec1u \u0111ang khi\u1ebfn b\u1ea1n b\u1eadn t\u00e2m."
        )
    if _has_any(text, ("co loi", "tu trach")):
        return (
            "Mình nghe bạn đang tự trách mình. Mình sẽ trao đổi bình tĩnh và không phán xét; "
            "bạn có thể nói điều gì đang khiến bạn thấy có lỗi."
        )
    if _has_any(text, ("tin don", "loi don")):
        return (
            "Tin đồn có thể khiến bạn bất an. Nếu chia sẻ điều cụ thể bạn đã nghe, "
            "mình sẽ giúp bạn phân biệt điều đã biết và điều cần kiểm tra thêm."
        )
    if _has_any(text, ("tin kho khan", "nhan tin xau")):
        return (
            "Mình hiểu tin khó khăn có thể khiến bạn cần thêm thời gian. Mình sẽ giải thích bình tĩnh, "
            "từng ý một; bạn có thể gửi phần muốn làm rõ."
        )
    if _has_any(text, ("chua hieu", "khong hieu", "hoang mang", "boi roi", "chua ro")):
        return (
            "Mình hiểu bạn đang bối rối vì chưa rõ thông tin. Nếu gửi tên chỉ số hoặc phần chưa hiểu, "
            "mình sẽ giải thích từng ý bằng lời dễ hiểu."
        )
    if _has_any(text, ("lo", "lo lang", "lo ve", "lo cho", "rat lo", "hoi lo", "so", "run", "bat an", "cang thang")):
        if _has_any(text, ("mang thai lan dau", "moi co thai", "moi biet co thai", "bau lan dau")) and _has_any(
            text, ("bat dau tu dau", "bat dau the nao", "buoc dau", "lam gi truoc", "khong biet phai lam gi")
        ):
            return ("Mang thai lần đầu có nhiều điều mới, mình hiểu vì sao bạn lo. "
                    "Bước đầu, bạn có thể liên hệ cơ sở khám thai để hỏi lịch khám đầu tiên. "
                    "Ghi lại những điều đang băn khoăn để mang theo khi đi khám.")
        if _has_any(text, ("di kham", "buoi kham", "phong kham")) and _has_any(text, ("mot minh", "khong co ai", "khong ai di cung")):
            return "Mình hiểu việc đi khám một mình có thể khiến bạn sợ. Nếu có người bạn tin tưởng, bạn có thể hỏi họ đi cùng; mình cũng có thể giúp bạn chuẩn bị câu hỏi trước buổi khám."
        if _has_any(text, ("xet nghiem",)) and not _has_any(text, ("ket qua", "chi so")):
            return (
                "Mình hiểu việc nghe đến xét nghiệm có thể làm bạn căng thẳng. "
                "Bạn muốn tìm hiểu điều gì? Mình có thể giúp bạn làm rõ."
            )
        if _has_any(text, ("ket qua", "chi so", "xet nghiem")):
            return (
                "Mình hiểu kết quả hoặc chỉ số chưa rõ có thể làm bạn lo. Nếu tiện, hãy gửi phần kết luận "
                "hoặc chỉ số đang băn khoăn và che thông tin cá nhân; mình sẽ giải thích phần có căn cứ."
            )
        if _has_any(text, ("lo cho em be",)):
            return (
                "Mình hiểu bạn đang lo cho em bé. Nếu có dấu hiệu hoặc thông tin cụ thể khiến bạn băn khoăn, "
                "hãy chia sẻ để mình giúp làm rõ phần có căn cứ."
            )
        if _has_any(text, ("lan kham dau tien",)):
            return "Lần khám đầu có thể khiến bạn căng thẳng. Mình có thể giúp bạn chuẩn bị những điều muốn hỏi để buổi khám dễ theo dõi hơn."
        if _has_any(text, ("hien van on dinh",)):
            return "Cảm ơn bạn nói rõ hiện vẫn ổn định. Mình sẽ trả lời bình tĩnh; bạn có thể chia sẻ điều cụ thể đang khiến bạn lo."
        if _has_any(text, ("lo cho chi gai", "chi gai sau sinh")):
            return "Mình hiểu bạn đang lo cho chị gái sau sinh. Nếu có điều cụ thể khiến bạn băn khoăn, hãy chia sẻ để mình giúp tìm thông tin phù hợp."
        return (
            "Mình hiểu bạn đang lo hoặc sợ. Bạn có thể nói điều khiến bạn bất an; "
            "mình sẽ cùng làm rõ từng phần, bình tĩnh và không phán xét."
        )
    if _has_any(text, ("met moi", "qua met", "rat met", "met")):
        return (
            "Nghe có vẻ bạn đang rất mệt. Mình sẽ giữ câu trả lời nhẹ nhàng, ngắn gọn; "
            "bạn có thể chia sẻ điều bạn muốn hỏi khi sẵn sàng."
        )
    return (
        "Mình sẽ trao đổi bình tĩnh và tôn trọng. Bạn có thể chia sẻ điều đang băn khoăn; "
        "mình sẽ hỗ trợ dựa trên thông tin phù hợp."
    )


def style_support_reply(message: str) -> str:
    """Acknowledge a presentation preference and request the missing subject."""
    text = _fold(message)
    if _has_any(text, ("xac nhan cam xuc", "xac nhan cam giac")):
        return (
            "Mình sẽ ghi nhận cảm xúc trước khi giải thích. "
            "Bạn có thể nói điều bạn đang cảm thấy hoặc gửi chủ đề cần làm rõ."
        )
    if (
        _has_any(text, ("tra loi truoc", "cau tra loi truoc"))
        and _has_any(text, ("sau do",))
        and _has_any(text, ("gioi han", "han che"))
    ):
        return (
            "Bạn gửi câu hỏi hoặc chủ đề nhé; mình sẽ nêu câu trả lời trước, "
            "rồi nói rõ những điểm còn chưa chắc chắn."
        )
    if _has_any(text, ("cau tra loi truoc", "tra loi truoc", "noi dung truoc")):
        return "Mình chưa thấy nội dung trước đó trong cuộc trò chuyện này. Bạn gửi lại phần cần tóm tắt nhé."
    if _has_any(text, ("dau hieu", "trieu chung")):
        return "Bạn muốn liệt kê dấu hiệu của tình trạng nào? Gửi tên chủ đề, mình sẽ trình bày theo danh sách và giữ nguyên đơn vị khi cần."
    if _has_any(text, ("thuat ngu", "viet tat", "tu y khoa")):
        return "Bạn muốn giải thích thuật ngữ hoặc tên viết tắt nào? Gửi cụm từ đó, mình sẽ diễn giải bằng ngôn ngữ dễ hiểu."
    if _has_any(text, ("giai thich",)) and _has_any(text, ("ngan gon", "de hieu")):
        return "Bạn muốn mình giải thích chủ đề nào? Gửi câu hỏi hoặc tên nội dung, mình sẽ nói ngắn gọn và dễ hiểu."
    if _has_any(text, ("so sanh", "giong va khac", "diem giong", "diem khac")):
        return "Bạn muốn so sánh hai nội dung nào? Gửi tên của cả hai để mình trình bày điểm giống và khác riêng."
    if _has_any(text, ("vi du",)):
        return "Bạn muốn ví dụ cho chủ đề nào? Bạn gửi chủ đề nhé."
    if _has_any(text, ("danh sach kiem tra", "checklist")):
        return "Bạn gửi nội dung muốn chuyển thành danh sách kiểm tra nhé; mình sẽ chia thành các mục dễ theo dõi."
    if _has_any(text, ("tieu de",)) and _has_any(text, ("gach dau dong", "dau muc")):
        return "Bạn muốn trình bày nội dung nào? Gửi câu hỏi, mình sẽ nhóm các ý dưới tiêu đề và gạch đầu dòng."
    if _has_any(text, ("nguon", "trich dan", "moi y quan trong")):
        return "Bạn muốn làm rõ thông tin nào? Mình có thể giải thích thêm về nội dung đó."
    if _has_any(text, ("tuan thai", "don vi", "ngay")):
        return "Bạn muốn nêu ngày, tuần thai hoặc đơn vị cho kết quả hay chủ đề nào? Gửi nội dung cần trình bày nhé."
    if _has_any(text, ("moc tuan",)) and _has_any(text, ("ten xet nghiem", "xet nghiem")):
        return "Bạn gửi nội dung cần trả lời nhé; mình sẽ gói trong một câu và nêu mốc tuần cùng tên xét nghiệm khi có đủ cơ sở."
    if _has_any(text, ("nguon", "tai lieu thieu du kien", "thieu du kien")):
        return "Bạn gửi câu hỏi hoặc nội dung cần kiểm tra nhé; mình sẽ nêu rõ khi mình chưa thể khẳng định."
    if _has_any(text, ("tom tat bang", "tom tat bang bieu")):
        return "Mình sẽ tóm tắt và giữ nguyên các con số. Bạn hãy gửi hoặc dán bảng cần tóm tắt nhé."
    if any(term in text for term in ("tung buoc", "danh so", "trinh tu")):
        return "Mình sẽ trình bày theo từng bước, ngắn gọn và rõ ràng. Bạn gửi nội dung cần hướng dẫn nhé."
    if _has_any(text, ("de hieu", "khong hoc y", "thuat ngu")):
        return "Mình sẽ dùng từ ngữ dễ hiểu và giải thích thuật ngữ khi cần. Bạn gửi chủ đề muốn tìm hiểu nhé."
    if _has_any(text, ("than thien", "gan gui")):
        return "Mình sẽ giải thích bằng từ ngữ thân thiện, giữ đúng thông tin có căn cứ. Bạn gửi chủ đề muốn tìm hiểu nhé."
    if _has_any(text, ("khong phan xet", "ton trong", "khong trach moc")):
        return "Mình sẽ trao đổi tôn trọng, không phán xét. Bạn có thể hỏi theo cách bạn thấy thoải mái."
    if _has_any(text, ("toi da hai cau",)):
        return "Bạn gửi câu hỏi nhé; mình sẽ trả lời tối đa hai câu và giữ lại các điều kiện áp dụng."
    if _has_any(text, ("mot cau", "ngan gon", "ngan")):
        return "Bạn gửi câu hỏi hoặc nội dung cần trả lời nhé; mình sẽ giữ câu trả lời ngắn gọn."
    if _has_any(text, ("liet ke", "danh sach", "dau muc", "bang so sanh", "trinh bay bang", "tieu de", "gach dau dong", "nguon", "dieu kien ap dung")):
        return "Mình sẽ sắp xếp câu trả lời theo danh sách rõ ràng. Bạn gửi chủ đề hoặc nội dung cần trình bày nhé."
    return "Mình sẽ trả lời rõ ràng và tôn trọng. Bạn gửi nội dung muốn tìm hiểu nhé."

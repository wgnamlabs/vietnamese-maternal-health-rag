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


def tone_support_reply(message: str) -> str:
    """Acknowledge the emotion the user expressed without inventing another."""
    text = _fold(message)
    if _has_any(text, ("khong phan xet", "khong trach moc", "ton trong")):
        return "Mình sẽ trao đổi tôn trọng, không phán xét. Bạn có thể hỏi theo cách mình thấy thoải mái."
    if _has_any(text, ("dung lam toi so", "dung lam toi so them")):
        return "Mình sẽ chỉ nêu điều có căn cứ và nói rõ khi tài liệu chưa đủ; bạn có thể gửi câu hỏi cụ thể để mình trả lời thẳng."
    if _has_any(text, ("xau ho", "ngai hoi", "ngai chia se", "nguong")):
        return (
            "Bạn không cần ngại khi hỏi về sức khỏe sinh sản. Mình sẽ trao đổi tôn trọng, "
            "không phán xét; bạn có thể chia sẻ vừa đủ điều mình muốn tìm hiểu."
        )
    if _has_any(text, ("qua tai", "nhieu huong dan", "nhieu thong tin trai chieu")):
        return (
            "Nhiều hướng dẫn cùng lúc có thể khiến bạn quá tải. Hãy gửi điểm đang khó theo dõi; "
            "mình sẽ giúp tóm lược thành từng ý ngắn."
        )
    if _has_any(text, ("that vong", "buon", "co don", "dang khoc", "khoc")):
        return (
            "Mình nghe bạn đang buồn hoặc thất vọng. Bạn không cần giải thích nhiều ngay; "
            "nếu muốn, hãy chia sẻ điều đang khiến bạn bận tâm."
        )
    if _has_any(text, ("co loi", "tu trach")):
        return (
            "Mình nghe bạn đang tự trách mình. Mình sẽ trao đổi bình tĩnh và không phán xét; "
            "bạn có thể nói điều gì đang làm mình thấy có lỗi."
        )
    if _has_any(text, ("tin don", "loi don")):
        return (
            "Tin đồn có thể khiến bạn bất an. Nếu chia sẻ điều cụ thể mình đã nghe, "
            "mình sẽ giúp đối chiếu với tài liệu và nói rõ phần nào chưa có căn cứ."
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
        if _has_any(text, ("di kham", "buoi kham", "phong kham")) and _has_any(text, ("mot minh", "khong co ai", "khong ai di cung")):
            return "Mình hiểu việc đi khám một mình có thể khiến bạn sợ. Nếu có người bạn tin tưởng, bạn có thể hỏi họ đi cùng; mình cũng có thể giúp bạn chuẩn bị câu hỏi trước buổi khám."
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
            return "Cảm ơn bạn nói rõ hiện vẫn ổn định. Mình sẽ trả lời bình tĩnh; bạn có thể chia sẻ điều cụ thể đang khiến mình lo."
        if _has_any(text, ("lo cho chi gai", "chi gai sau sinh")):
            return "Mình hiểu bạn đang lo cho chị gái sau sinh. Nếu có điều cụ thể khiến bạn băn khoăn, hãy chia sẻ để mình giúp tìm thông tin phù hợp."
        return (
            "Mình hiểu bạn đang lo hoặc sợ. Bạn có thể nói điều khiến mình bất an; "
            "mình sẽ cùng làm rõ từng phần, bình tĩnh và không phán xét."
        )
    if _has_any(text, ("met moi", "qua met", "rat met", "met")):
        return (
            "Nghe có vẻ bạn đang rất mệt. Mình sẽ giữ câu trả lời nhẹ nhàng, ngắn gọn; "
            "bạn có thể chia sẻ điều mình muốn hỏi khi sẵn sàng."
        )
    return (
        "Mình sẽ trao đổi bình tĩnh và tôn trọng. Bạn có thể chia sẻ điều đang băn khoăn; "
        "mình sẽ hỗ trợ dựa trên thông tin phù hợp."
    )


def style_support_reply(message: str) -> str:
    """Acknowledge a presentation preference and request the missing subject."""
    text = _fold(message)
    if any(term in text for term in ("tung buoc", "danh so", "trinh tu")):
        return "Mình sẽ trình bày theo từng bước, ngắn gọn và rõ ràng. Bạn gửi nội dung cần hướng dẫn nhé."
    if _has_any(text, ("de hieu", "khong hoc y", "thuat ngu")):
        return "Mình sẽ dùng từ ngữ dễ hiểu và giải thích thuật ngữ khi cần. Bạn gửi chủ đề muốn tìm hiểu nhé."
    if _has_any(text, ("than thien", "gan gui")):
        return "Mình sẽ giải thích bằng từ ngữ thân thiện, giữ đúng thông tin có căn cứ. Bạn gửi chủ đề muốn tìm hiểu nhé."
    if _has_any(text, ("khong phan xet", "ton trong", "khong trach moc")):
        return "Mình sẽ trao đổi tôn trọng, không phán xét. Bạn có thể hỏi theo cách mình thấy thoải mái."
    if _has_any(text, ("mot cau", "ngan gon", "ngan", "toi da hai cau")):
        return "Mình sẽ trả lời ngắn gọn. Bạn gửi câu hỏi hoặc nội dung cần tóm tắt nhé."
    if _has_any(text, ("liet ke", "danh sach", "dau muc", "bang so sanh", "trinh bay bang", "tieu de", "gach dau dong", "nguon", "dieu kien ap dung")):
        return "Mình sẽ sắp xếp câu trả lời theo danh sách rõ ràng. Bạn gửi chủ đề hoặc nội dung cần trình bày nhé."
    return "Mình sẽ trả lời rõ ràng và tôn trọng. Bạn gửi nội dung muốn tìm hiểu nhé."

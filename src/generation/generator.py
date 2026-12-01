"""Grounded answer generation through the OpenAI Responses API."""

from __future__ import annotations

import os
import re
import hashlib
import time
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, List

from dotenv import load_dotenv
from openai import OpenAI
from observability.trace import active, event as trace_event


PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

SYSTEM = (
    "Bạn là trợ lý cung cấp thông tin về sức khỏe bà mẹ và trẻ sơ sinh dựa trên "
    "hướng dẫn của Bộ Y tế. Chỉ trả lời dựa trên các đoạn tài liệu được cung cấp. "
    "Nếu tài liệu không đủ thông tin, hãy nói rõ là không đủ thông tin. "
    "Giữ nguyên số liệu và đơn vị như trong tài liệu. "
    "Ghi nguồn bằng [1], [2] sau mỗi ý được hỗ trợ bởi tài liệu. "
    "Không chẩn đoán, không kê đơn. Trả lời ngắn gọn bằng tiếng Việt. "
    "Ngữ cảnh hội thoại chỉ giúp hiểu đại từ, chủ đề và thông tin do người dùng tự báo; "
    "không phải bằng chứng y khoa. Không coi chẩn đoán người dùng kể là đã được xác minh; "
    "thông tin đính chính mới hơn thay cho thông tin cũ. Chỉ dùng tài liệu được truy xuất "
    "để hỗ trợ nhận định y khoa; câu trả lời trước của trợ lý cũng không phải nguồn y khoa."
)

# Keep the prompt and generation policy identifiable in every request trace.
SYSTEM_PROMPT_VERSION = "maternal-v1"
INITIAL_OUTPUT_TOKEN_BUDGET = 400
TRUNCATION_RETRY_OUTPUT_TOKEN_BUDGET = 800
MAX_TRUNCATION_RETRIES = 1

_client: OpenAI | None = None
_provider_runtime_state = "not_probed"
_provider_last_success_at: str | None = None


@dataclass(frozen=True)
class GenerationResult:
    answer: str
    completion_status: str
    refusal_detected: bool


def get_model() -> str:
    return os.getenv("OPENAI_MODEL", "gpt-6.2-luna").strip() or "gpt-6.2-luna"


def is_configured() -> bool:
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    return bool(api_key and api_key != "your_openai_api_key_here")


def provider_runtime_status() -> dict[str, str | bool | None]:
    return {
        "configured": is_configured(),
        "state": _provider_runtime_state if is_configured() else "not_configured",
        "last_success_at": _provider_last_success_at,
    }


def _get_client() -> OpenAI:
    global _client
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key or api_key == "your_openai_api_key_here":
        raise RuntimeError(
            "Thiếu OPENAI_API_KEY. Hãy tạo file .env từ .env.example và điền API key."
        )

    if _client is None:
        # Keep the provider budget below the browser's end-to-end deadline.
        timeout = min(float(os.getenv("OPENAI_TIMEOUT_SECONDS", "35")), 35.0)
        max_retries = 0
        _client = OpenAI(
            api_key=api_key,
            timeout=timeout,
            max_retries=max_retries,
        )
    return _client


def build_prompt(
    question: str,
    chunks: List[Dict],
    conversation_history: List[Dict] | None = None,
    tone_acknowledgement: bool = False,
    style_request: bool = False,
) -> str:
    docs = "\n\n".join(
        f"[{i}] {chunk['text']}" for i, chunk in enumerate(chunks, 1)
    )
    history_lines: list[str] = []
    budget = 6000
    for turn in (conversation_history or [])[-8:]:
        user_text = str(turn.get("user", ""))[:1200]
        assistant_text = str(turn.get("assistant", ""))[:1200]
        block = f"Người dùng đã nói: {user_text}\nTrợ lý đã trả lời (chỉ để hiểu mạch hội thoại, không phải nguồn): {assistant_text}"
        if len(block) > budget:
            break
        history_lines.append(block)
        budget -= len(block)
    history = "\n\n".join(history_lines) or "(không có lượt trước)"
    if tone_acknowledgement:
        history = (
            "Nếu người dùng nêu cảm xúc, mở đầu bằng một câu ngắn ghi nhận đúng cảm xúc đó; không thay bằng lo lắng/bối rối nếu họ không nói vậy. "
            "Nếu cảm xúc không rõ, đừng suy đoán. Sau đó trả lời câu hỏi bằng tài liệu, không phán xét, không thêm chỉ dẫn y khoa.\n\n" + history
        )
    elif style_request:
        history = (
            "Tr\u1ea3 l\u1eddi b\u1eb1ng c\u00e2u ng\u1eafn, t\u1eeb ng\u1eef d\u1ec5 hi\u1ec3u v\u00e0 b\u1ed1 c\u1ee5c r\u00f5. Kh\u00f4ng suy \u0111o\u00e1n c\u1ea3m x\u00fac ng\u01b0\u1eddi d\u00f9ng.\n\n" + history
        )
    return (
        f"Ngữ cảnh hội thoại trước (chỉ dùng để hiểu cách xưng hô, chủ thể và thông tin người dùng tự báo):\n{history}\n\n"
        f"Tài liệu được truy xuất (nguồn hỗ trợ nhận định y khoa):\n{docs}\n\n"
        f"Câu hỏi hiện tại: {question}\n\nTrả lời:"
    )


def clean_output(text: str) -> str:
    """Remove any reasoning tags if they are returned by the selected model."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def generate(
    question: str,
    chunks: List[Dict],
    conversation_history: List[Dict] | None = None,
    tone_acknowledgement: bool = False,
    style_request: bool = False,
) -> GenerationResult:
    """Generate a Vietnamese answer grounded only in the supplied retrieved chunks."""
    prompt = build_prompt(
        question,
        chunks,
        conversation_history,
        tone_acknowledgement=tone_acknowledgement,
        style_request=style_request,
    )
    model = get_model()
    started = time.perf_counter()
    if active():
        trace_event(
            "generation_started",
            model=model,
            prompt_version=SYSTEM_PROMPT_VERSION,
            system_prompt_sha256=hashlib.sha256(SYSTEM.encode("utf-8")).hexdigest(),
            input_sha256=hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            max_output_tokens=INITIAL_OUTPUT_TOKEN_BUDGET,
            attempt=1,
        )
    global _provider_runtime_state, _provider_last_success_at
    try:
        client = _get_client()
        response = client.responses.create(
            model=model,
            instructions=SYSTEM,
            input=prompt,
            max_output_tokens=INITIAL_OUTPUT_TOKEN_BUDGET,
        )
    except Exception as exc:
        _provider_runtime_state = "last_call_failed"
        if active():
            trace_event("generation_failed", exception_category=type(exc).__name__, seconds=time.perf_counter() - started)
        raise
    first_attempt_seconds = time.perf_counter() - started
    first_status = getattr(response, "status", None)
    initial_response = response
    first_details = getattr(response, "incomplete_details", None)
    first_reason = (
        first_details.get("reason") if isinstance(first_details, dict)
        else getattr(first_details, "reason", None)
    )
    if first_status != "completed" and first_reason == "max_output_tokens":
        if active():
            initial_usage = getattr(initial_response, "usage", None)
            initial_usage_data = None
            if initial_usage is not None:
                initial_usage_data = {
                    "input_tokens": getattr(initial_usage, "input_tokens", None),
                    "output_tokens": getattr(initial_usage, "output_tokens", None),
                    "total_tokens": getattr(initial_usage, "total_tokens", None),
                }
            trace_event(
                "generation_attempt_completed",
                attempt=1,
                model=getattr(initial_response, "model", model),
                response_id=getattr(initial_response, "id", None),
                status=first_status,
                incomplete_details=str(first_details) if first_details is not None else None,
                usage=initial_usage_data,
                seconds=first_attempt_seconds,
            )
            trace_event(
                "generation_retry_scheduled",
                reason="max_output_tokens",
                previous_output_tokens=INITIAL_OUTPUT_TOKEN_BUDGET,
                next_output_tokens=TRUNCATION_RETRY_OUTPUT_TOKEN_BUDGET,
                retry_number=1,
            )
            trace_event(
                "generation_started",
                model=model,
                prompt_version=SYSTEM_PROMPT_VERSION,
                system_prompt_sha256=hashlib.sha256(SYSTEM.encode("utf-8")).hexdigest(),
                input_sha256=hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
                max_output_tokens=TRUNCATION_RETRY_OUTPUT_TOKEN_BUDGET,
                attempt=2,
            )
        try:
            response = client.responses.create(
                model=model,
                instructions=SYSTEM,
                input=prompt,
                max_output_tokens=TRUNCATION_RETRY_OUTPUT_TOKEN_BUDGET,
            )
        except Exception as exc:
            _provider_runtime_state = "last_call_failed"
            if active():
                trace_event(
                    "generation_failed",
                    attempt=2,
                    exception_category=type(exc).__name__,
                    seconds=time.perf_counter() - started,
                )
            raise

    answer = clean_output(response.output_text or "")
    output_items = getattr(response, "output", None)
    refusal_detected = False
    if output_items is not None:
        for item in output_items:
            if getattr(item, "type", None) == "refusal":
                refusal_detected = True
            for content in getattr(item, "content", []) or []:
                if getattr(content, "type", None) == "refusal":
                    refusal_detected = True
    provider_status = getattr(response, "status", None)
    incomplete = getattr(response, "incomplete_details", None)
    current_attempt = 2 if first_status != "completed" and first_reason == "max_output_tokens" else 1
    completion_status = "completed" if provider_status == "completed" else "incomplete"
    if completion_status == "completed":
        _provider_runtime_state = "last_call_succeeded"
        _provider_last_success_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    else:
        _provider_runtime_state = "last_call_incomplete"
    if active():
        usage = getattr(response, "usage", None)
        usage_data = None
        if usage is not None:
            usage_data = {
                "input_tokens": getattr(usage, "input_tokens", None),
                "output_tokens": getattr(usage, "output_tokens", None),
                "total_tokens": getattr(usage, "total_tokens", None),
            }
        trace_event(
            "generation_completed",
            attempt=current_attempt,
            model=getattr(response, "model", model),
            response_id=getattr(response, "id", None),
            status=getattr(response, "status", None),
            incomplete_details=str(incomplete) if incomplete is not None else None,
            refusal_detected=refusal_detected,
            usage=usage_data,
            seconds=time.perf_counter() - started,
            answer=answer,
        )
    if completion_status == "incomplete":
        detail_reason = str(
            getattr(incomplete, "reason", None)
            or (incomplete.get("reason") if isinstance(incomplete, dict) else None)
            or (first_reason if current_attempt == 1 else None)
            or ("provider_incomplete" if provider_status == "incomplete" else "provider_status_unknown")
        )
        raise GenerationIncompleteError("provider_incomplete", detail_reason=detail_reason)
    if not answer and not refusal_detected:
        raise RuntimeError("OpenAI API returned an empty answer.")
    if refusal_detected and not answer:
        answer = "Tôi chưa thể trả lời yêu cầu này."
    return GenerationResult(
        answer=answer,
        completion_status=completion_status,
        refusal_detected=refusal_detected,
    )


class GenerationIncompleteError(RuntimeError):
    """Provider returned an incomplete response; partial text must not be shown."""

    def __init__(self, reason: str, *, detail_reason: str | None = None) -> None:
        super().__init__(reason)
        self.reason = reason
        self.detail_reason = detail_reason or reason

"""Grounded answer generation through the OpenAI Responses API."""

from __future__ import annotations

import os
import re
import hashlib
import time
from pathlib import Path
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
    "Không chẩn đoán, không kê đơn. Trả lời ngắn gọn bằng tiếng Việt."
)

_client: OpenAI | None = None


def get_model() -> str:
    return os.getenv("OPENAI_MODEL", "gpt-6.2-luna").strip() or "gpt-6.2-luna"


def is_configured() -> bool:
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    return bool(api_key and api_key != "your_openai_api_key_here")


def _get_client() -> OpenAI:
    global _client
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key or api_key == "your_openai_api_key_here":
        raise RuntimeError(
            "Thiếu OPENAI_API_KEY. Hãy tạo file .env từ .env.example và điền API key."
        )

    if _client is None:
        timeout = float(os.getenv("OPENAI_TIMEOUT_SECONDS", "90"))
        max_retries = int(os.getenv("OPENAI_MAX_RETRIES", "2"))
        _client = OpenAI(
            api_key=api_key,
            timeout=timeout,
            max_retries=max_retries,
        )
    return _client


def build_prompt(question: str, chunks: List[Dict]) -> str:
    docs = "\n\n".join(
        f"[{i}] {chunk['text']}" for i, chunk in enumerate(chunks, 1)
    )
    return f"Tài liệu:\n{docs}\n\nCâu hỏi: {question}\n\nTrả lời:"


def clean_output(text: str) -> str:
    """Remove any reasoning tags if they are returned by the selected model."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def generate(question: str, chunks: List[Dict]) -> str:
    """Generate a Vietnamese answer grounded only in the supplied retrieved chunks."""
    prompt = build_prompt(question, chunks)
    model = get_model()
    started = time.perf_counter()
    if active():
        trace_event(
            "generation_started",
            model=model,
            system_prompt_sha256=hashlib.sha256(SYSTEM.encode("utf-8")).hexdigest(),
            input_sha256=hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            max_output_tokens=400,
        )
    try:
        response = _get_client().responses.create(
            model=model,
            instructions=SYSTEM,
            input=prompt,
            max_output_tokens=400,
        )
    except Exception as exc:
        if active():
            trace_event("generation_failed", exception_category=type(exc).__name__, seconds=time.perf_counter() - started)
        raise
    answer = clean_output(response.output_text or "")
    if active():
        usage = getattr(response, "usage", None)
        usage_data = None
        if usage is not None:
            usage_data = {
                "input_tokens": getattr(usage, "input_tokens", None),
                "output_tokens": getattr(usage, "output_tokens", None),
                "total_tokens": getattr(usage, "total_tokens", None),
            }
        incomplete = getattr(response, "incomplete_details", None)
        output_items = getattr(response, "output", None)
        refusal_detected = None
        if output_items is not None:
            refusal_detected = False
            for item in output_items:
                if getattr(item, "type", None) == "refusal":
                    refusal_detected = True
                for content in getattr(item, "content", []) or []:
                    if getattr(content, "type", None) == "refusal":
                        refusal_detected = True
        trace_event(
            "generation_completed",
            model=getattr(response, "model", model),
            response_id=getattr(response, "id", None),
            status=getattr(response, "status", None),
            incomplete_details=str(incomplete) if incomplete is not None else None,
            refusal_detected=refusal_detected,
            usage=usage_data,
            seconds=time.perf_counter() - started,
            answer=answer,
        )
    if not answer:
        raise RuntimeError("OpenAI API trả về câu trả lời rỗng.")
    return answer

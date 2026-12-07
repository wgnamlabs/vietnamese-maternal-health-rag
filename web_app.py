"""FastAPI web application for the local maternal-health RAG assistant.

Run from the project root with Qdrant available locally and OpenAI API settings in .env.
"""

from __future__ import annotations

import sys
import time
import uuid
import os
import hashlib
import threading
from collections import deque
from difflib import SequenceMatcher
import re
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from uuid import UUID

PROJECT_ROOT = Path(__file__).resolve().parent
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from pipeline import FinalResponse, RAGPipeline  # noqa: E402
from observability.trace import event, request_trace  # noqa: E402
from conversation.auth import (  # noqa: E402
    AuthKeyServiceUnavailable,
    InvalidAccessToken,
    verify_bearer_token,
)
from conversation.store import (  # noqa: E402
    ConversationCapacityError,
    ConversationNotFound,
    create_store_from_env,
)

STATIC_DIR = PROJECT_ROOT / "static"
pipeline: RAGPipeline | None = None
pipeline_startup_state = "not_started"
pipeline_startup_error_category: str | None = None
CHAT_RATE_LIMIT_PER_MINUTE = max(1, int(os.getenv("CHAT_RATE_LIMIT_PER_MINUTE", "60")))
_RATE_LIMIT_LOCK = threading.Lock()
_RATE_LIMIT_BUCKETS: dict[str, deque[float]] = {}
conversation_store = create_store_from_env()


def _consume_chat_rate_limit(client_key: str, now: float | None = None) -> tuple[bool, int]:
    current = time.monotonic() if now is None else now
    cutoff = current - 60.0
    with _RATE_LIMIT_LOCK:
        for key in [key for key, bucket in _RATE_LIMIT_BUCKETS.items() if not bucket or bucket[-1] <= cutoff]:
            _RATE_LIMIT_BUCKETS.pop(key, None)
        bucket = _RATE_LIMIT_BUCKETS.setdefault(client_key, deque())
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()
        if len(bucket) >= CHAT_RATE_LIMIT_PER_MINUTE:
            return False, max(1, int(60.0 - (current - bucket[0])))
        bucket.append(current)
        return True, 0


@asynccontextmanager
async def lifespan(_: FastAPI):
    global pipeline, pipeline_startup_state, pipeline_startup_error_category
    pipeline = RAGPipeline(PROJECT_ROOT)
    pipeline_startup_state = "starting"
    try:
        pipeline.warm_up()
        pipeline_startup_state = "ready"
    except Exception as exc:
        # Keep the process available for deterministic pre-retrieval safety
        # responses. Non-safety questions still fail in the retrieval path.
        pipeline_startup_state = "degraded_safety_only"
        pipeline_startup_error_category = type(exc).__name__
        print(
            "[startup] RAG warm-up failed; pre-retrieval safety route remains available; "
            f"error_category={pipeline_startup_error_category}"
        )
    yield


app = FastAPI(title="Vietnamese Maternal-Health RAG", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000", "http://localhost:3001", "http://127.0.0.1:3001"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def correlate_request(request: Request, call_next):
    """Attach an opaque request ID without changing the response schema."""
    supplied = request.headers.get("x-request-id", "")
    try:
        request_id = str(uuid.UUID(supplied)) if supplied else str(uuid.uuid4())
    except (ValueError, AttributeError):
        request_id = str(uuid.uuid4())
    request.state.request_id = request_id
    started = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        raise
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Request-Duration-Seconds"] = f"{time.perf_counter() - started:.6f}"
    return response

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class ChatRequest(BaseModel):
    """Incoming chat request."""

    message: str = Field(min_length=1, max_length=4000)
    conversation_id: UUID | None = None
    client_request_id: UUID | None = None


class ChatResponse(BaseModel):
    """User-facing response returned by the web API."""

    answer: str
    citations: list[dict]
    sources: list[dict]
    method: str
    response_type: str = "answer"
    evidence_status: str = "available"
    completion_status: str = "completed"
    decision_reason: str | None = None
    request_id: str | None = None
    conversation_id: str | None = None
    client_request_id: str | None = None
    turn_id: str | None = None
    user_message_id: str | None = None
    assistant_message_id: str | None = None
    guest_session_token: str | None = None
    verification_status: str = "not_verified"
    insufficient_evidence: bool = False
    safety_level: str | None = None
    safety_rule_ids: list[str] = Field(default_factory=list)
    safety_source_ids: list[str] = Field(default_factory=list)
    safety_rule_version: str | None = None
    safety_review_status: str | None = None
    latency: dict[str, float]


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    request_id = getattr(request.state, "request_id", str(uuid.uuid4()))
    issues = [{"location": list(item.get("loc", ())), "code": item.get("type", "invalid")} for item in exc.errors()]
    return JSONResponse(
        status_code=422,
        headers={"X-Request-ID": request_id},
        content={"response_type": "validation_error", "error": {
            "code": "invalid_request", "message": "Nội dung câu hỏi không hợp lệ hoặc vượt quá giới hạn 4.000 ký tự.",
            "request_id": request_id, "issues": issues,
        }, "method": "validation", "safety_level": None, "insufficient_evidence": False,
            "evidence_status": "not_applicable", "completion_status": "not_called",
            "verification_status": "not_verified"},
    )


def _get_pipeline() -> RAGPipeline:
    """Return the singleton local runtime."""
    global pipeline
    if pipeline is None:
        pipeline = RAGPipeline(PROJECT_ROOT)
    return pipeline


def _citation_sources(result: FinalResponse) -> tuple[list[dict], list[dict]]:
    """Map generated [n] markers to the n-th selected retrieval context."""
    markers = list(dict.fromkeys(re.findall(r"\[(\d+)\]", result.answer)))
    citations: list[dict] = []
    sources_by_key: dict[str, dict] = {}
    for marker in markers:
        index = int(marker) - 1
        source_id = marker
        if index < 0 or index >= len(result.contexts):
            citations.append({"marker": f"[{marker}]", "source_id": source_id, "chunk_id": None, "source_file": None, "mapping_status": "unresolved"})
            sources_by_key[f"unresolved:{marker}"] = {
                "id": source_id, "title": "Không tìm thấy tài liệu được trích dẫn",
                "source_file": None, "chunk_ids": [], "citation_markers": [f"[{marker}]"], "mapping_status": "unresolved",
            }
            continue
        context = result.contexts[index]
        metadata = context.get("metadata") if isinstance(context.get("metadata"), dict) else {}
        source_file = metadata.get("source_file") or metadata.get("source") or str(context.get("chunk_id", "")).split("::", 1)[0]
        title = metadata.get("Header 1") or metadata.get("title") or source_file or "Tài liệu truy xuất"
        chunk_id = str(context.get("chunk_id", ""))
        citations.append({
            "marker": f"[{marker}]", "source_id": source_id,
            "chunk_id": chunk_id or None, "source_file": str(source_file),
            "mapping_status": "mapped",
        })
        source = sources_by_key.setdefault(str(source_file), {
            "id": source_id, "title": str(title), "source_file": str(source_file),
            "chunk_ids": [], "citation_markers": [], "mapping_status": "mapped",
        })
        if f"[{marker}]" not in source["citation_markers"]:
            source["citation_markers"].append(f"[{marker}]")
        if chunk_id and chunk_id not in source["chunk_ids"]:
            source["chunk_ids"].append(chunk_id)
    return citations, list(sources_by_key.values())


def _response_method(result: FinalResponse) -> str:
    """Expose the route that produced a response without flattening states."""
    if result.safety_level:
        return "safety_router"
    if result.response_type == "generator_refusal":
        return "generator_refusal"
    if result.response_type == "missing_context":
        return "context_validation"
    if result.response_type == "out_of_scope":
        return "intent_router"
    if result.response_type in {"social_response", "tone_support"}:
        return "intent_router"
    if result.response_type == "conversation_context":
        return "conversation_context"
    if result.refused:
        return "rag_fallback"
    return "llm_generated"


def _session_error(request_id: str, status_code: int, code: str, message: str) -> JSONResponse:
    response_type = "authentication_error" if status_code == 401 else "session_error" if status_code == 404 else "service_error"
    return JSONResponse(
        status_code=status_code,
        headers={"X-Request-ID": request_id},
        content={
            "response_type": response_type,
            "method": "session_validation",
            "safety_level": None,
            "insufficient_evidence": False,
            "evidence_status": "not_applicable",
            "completion_status": "not_called",
            "verification_status": "not_verified",
            "error": {"code": code, "message": message, "request_id": request_id},
        },
    )


def _traced_session_error(
    request_id: str,
    query: str,
    status_code: int,
    code: str,
    message: str,
) -> JSONResponse:
    with request_trace(request_id, query):
        event("api_chat_started", method="POST", route="/api/chat")
        event("conversation_session_rejected", status_code=status_code, error_code=code)
        return _session_error(request_id, status_code, code, message)


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    """Serve the chat UI."""
    html_path = STATIC_DIR / "index.html"
    if not html_path.exists():
        return HTMLResponse("Chua c� file static/index.html", status_code=404)
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.get("/favicon.ico")
def favicon() -> FileResponse:
    """Serve the favicon."""
    return FileResponse(STATIC_DIR / "favicon.ico")


@app.post("/api/chat", response_model=ChatResponse)
def chat(request: ChatRequest, http_request: Request, response: Response) -> ChatResponse:
    """Answer a user query within an owner-checked, server-visible conversation."""
    client_key = http_request.client.host if http_request.client else "unknown"
    allowed, retry_after = _consume_chat_rate_limit(client_key)
    if not allowed:
        request_id = http_request.state.request_id
        return JSONResponse(
            status_code=429,
            headers={"X-Request-ID": request_id, "Retry-After": str(retry_after)},
            content={"response_type": "rate_limited", "method": "rate_limit",
                "safety_level": None, "insufficient_evidence": False,
                "evidence_status": "unknown", "completion_status": "not_called",
                "verification_status": "not_verified", "error": {
                    "code": "chat_rate_limited",
                    "message": "Bạn gửi câu hỏi quá nhanh. Vui lòng chờ một chút rồi thử lại.",
                    "request_id": request_id,
                }},
        )
    query = request.message.strip()
    if not query:
        return ChatResponse(
            answer="Vui lòng nhập câu hỏi.",
            citations=[],
            sources=[],
            method="input_validation",
            response_type="validation_error",
            evidence_status="not_applicable",
            completion_status="not_called",
            decision_reason="blank_message",
            request_id=http_request.state.request_id,
            latency={"total_seconds": 0.0},
        )

    started = time.perf_counter()
    request_id = http_request.state.request_id
    client_request_id = str(request.client_request_id or uuid.uuid4())
    response.headers["X-Request-ID"] = request_id
    try:
        subject = verify_bearer_token(http_request.headers.get("authorization"))
    except InvalidAccessToken:
        return _traced_session_error(request_id, query, 401, "invalid_access_token", "Phiên đăng nhập không hợp lệ hoặc đã hết hạn.")
    except AuthKeyServiceUnavailable:
        return _traced_session_error(request_id, query, 503, "auth_verification_unavailable", "Không thể xác minh phiên đăng nhập lúc này.")
    try:
        session, issued_guest_token = conversation_store.open(
            conversation_id=str(request.conversation_id) if request.conversation_id else None,
            authenticated_subject=subject,
            guest_token=http_request.headers.get("x-guest-session-token"),
        )
    except ConversationNotFound:
        return _traced_session_error(request_id, query, 404, "conversation_not_found", "Không tìm thấy cuộc trò chuyện này.")
    except ConversationCapacityError:
        return _traced_session_error(request_id, query, 503, "conversation_capacity_reached", "Trợ lý đang tạm thời không khả dụng. Vui lòng thử lại sau.")

    with request_trace(request_id, query):
        event("api_chat_started", method="POST", route="/api/chat")
        with session.lock:
            if not conversation_store.is_active(session):
                event("conversation_session_revoked_before_processing")
                return _session_error(request_id, 404, "conversation_not_found", "Cuá»™c trÃ² chuyá»‡n khÃ´ng cÃ²n kháº£ dá»¥ng.")
            cached = conversation_store.cached_response(session, client_request_id)
            if cached is not None:
                cached["request_id"] = request_id
                event("conversation_idempotency_replay", history_turn_count=len(session.turns))
                return JSONResponse(status_code=200, headers={"X-Request-ID": request_id}, content=cached)
            history = conversation_store.history(session)
            event(
                "conversation_context_loaded",
                conversation_id_hash=hashlib.sha256(session.conversation_id.encode()).hexdigest(),
                owner_type="account" if subject else "guest",
                history_turn_count=len(history),
                history_turn_ids=[turn["turn_id"] for turn in history],
                client_request_id=client_request_id,
            )
            try:
                runtime = _get_pipeline()
                result = runtime.answer_query(query, conversation_history=history) if history else runtime.answer_query(query)
            except Exception as exc:
                event("api_chat_failed", exception_category=type(exc).__name__, request_id=request_id)
                print(f"[web_app] Chat request failed: request_id={request_id}; category={type(exc).__name__}")
                return JSONResponse(
                    status_code=503,
                    headers={"X-Request-ID": request_id},
                    content={"response_type": "service_error", "error": {
                        "code": "assistant_unavailable",
                        "message": "Trợ lý đang tạm thời không khả dụng. Vui lòng thử lại sau.",
                        "request_id": request_id,
                    }, "method": "service_error", "safety_level": None,
                        "insufficient_evidence": False, "evidence_status": "unknown",
                        "completion_status": "not_completed", "verification_status": "not_verified"},
                )
            citations, sources = _citation_sources(result)
            unresolved_citations = [item["marker"] for item in citations if item["mapping_status"] != "mapped"]
            event("citation_mapping_completed", citations=citations, sources=sources, citation_count=len(citations), mapped_count=len(citations) - len(unresolved_citations), unresolved_markers=unresolved_citations)
            elapsed = time.perf_counter() - started
            body = ChatResponse(
                answer=result.answer,
                citations=citations,
                sources=sources,
                method=_response_method(result),
                response_type=result.response_type,
                evidence_status=result.evidence_status,
                completion_status=result.completion_status,
                decision_reason=result.decision_reason,
                request_id=request_id,
                conversation_id=session.conversation_id,
                client_request_id=client_request_id,
                guest_session_token=issued_guest_token,
                verification_status=result.verification_status,
                insufficient_evidence=result.refused,
                safety_level=result.safety_level,
                safety_rule_ids=list(result.safety_rule_ids),
                safety_source_ids=list(result.safety_source_ids),
                safety_rule_version=result.safety_rule_version,
                safety_review_status=result.safety_review_status,
                latency={"total_seconds": round(elapsed, 3)},
            )
            saved = conversation_store.append_turn(
                session,
                client_request_id=client_request_id,
                user_text=query,
                assistant_text=result.answer,
                response=body.model_dump(),
            )
            event("conversation_turn_committed", turn_id=saved["turn_id"], history_turn_count=len(session.turns))
            event("api_chat_completed", refused=result.refused, top_score=result.top_score, context_count=len(result.contexts), response_type=result.response_type, evidence_status=result.evidence_status, completion_status=result.completion_status)
            return ChatResponse(**saved)


@app.delete("/api/chat/sessions/{conversation_id}")
def delete_chat_session(conversation_id: UUID, http_request: Request) -> JSONResponse:
    """Revoke the caller-owned session without revealing another owner's existence."""
    request_id = http_request.state.request_id
    with request_trace(request_id, ""):
        event("conversation_delete_started", method="DELETE", conversation_id_hash=hashlib.sha256(str(conversation_id).encode()).hexdigest())
        try:
            subject = verify_bearer_token(http_request.headers.get("authorization"))
        except InvalidAccessToken:
            event("conversation_delete_rejected", status_code=401, error_code="invalid_access_token")
            return _session_error(request_id, 401, "invalid_access_token", "Phi\u00ean \u0111\u0103ng nh\u1eadp kh\u00f4ng h\u1ee3p l\u1ec7 ho\u1eb7c \u0111\u00e3 h\u1ebft h\u1ea1n.")
        except AuthKeyServiceUnavailable:
            event("conversation_delete_rejected", status_code=503, error_code="auth_verification_unavailable")
            return _session_error(request_id, 503, "auth_verification_unavailable", "Kh\u00f4ng th\u1ec3 x\u00e1c minh phi\u00ean \u0111\u0103ng nh\u1eadp l\u00fac n\u00e0y.")
        deleted = conversation_store.close(
            conversation_id=str(conversation_id),
            authenticated_subject=subject,
            guest_token=http_request.headers.get("x-guest-session-token"),
        )
        if not deleted:
            event("conversation_delete_rejected", status_code=404, error_code="conversation_not_found")
            return _session_error(request_id, 404, "conversation_not_found", "Kh\u00f4ng t\u00ecm th\u1ea5y cu\u1ed9c tr\u00f2 chuy\u1ec7n n\u00e0y.")
        event("conversation_deleted")
        return JSONResponse(status_code=200, headers={"X-Request-ID": request_id}, content={"deleted": True, "request_id": request_id})


@app.get("/api/health")
def health() -> dict[str, object]:
    """Return a lightweight service health response."""
    from generation.generator import get_model, is_configured, provider_runtime_status

    provider_status = provider_runtime_status()
    ready = pipeline_startup_state == "ready" and provider_status["state"] == "last_call_succeeded"
    actual = pipeline
    return {
        "status": "ready" if ready else "degraded",
        "ready": ready,
        "live": True,
        "startup_state": pipeline_startup_state,
        "startup_error_category": pipeline_startup_error_category,
        "runtime_initialized": pipeline is not None,
        "pipeline": "local maternal-health RAG assistant",
        "embedding_model": actual.retrieval_config.embedder.model_name if actual else None,
        "embedding_device": actual.dense.embedder.runtime_device if actual and actual.dense else (actual.retrieval_config.embedder.device if actual else None),
        "embedding_resident": bool(actual and actual.dense is not None),
        "reranker_model": actual.retrieval_config.reranker_model_name if actual else None,
        "reranker_device": actual.reranker.device if actual and actual.reranker else None,
        "reranker_resident": bool(actual and actual.reranker is not None),
        "generation_provider": "openai",
        "generation_model": get_model(),
        "generation_configured": is_configured(),
        "generation_model_validation": provider_status["state"],
        "generation_last_success_at": provider_status["last_success_at"],
        "generation_warmed": False,
        "ood_threshold": actual.retrieval_config.ood_threshold if actual else None,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000, reload=False)

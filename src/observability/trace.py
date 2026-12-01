"""Request-scoped tracing with local, privacy-conscious JSONL output."""

from __future__ import annotations

import contextvars
import hashlib
import json
import os
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator


_CURRENT_TRACE: contextvars.ContextVar[dict[str, Any] | None] = contextvars.ContextVar(
    "rag_current_trace", default=None
)
_WRITE_LOCK = threading.Lock()
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_TRACE_PATH = Path(os.getenv("RAG_TRACE_PATH", str(_PROJECT_ROOT / "logs" / "request_traces.jsonl")))
_CAPTURE_CONTEXT = os.getenv("RAG_TRACE_CAPTURE_CONTEXT", "").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}


def active() -> bool:
    """Return whether the current execution context has an active request trace."""
    return _CURRENT_TRACE.get() is not None


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8", errors="replace")).hexdigest()


def _compact_contexts(value: Any) -> Any:
    if not isinstance(value, (list, tuple)):
        return {"count": 0}

    compact: list[dict[str, Any]] = []
    for item in value:
        if not isinstance(item, dict):
            continue
        text = item.get("text")
        compact.append(
            {
                "chunk_id": str(item.get("chunk_id", "")),
                "score": item.get("score"),
                "text_chars": len(text) if isinstance(text, str) else None,
                "text_sha256": _digest(text) if isinstance(text, str) else None,
            }
        )
    return {"count": len(value), "items": compact}


def _generation_contexts(value: Any) -> Any:
    """Keep exact selected passages only when local test capture is enabled."""
    compact = _compact_contexts(value)
    if not _CAPTURE_CONTEXT or not isinstance(value, (list, tuple)):
        return compact

    captured: list[dict[str, Any]] = []
    for item in value:
        if not isinstance(item, dict):
            continue
        text = item.get("text")
        captured.append(
            {
                "chunk_id": str(item.get("chunk_id", "")),
                "score": item.get("score"),
                "text": text if isinstance(text, str) else None,
                "text_chars": len(text) if isinstance(text, str) else None,
                "text_sha256": _digest(text) if isinstance(text, str) else None,
            }
        )
    return {"count": len(value), "capture_mode": "local_test_exact_context", "items": captured}


def _safe_fields(fields: dict[str, Any]) -> dict[str, Any]:
    safe: dict[str, Any] = {}
    for key, value in fields.items():
        normalized = key.lower()
        if normalized in {"answer", "query", "prompt", "input"} and isinstance(value, str):
            safe[f"{key}_chars"] = len(value)
            safe[f"{key}_sha256"] = _digest(value)
        elif normalized in {"text", "context", "contexts"}:
            safe[key] = _compact_contexts(value)
        elif normalized == "contexts_for_generation":
            safe[key] = _generation_contexts(value)
        else:
            try:
                json.dumps(value, ensure_ascii=False)
                safe[key] = value
            except (TypeError, ValueError):
                safe[key] = str(value)
    return safe


def candidates(items: Iterable[Any]) -> list[dict[str, Any]]:
    """Return compact retrieval evidence without persisting chunk text."""
    result: list[dict[str, Any]] = []
    for rank, item in enumerate(items, start=1):
        text = getattr(item, "text", None)
        result.append(
            {
                "rank": rank,
                "chunk_id": str(getattr(item, "chunk_id", "")),
                "score": getattr(item, "score", None),
                "source_type": getattr(item, "source_type", None),
                "text_chars": len(text) if isinstance(text, str) else None,
                "text_sha256": _digest(text) if isinstance(text, str) else None,
            }
        )
    return result


def event(name: str, **fields: Any) -> None:
    """Append a structured event to the active request trace."""
    trace = _CURRENT_TRACE.get()
    if trace is None:
        return
    trace["events"].append(
        {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event": name,
            **_safe_fields(fields),
        }
    )


@contextmanager
def request_trace(request_id: str, query: str) -> Iterator[dict[str, Any]]:
    """Collect one request's events and append a redacted record to local JSONL."""
    started = datetime.now(timezone.utc)
    trace: dict[str, Any] = {
        "request_id": str(request_id),
        "started_at": started.isoformat(),
        "query_chars": len(query),
        "query_sha256": _digest(query),
        "events": [],
    }
    token = _CURRENT_TRACE.set(trace)
    try:
        yield trace
    finally:
        _CURRENT_TRACE.reset(token)
        trace["finished_at"] = datetime.now(timezone.utc).isoformat()
        try:
            _TRACE_PATH.parent.mkdir(parents=True, exist_ok=True)
            line = json.dumps(trace, ensure_ascii=False, separators=(",", ":"))
            with _WRITE_LOCK, _TRACE_PATH.open("a", encoding="utf-8") as stream:
                stream.write(line + "\n")
        except OSError as exc:
            # Observability must never make an otherwise valid chat request fail.
            print(f"[trace] Could not write request trace: {type(exc).__name__}")


"""Bounded, process-local conversation storage for local/test chat sessions."""
from __future__ import annotations

import hashlib
import hmac
import secrets
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from .facts import reported_week


class ConversationNotFound(Exception):
    """The requested conversation is absent or is owned by someone else."""


class ConversationCapacityError(Exception):
    """The local conversation store reached its configured session limit."""


@dataclass
class ConversationSession:
    conversation_id: str
    owner_id: str
    guest_token_digest: str | None
    created_at: float
    updated_at: float
    turns: list[dict[str, Any]] = field(default_factory=list)
    first_turn: dict[str, Any] | None = None
    latest_week: tuple[str, str] | None = None
    responses: dict[str, dict[str, Any]] = field(default_factory=dict)
    lock: threading.RLock = field(default_factory=threading.RLock, repr=False)


class ConversationStore:
    """Keep short-lived server-visible history isolated by verified owner/capability."""

    def __init__(self, ttl_seconds: int = 1800, max_sessions: int = 1000, max_turns: int = 12) -> None:
        self.ttl_seconds = max(60, min(int(ttl_seconds), 86400))
        self.max_sessions = max(1, int(max_sessions))
        self.max_turns = max(1, int(max_turns))
        self._sessions: dict[str, ConversationSession] = {}
        self._revoked: dict[str, float] = {}
        self._lock = threading.RLock()

    @staticmethod
    def _digest(token: str) -> str:
        return hashlib.sha256(token.encode("utf-8")).hexdigest()

    def _expire_locked(self, now: float) -> None:
        expired = [key for key, value in self._sessions.items() if now - value.updated_at >= self.ttl_seconds]
        for key in expired:
            self._sessions.pop(key, None)
            # Prevent a stale browser capability from silently opening a new
            # empty session with the same ID immediately after expiry.
            self._revoked[key] = now
        self._revoked = {key: value for key, value in self._revoked.items() if now - value < self.ttl_seconds}

    def open(
        self,
        *,
        conversation_id: str | None,
        authenticated_subject: str | None,
        guest_token: str | None,
    ) -> tuple[ConversationSession, str | None]:
        """Open an owned conversation or create a new one. Returns a one-time guest token on create."""
        now = time.monotonic()
        with self._lock:
            self._expire_locked(now)
            if authenticated_subject and guest_token:
                raise ConversationNotFound("Mixed account and guest credentials are not accepted.")
            if conversation_id is None:
                if guest_token and not authenticated_subject:
                    raise ConversationNotFound("A guest capability requires a conversation ID.")
                if len(self._sessions) >= self.max_sessions:
                    raise ConversationCapacityError("Local conversation capacity reached.")
                conversation_id = str(uuid.uuid4())
                issued_guest_token = None if authenticated_subject else secrets.token_urlsafe(32)
                owner_id = f"account:{authenticated_subject}" if authenticated_subject else f"guest:{uuid.uuid4()}"
                session = ConversationSession(
                    conversation_id=conversation_id,
                    owner_id=owner_id,
                    guest_token_digest=self._digest(issued_guest_token) if issued_guest_token else None,
                    created_at=now,
                    updated_at=now,
                )
                self._sessions[conversation_id] = session
                return session, issued_guest_token

            conversation_id = str(conversation_id)
            if conversation_id in self._revoked:
                raise ConversationNotFound("Conversation not found.")
            session = self._sessions.get(conversation_id)
            if session is None:
                if len(self._sessions) >= self.max_sessions:
                    raise ConversationCapacityError("Local conversation capacity reached.")
                if authenticated_subject:
                    owner_id, token_digest = f"account:{authenticated_subject}", None
                else:
                    if not guest_token or len(guest_token) < 32:
                        raise ConversationNotFound("Conversation not found.")
                    owner_id, token_digest = f"guest:{uuid.uuid4()}", self._digest(guest_token)
                session = ConversationSession(
                    conversation_id=conversation_id,
                    owner_id=owner_id,
                    guest_token_digest=token_digest,
                    created_at=now,
                    updated_at=now,
                )
                self._sessions[conversation_id] = session
                return session, None
            if authenticated_subject:
                expected_owner = f"account:{authenticated_subject}"
                if session.owner_id != expected_owner:
                    raise ConversationNotFound("Conversation not found.")
            else:
                if session.guest_token_digest is None or not guest_token:
                    raise ConversationNotFound("Conversation not found.")
                if not hmac.compare_digest(session.guest_token_digest, self._digest(guest_token)):
                    raise ConversationNotFound("Conversation not found.")
            session.updated_at = now
            return session, None

    def history(self, session: ConversationSession) -> list[dict[str, Any]]:
        """Return a shallow copy of the most recent complete turns, never cross-session data."""
        with session.lock:
            turns = session.turns[-self.max_turns :]
            if session.first_turn and turns and session.first_turn["turn_id"] != turns[0]["turn_id"]:
                turns = [session.first_turn, *turns]
            result = [dict(turn) for turn in turns]
            if result and session.latest_week:
                result[-1]["session_latest_week"] = session.latest_week
            return result

    def is_active(self, session: ConversationSession) -> bool:
        """Return whether the exact session object is still registered."""
        with self._lock:
            return self._sessions.get(session.conversation_id) is session

    def cached_response(self, session: ConversationSession, client_request_id: str) -> dict[str, Any] | None:
        with session.lock:
            value = session.responses.get(client_request_id)
            return dict(value) if value is not None else None

    def append_turn(
        self,
        session: ConversationSession,
        *,
        client_request_id: str,
        user_text: str,
        assistant_text: str,
        response: dict[str, Any],
    ) -> dict[str, Any]:
        now = time.monotonic()
        with session.lock:
            if client_request_id in session.responses:
                return dict(session.responses[client_request_id])
            turn_id = str(uuid.uuid4())
            session.turns.append({
                "turn_id": turn_id,
                "client_request_id": client_request_id,
                "user_message_id": str(uuid.uuid4()),
                "assistant_message_id": str(uuid.uuid4()),
                "user": user_text,
                "assistant": assistant_text,
                "response_type": response.get("response_type", "answer"),
            })
            if week := reported_week(user_text, prior_week=session.latest_week is not None):
                session.latest_week = (week, turn_id)
            if session.first_turn is None:
                session.first_turn = session.turns[0]
            if len(session.turns) > self.max_turns:
                session.turns = session.turns[-self.max_turns :]
            stored_response = dict(response)
            stored_response["turn_id"] = turn_id
            stored_response["user_message_id"] = session.turns[-1]["user_message_id"]
            stored_response["assistant_message_id"] = session.turns[-1]["assistant_message_id"]
            session.responses[client_request_id] = stored_response
            if len(session.responses) > self.max_turns * 2:
                oldest = next(iter(session.responses))
                session.responses.pop(oldest, None)
            session.updated_at = now
            return dict(stored_response)

    def close(
        self,
        *,
        conversation_id: str,
        authenticated_subject: str | None,
        guest_token: str | None,
    ) -> bool:
        with self._lock:
            session = self._sessions.get(conversation_id)
        if session is None:
            return False
        with session.lock:
            with self._lock:
                if self._sessions.get(conversation_id) is not session:
                    return False
            if authenticated_subject:
                allowed = session.owner_id == f"account:{authenticated_subject}"
            else:
                allowed = bool(
                    guest_token and session.guest_token_digest and
                    hmac.compare_digest(session.guest_token_digest, self._digest(guest_token))
                )
            if not allowed:
                return False
            with self._lock:
                self._sessions.pop(conversation_id, None)
                self._revoked[conversation_id] = time.monotonic()
            return True

    def size(self) -> int:
        with self._lock:
            self._expire_locked(time.monotonic())
            return len(self._sessions)


def create_store_from_env() -> ConversationStore:
    import os
    return ConversationStore(
        ttl_seconds=int(os.getenv("CHAT_SESSION_TTL_SECONDS", "1800")),
        max_sessions=int(os.getenv("CHAT_SESSION_MAX_COUNT", "1000")),
        max_turns=int(os.getenv("CHAT_SESSION_MAX_TURNS", "12")),
    )

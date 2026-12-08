# -*- coding: utf-8 -*-
"""End-to-end local pipeline for the maternal-health RAG assistant."""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from threading import RLock

import torch

from retrieval.config import RetrievalConfig, default_retrieval_config
from retrieval.dense_retriever import DenseRetriever
from retrieval.fusion import HybridRetriever
from retrieval.reranker import Reranker
from retrieval.character_retriever import CharacterNgramRetriever
from retrieval.source_reference import chunk_matches_document_references, extract_document_references
from retrieval.sparse_retriever import SparseRetriever
from observability.trace import active, candidates as trace_candidates, event as trace_event
from safety import route_safety
from safety.education import safety_education
from generation.public_boundary import LIMIT, SOURCE_REPLY, asks_for_source, fold, publishable
from conversation.turn_plan import plan_turn
from conversation.context_recall import recall_user_context
from intents import classify_intent
from intents.tone_support import enforce_tone_acknowledgement, style_support_reply, tone_support_reply
from intents.maternal_scope import assess_safe_clarifying_question


@dataclass(frozen=True)
class FinalResponse:
    """User-facing answer."""

    answer: str
    refused: bool
    top_score: float
    chunks: list[str]
    contexts: list[dict]
    safety_level: str | None = None
    decision_reason: str | None = None
    safety_rule_ids: tuple[str, ...] = ()
    safety_source_ids: tuple[str, ...] = ()
    safety_rule_version: str | None = None
    safety_review_status: str | None = None
    response_type: str = "answer"
    evidence_status: str = "available"
    completion_status: str = "completed"
    verification_status: str = "not_verified"


class RAGPipeline:
    """Run local retrieval/reranking followed by OpenAI generation when grounded.
    
    Note: The RLock makes retrieval and reranking strictly sequential.
    """

    def __init__(self, project_root: Path) -> None:
        self.project_root = project_root
        self.retrieval_config: RetrievalConfig = default_retrieval_config(project_root)
        self.dense: DenseRetriever | None = None
        self.sparse: SparseRetriever | None = None
        self.hybrid: HybridRetriever | None = None
        self.character: CharacterNgramRetriever | None = None
        self.reranker: Reranker | None = None
        self._runtime_lock = RLock()

    def _vram_log(self, stage: str) -> None:
        """Write best-effort local GPU lifecycle diagnostics."""
        payload = {"stage": stage, "timestamp": time.time()}
        if torch.cuda.is_available():
            payload.update(
                {
                    "allocated_gb": round(torch.cuda.memory_allocated() / 1024**3, 3),
                    "reserved_gb": round(torch.cuda.memory_reserved() / 1024**3, 3),
                }
            )
        path = self.project_root / "logs" / "vram_lifecycle.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")

    def _ensure_retrievers(self) -> HybridRetriever:
        """Initialize the retrieval stack once and retain its resident embedder."""
        if self.dense is None or self.sparse is None or self.hybrid is None:
            self.dense = DenseRetriever(self.retrieval_config)
            self.sparse = SparseRetriever(self.retrieval_config)
            self.hybrid = HybridRetriever(self.dense, self.sparse, self.retrieval_config)
            self.character = CharacterNgramRetriever(self.sparse)
        return self.hybrid

    def warm_up(self) -> None:
        """Load resident retrieval and reranking models before serving."""
        with self._runtime_lock:
            self._ensure_retrievers()
            if self.dense is None:
                raise RuntimeError("Dense retriever không được khởi tạo khi warm-up.")
            self._vram_log("before_embedding_warmup")
            self.dense.embedder.encode(["chăm sóc thai kỳ"], is_query=True)
            self._vram_log("after_embedding_warmup")
            self._ensure_reranker()
            
            # Dummy rerank để làm nóng CUDA
            from retrieval.base import RetrievedChunk
            dummy_candidates = [RetrievedChunk(chunk_id="dummy", text="dummy text", score=1.0, source_type="dense")]
            self.reranker.rerank("dummy query", dummy_candidates, 1)
            
            self._vram_log("after_reranker_warmup")

        # Do not send a billable generation request during startup. The OpenAI
        # client is created lazily on the first grounded answer.
        from generation.generator import get_model, is_configured

        if is_configured():
            print(f"[Generation] provider=openai; model={get_model()}; configured=true; provider=not_probed")
        else:
            print(
                "[Warn] OPENAI_API_KEY is not configured. Copy .env.example to .env "
                "and add the API key before asking a question that needs generation."
            )

    def _ensure_reranker(self) -> Reranker:
        """Initialize the reranker once and keep it resident."""
        if self.reranker is None:
            self.reranker = Reranker(self.retrieval_config)
        return self.reranker

    @staticmethod
    def _log_timing(stage: str, seconds: float) -> None:
        """Print one concise, comparable runtime timing entry."""
        print(f"[Timing] {stage}={seconds:.3f}s")



    def answer_query(
        self,
        raw_query: str,
        conversation_history: list[dict] | None = None,
    ) -> FinalResponse:
        """Answer one query through local hybrid retrieval and generation."""
        total_start = time.perf_counter()
        if not raw_query or not raw_query.strip():
            raise ValueError("query không được rỗng")

        # Obvious danger signals must not depend on Qdrant, reranking or OpenAI.
        all_history = conversation_history or []
        history = all_history if len(all_history) <= 8 else [all_history[0], *all_history[-7:]]
        prior_user_messages = [
            str(turn.get("user", "")) for turn in history if turn.get("user")
        ]
        safety = route_safety(raw_query, tuple(prior_user_messages))
        safety_from_history = safety is not None and route_safety(raw_query) is None
        if safety is not None:
            if active():
                trace_event(
                    "safety_router_decision",
                    level=safety.level,
                    reason=safety.reason,
                    rule_ids=list(safety.rule_ids),
                    source_ids=list(safety.source_ids),
                    rule_version=safety.rule_version,
                    review_status=safety.review_status,
                    retrieval_skipped=True,
                    generation_skipped=True,
                    context_used=safety_from_history,
                    history_turn_count=len(history),
                )
                trace_event("pipeline_answer_ready", refused=False, answer=safety.answer, response_type="safety_alert", evidence_status="not_applicable", completion_status="completed", verification_status="not_verified", context_count=0, total_seconds=time.perf_counter() - total_start)
            self._log_timing("end_to_end", time.perf_counter() - total_start)
            return FinalResponse(
                answer=safety.answer,
                refused=False,
                top_score=0.0,
                chunks=[],
                contexts=[],
                safety_level=safety.level,
                decision_reason=safety.reason,
                safety_rule_ids=safety.rule_ids,
                safety_source_ids=safety.source_ids,
                safety_rule_version=safety.rule_version,
                safety_review_status=safety.review_status,
                response_type="safety_alert",
                evidence_status="not_applicable",
                completion_status="completed",
                verification_status="not_verified",
            )

        if asks_for_source(raw_query):
            return FinalResponse(SOURCE_REPLY, False, 0.0, [], [], response_type="source_boundary")

        guidance = safety_education(raw_query)
        if guidance is not None:
            trace_event("safety_education", topic=guidance.topic, source_url=guidance.source_url)
            return FinalResponse(
                guidance.answer, False, 0.0, [], [],
                response_type="answer", evidence_status="available",
                safety_review_status="CLINICAL_REVIEW_PENDING",
            )

        plan = plan_turn(raw_query, all_history)
        if plan.answer is not None:
            trace_event("conversation_task", task=plan.kind, retrieval_skipped=True)
            return FinalResponse(plan.answer, False, 0.0, [], [], response_type=plan.kind)
        raw_query = plan.query
        retrieval_query = plan.retrieval_query or raw_query
        if plan.kind == "corrected_answer":
            # Avoid sending the superseded week in the generation history.
            history = []

        # Explicit user-history recall does not require medical retrieval. It
        # may quote only earlier user messages; the safety router above keeps
        # emergency handling ahead of this conversational convenience path.
        recalled_context = recall_user_context(raw_query, history)
        if recalled_context is not None:
            if active():
                trace_event(
                    "conversation_context_recalled",
                    history_turn_count=len(history),
                    answer_chars=len(recalled_context),
                    answer_sha256=hashlib.sha256(recalled_context.encode("utf-8")).hexdigest(),
                    retrieval_skipped=True,
                    generation_skipped=True,
                    user_messages_only=True,
                )
                trace_event(
                    "pipeline_answer_ready",
                    refused=False,
                    answer=recalled_context,
                    response_type="conversation_context",
                    evidence_status="user_reported_context",
                    completion_status="completed",
                    verification_status="not_verified",
                    context_count=0,
                    total_seconds=time.perf_counter() - total_start,
                )
            self._log_timing("end_to_end", time.perf_counter() - total_start)
            return FinalResponse(
                answer=recalled_context,
                refused=False,
                top_score=0.0,
                chunks=[],
                contexts=[],
                decision_reason="quoted_user_report_only",
                response_type="conversation_context",
                evidence_status="user_reported_context",
                completion_status="completed",
                verification_status="not_verified",
            )

        # Safety and explicit conversation recall remain ahead of intent routing.
        # Ambiguous inputs and mixed medical questions continue through RAG.
        intent = classify_intent(raw_query)
        if active():
            trace_event(
                "intent_router_decision",
                primary_intent=intent.primary,
                secondary_intents=list(intent.secondary),
                confidence=intent.confidence,
                reason=intent.reason,
                retrieval_skipped=intent.skip_retrieval,
                generation_skipped=intent.skip_retrieval,
            )
        explicit_content = (
            plan.kind in {"follow_up", "corrected_answer"}
            or bool(plan.scope)
            or bool(plan.presentation.layout) and bool(re.search(
                r"\b(thai|mang thai|so sinh|sau sinh|tranh thai|dinh duong)\b", fold(raw_query)
            ))
        )
        if intent.skip_retrieval and not explicit_content:
            if intent.primary.startswith("social_") or intent.primary == "social":
                social_replies = {
                    "social_greeting": "Chào bạn! Mình có thể giúp bạn tìm hiểu về thai kỳ, sau sinh và chăm sóc trẻ sơ sinh.",
                    "social_gratitude": "Không có gì. Nếu bạn còn câu hỏi, mình sẵn sàng hỗ trợ.",
                    "social_farewell": "Tạm biệt bạn, chúc bạn một ngày tốt lành!",
                    "social_acknowledgement": "Ừ, nếu có câu hỏi khác bạn cứ nhắn nhé.",
                    "social": "Mình sẵn sàng hỗ trợ bạn. Bạn muốn hỏi điều gì?",
                }
                if re.search(r"\bchuc (?:ban )?ngu ngon\b", fold(raw_query)):
                    answer = "Chúc bạn ngủ ngon nhé! Cảm ơn bạn đã trò chuyện với mình."
                else:
                    answer = social_replies.get(intent.primary, social_replies["social"])
                response_type = "social_response"
            elif intent.primary == "social_smalltalk":
                answer = "Mình là trợ lý ảo, sẵn sàng hỗ trợ bạn bằng tiếng Việt về thai kỳ, sau sinh và chăm sóc trẻ sơ sinh. Bạn muốn hỏi điều gì?"
                response_type = "social_response"
            elif intent.primary == "tone_only":
                answer = tone_support_reply(raw_query)
                response_type = "tone_support"
            elif intent.primary == "style_request":
                answer = style_support_reply(raw_query)
                response_type = "tone_support"
            else:
                answer = "Mình có thể giúp bạn tìm hiểu về thai kỳ, sau sinh và chăm sóc trẻ sơ sinh. Chủ đề này nằm ngoài phạm vi mình hỗ trợ."
                response_type = "out_of_scope"
            if active():
                trace_event(
                    "pipeline_answer_ready",
                    refused=False,
                    answer=answer,
                    response_type=response_type,
                    decision_reason=intent.reason,
                    evidence_status="not_applicable",
                    completion_status="completed",
                    verification_status="not_verified",
                    context_count=0,
                    total_seconds=time.perf_counter() - total_start,
                )
            self._log_timing("end_to_end", time.perf_counter() - total_start)
            return FinalResponse(
                answer=answer,
                refused=False,
                top_score=0.0,
                chunks=[],
                contexts=[],
                decision_reason=intent.reason,
                response_type=response_type,
                evidence_status="not_applicable",
                completion_status="completed",
                verification_status="not_verified",
            )

        lock_start = time.perf_counter()
        with self._runtime_lock:
            lock_wait = time.perf_counter() - lock_start
            self._log_timing("runtime_lock_wait", lock_wait)
            if active():
                trace_event("pipeline_lock_acquired", lock_wait_seconds=lock_wait)
            hybrid = self._ensure_retrievers()
            retrieval_start = time.perf_counter()
            self._vram_log("before_embedding_request")
            candidates = hybrid.retrieve(retrieval_query, self.retrieval_config.candidate_pool_top_k)
            from retrieval.query_expansion import retrieval_query_variants

            query_variants = retrieval_query_variants(retrieval_query)
            existing_ids = {str(chunk.chunk_id) for chunk in candidates}
            variant_added_candidates = []
            variant_hashes = []
            for variant in query_variants:
                variant_hash = hashlib.sha256(variant.encode("utf-8")).hexdigest()
                variant_hashes.append(variant_hash)
                variant_results = hybrid.retrieve(
                    variant,
                    self.retrieval_config.candidate_pool_top_k,
                )
                for chunk in variant_results:
                    chunk_id = str(chunk.chunk_id)
                    if chunk_id in existing_ids:
                        continue
                    chunk.metadata["_retrieval_query_variant_sha256"] = variant_hash
                    variant_added_candidates.append(chunk)
                    existing_ids.add(chunk_id)
            candidates.extend(variant_added_candidates)
            if active():
                trace_event(
                    "retrieval_query_expansion",
                    variant_count=len(query_variants),
                    variant_hashes=variant_hashes,
                    added_candidate_count=len(variant_added_candidates),
                    original_query_preserved=True,
                    variants_used_for_generation=False,
                )
            if self.character is None:
                raise RuntimeError("Character n-gram retriever chưa được khởi tạo.")
            character_candidates = self.character.retrieve(
                retrieval_query,
                self.retrieval_config.candidate_pool_top_k,
            )
            existing_ids = {str(chunk.chunk_id) for chunk in candidates}
            added_character_candidates = [
                chunk for chunk in character_candidates if str(chunk.chunk_id) not in existing_ids
            ]
            candidates.extend(added_character_candidates)
            source_references = extract_document_references(raw_query)
            if source_references:
                candidate_count_before_source_filter = len(candidates)
                candidates = [
                    chunk for chunk in candidates
                    if chunk_matches_document_references(chunk, source_references)
                ]
                if active():
                    trace_event(
                        "retrieval_source_reference_filter",
                        requested_document_numbers=list(source_references),
                        candidate_count_before=candidate_count_before_source_filter,
                        candidate_count_after=len(candidates),
                        matched_source_files=sorted({
                            str(chunk.metadata.get("source_file") or chunk.metadata.get("source") or "")
                            for chunk in candidates
                        }),
                    )
            if active():
                trace_event(
                    "retrieval_character_candidates",
                    count=len(character_candidates),
                    added_count=len(added_character_candidates),
                    candidates=trace_candidates(character_candidates),
                )
            self._vram_log("after_embedding_request")
            self._log_timing("hybrid_retrieval", time.perf_counter() - retrieval_start)
            if active():
                trace_event("retrieval_completed", seconds=time.perf_counter() - retrieval_start, candidate_count=len(candidates))

            candidates = [chunk for chunk in candidates if publishable(chunk.metadata or {})]
            reranker_start = time.perf_counter()
            ranked = self._ensure_reranker().rerank(retrieval_query, candidates, self.retrieval_config.final_top_k)
            self._log_timing("reranker_total", time.perf_counter() - reranker_start)
            if active():
                trace_event("reranker_completed", seconds=time.perf_counter() - reranker_start, selected=trace_candidates(ranked))

        self._log_timing("end_to_end_retrieval", time.perf_counter() - total_start)
        
        answer_text = LIMIT
        refused = True
        response_type = "retrieval_empty"
        decision_reason = "retrieval_empty"
        evidence_status = "missing"
        completion_status = "not_called"
        top_score = 0.0
        chunks = []
        contexts = []
        source_references = extract_document_references(raw_query)

        if ranked:
            top_score = ranked[0].score
            chunks = [c.chunk_id for c in ranked]
            contexts = [
                {"chunk_id": c.chunk_id, "text": c.text, "score": c.score, "metadata": dict(c.metadata or {})}
                for c in ranked
            ]

            if not any(isinstance(item.get("text"), str) and item["text"].strip() for item in contexts):
                refused = True
                response_type = "missing_context"
                decision_reason = "retrieved_context_empty"
                evidence_status = "missing"
                completion_status = "not_called"
                if active():
                    trace_event("pipeline_decision", reason="retrieved_context_empty", openai_called=False)
            else:
                candidate_eligible = top_score >= self.retrieval_config.ood_threshold
                direct_generation_threshold = getattr(
                    self.retrieval_config,
                    "direct_generation_threshold",
                    self.retrieval_config.ood_threshold,
                )
                should_generate = candidate_eligible and top_score >= direct_generation_threshold
                decision_reason = "evidence_threshold_met" if should_generate else "below_threshold"
                if top_score < direct_generation_threshold:
                    from generation.evidence_guard import verify_evidence

                    audit = verify_evidence(retrieval_query, contexts)
                    if active():
                        parsed_audit = audit.get("parsed_response")
                        trace_fields = {
                            "status": audit.get("status"),
                            "model": audit.get("model"),
                            "accepted": audit.get("accepted", False),
                            "elapsed_seconds": audit.get("elapsed_seconds"),
                            "error_category": audit.get("error_category"),
                            "incomplete_reason": audit.get("incomplete_reason"),
                            "attempt_count": audit.get("attempt_count", 1),
                            "usage": audit.get("usage"),
                            "requested_facet_count": len(parsed_audit.get("requested_facets", []))
                            if isinstance(parsed_audit, dict) and isinstance(parsed_audit.get("requested_facets"), list)
                            else None,
                            "missing_facet_count": len(parsed_audit.get("missing_facets", []))
                            if isinstance(parsed_audit, dict) and isinstance(parsed_audit.get("missing_facets"), list)
                            else None,
                            "quote_checks": [
                                {
                                    "chunk_id": check.get("chunk_id"),
                                    "chunk_id_in_selected_context": check.get("chunk_id_in_selected_context"),
                                    "exact_substring": check.get("exact_substring"),
                                    "quote_chars": len(check.get("quote", "")),
                                    "quote_sha256": hashlib.sha256(str(check.get("quote", "")).encode("utf-8")).hexdigest(),
                                }
                                for check in audit.get("quote_checks", [])
                            ],
                        }
                        capture_context = os.getenv("RAG_TRACE_CAPTURE_CONTEXT", "").strip().lower() in {
                            "1", "true", "yes", "on"
                        }
                        if capture_context:
                            trace_fields.update({
                                "capture_mode": "local_test_exact_evidence_guard",
                                "request_instructions": audit.get("request_instructions"),
                                "request_input": audit.get("request_input"),
                                "raw_response_text": audit.get("raw_response_text"),
                                "parsed_response": parsed_audit,
                            })
                        trace_event("evidence_guard_completed", **trace_fields)
                    should_generate = bool(audit.get("accepted"))
                    if should_generate:
                        decision_reason = (
                            "below_threshold_facet_verified"
                            if not candidate_eligible
                            else "threshold_band_facet_verified"
                        )
                    elif candidate_eligible:
                        decision_reason = "evidence_audit_rejected"
                if not should_generate:
                    refused = True
                    evidence_status = "insufficient"
                    clarification, clarification_validation_reason = assess_safe_clarifying_question(
                        raw_query,
                        audit.get("parsed_response"),
                    )
                    if clarification:
                        response_type = "clarification"
                        decision_reason = "below_threshold_clarification"
                        answer_text = clarification
                    else:
                        response_type = "below_threshold"
                        decision_reason = "below_threshold"
                        answer_text = LIMIT
                    if active():
                        trace_event(
                            "pipeline_decision",
                            reason=decision_reason,
                            threshold=self.retrieval_config.ood_threshold,
                            top_score=top_score,
                            openai_called=False,
                            evidence_guard_called=True,
                            generation_skipped=True,
                            clarification_returned=bool(clarification),
                            clarification_candidate_present=bool(
                                isinstance(audit.get("parsed_response"), dict)
                                and audit["parsed_response"].get("clarifying_question")
                            ),
                            clarification_validation_reason=clarification_validation_reason,
                        )
                else:
                    refused = False
                    response_type = "answer"
                    evidence_status = "available"
                    if active():
                        trace_event(
                            "pipeline_decision",
                            reason=decision_reason,
                            threshold=self.retrieval_config.ood_threshold,
                            top_score=top_score,
                            openai_called=True,
                        )
                        trace_event("generation_context_selected", contexts_for_generation=contexts)
                    gen_start = time.perf_counter()
                    from generation.generator import GenerationIncompleteError, generate
                    try:
                        generation = generate(
                            raw_query,
                            contexts,
                            history,
                            tone_acknowledgement=intent.tone_acknowledgement,
                            style_request="style_request" in intent.secondary,
                            presentation=" ".join(filter(None, (plan.presentation.instructions(), plan.scope))),
                        )
                        answer_text = generation.answer
                        completion_status = generation.completion_status
                        if generation.refusal_detected:
                            answer_text = "Mình chưa thể trả lời phần này một cách chắc chắn. Nếu bạn cần quyết định chăm sóc sức khỏe, hãy trao đổi với bác sĩ."
                            response_type = "generator_refusal"
                            decision_reason = "provider_refusal"
                            refused = True
                            evidence_status = "insufficient"
                    except GenerationIncompleteError as exc:
                        answer_text = "Mình chưa gửi được câu trả lời hoàn chỉnh. Bạn có thể thử lại."
                        response_type = "provider_incomplete"
                        decision_reason = exc.reason
                        evidence_status = "incomplete"
                        completion_status = "incomplete"
                        refused = True
                    self._log_timing("generation_total", time.perf_counter() - gen_start)

        if intent.tone_acknowledgement:
            answer_text = enforce_tone_acknowledgement(raw_query, answer_text)

        self._log_timing("end_to_end", time.perf_counter() - total_start)

        if active():
            if not ranked:
                trace_event(
                    "pipeline_decision",
                    reason=decision_reason if source_references else "no_reranked_candidates",
                    openai_called=False,
                )
            trace_event("pipeline_answer_ready", refused=refused, answer=answer_text, response_type=response_type, decision_reason=decision_reason, evidence_status=evidence_status, completion_status=completion_status, verification_status="not_verified", context_count=len(contexts), total_seconds=time.perf_counter() - total_start)

        return FinalResponse(
            answer=answer_text,
            refused=refused,
            top_score=top_score,
            chunks=chunks,
            contexts=contexts,
            decision_reason=decision_reason,
            response_type=response_type,
            evidence_status=evidence_status,
            completion_status=completion_status,
            verification_status="not_verified",
        )

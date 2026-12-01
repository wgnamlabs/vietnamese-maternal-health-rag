"""Cross-encoder reranking for retrieval candidates."""

from __future__ import annotations

import gc
import re
import time

import torch
from sentence_transformers import CrossEncoder

from .base import RetrievedChunk
from .config import RetrievalConfig
from observability.trace import active, candidates as trace_candidates, event as trace_event


def _gpu_memory(tag: str) -> None:
    """Log PyTorch CUDA allocation for lifecycle auditing."""
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / (1024**3)
        reserved = torch.cuda.memory_reserved() / (1024**3)
        print(f"[Reranker] {tag}: allocated={allocated:.2f}GB reserved={reserved:.2f}GB")


def _reranker_text(text: str) -> str:
    """Make Markdown table header-to-cell relationships explicit for scoring.

    The returned text is used only as cross-encoder input. Original chunk text
    remains unchanged for generation, citation mapping, and user-visible source.
    """
    lines = str(text).splitlines()
    output: list[str] = []
    index = 0
    while index < len(lines):
        if not lines[index].strip().startswith("|"):
            output.append(lines[index])
            index += 1
            continue

        rows: list[list[str]] = []
        while index < len(lines) and lines[index].strip().startswith("|"):
            cells = [cell.strip() for cell in lines[index].strip().strip("|").split("|")]
            is_separator = bool(cells) and all(
                re.fullmatch(r":?-{2,}:?", cell.replace(" ", "")) for cell in cells
            )
            if cells and not is_separator:
                rows.append(cells)
            index += 1

        if len(rows) < 2:
            output.extend(" | ".join(row) for row in rows)
            continue

        headers = rows[0]
        output.append("Markdown table rows (column labels preserved):")
        for row in rows[1:]:
            if len(row) == len(headers):
                output.append(
                    "Row: " + "; ".join(f"{header}: {value}" for header, value in zip(headers, row))
                )
            else:
                output.append("Row: " + "; ".join(row))
    return "\n".join(output)


class Reranker:
    """Rerank candidate chunks with a multilingual cross-encoder."""

    def __init__(
        self,
        config: RetrievalConfig,
        model: CrossEncoder | None = None,
    ) -> None:
        self.config = config
        device = config.reranker_device
        if device == "cuda" and not torch.cuda.is_available():
            print("[Reranker] CUDA không khả dụng, chuyển sang CPU.")
            device = "cpu"
        self.device = device
        load_start = time.perf_counter()
        kwargs = {}
        if device == "cuda":
            kwargs["automodel_args"] = {"torch_dtype": torch.float16}
        self.model = model or CrossEncoder(
            config.reranker_model_name,
            device=device,
            max_length=1024,
            **kwargs
        )
        self.load_seconds = time.perf_counter() - load_start
        print(
            f"[Reranker] device={self.device}; load={self.load_seconds:.3f}s; "
            "resident=true"
        )
        if self.device == "cuda":
            _gpu_memory("after_load")
        else:
            print(
                "[Reranker] CPU mode; GPU memory shown by the embedder remains "
                "allocated to the resident embedding model."
            )

    def unload(self) -> None:
        """Release model, Python references and CUDA allocator memory."""
        _gpu_memory("before_unload")
        model = self.model
        self.model = None
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        _gpu_memory("after_unload")

    def rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        top_k: int,
    ) -> list[RetrievedChunk]:
        """Rerank candidate pool and overwrite scores with cross-encoder scores."""
        if not query or not query.strip():
            raise ValueError("query không được rỗng")
        if top_k <= 0:
            raise ValueError("top_k phải > 0")
        if not chunks:
            return []

        pairs = [(query, _reranker_text(chunk.text)) for chunk in chunks]
        inference_start = time.perf_counter()
        scores = self.model.predict(
            pairs,
            batch_size=self.config.reranker_batch_size,
            show_progress_bar=False,
        )
        if self.device == "cuda":
            torch.cuda.synchronize()
        inference_seconds = time.perf_counter() - inference_start
        if active():
            trace_event(
                "retrieval_reranker_scored",
                candidate_count=len(chunks),
                top_k=top_k,
                inference_seconds=inference_seconds,
                candidates=[
                    {"rank": rank, "chunk_id": str(chunk.chunk_id), "score": float(score)}
                    for rank, (chunk, score) in enumerate(zip(chunks, scores), start=1)
                ],
            )
        print(
            f"[Reranker] device={self.device}; candidates={len(chunks)}; "
            f"inference={inference_seconds:.3f}s"
        )
        scored = []
        for chunk, score in zip(chunks, scores):
            chunk.score = float(score)
            scored.append(chunk)
        scored.sort(key=lambda item: (-item.score, item.chunk_id))
        for result in scored:
            result.metadata["_timing"] = {
                **result.metadata.get("_timing", {}),
                "reranker_load_seconds": self.load_seconds,
                "reranker_inference_seconds": inference_seconds,
            }
        if active():
            trace_event("retrieval_reranker_selected", candidates=trace_candidates(scored[:top_k]))
        return scored[:top_k]

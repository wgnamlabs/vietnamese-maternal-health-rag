"""Configuration for online retrieval experiments."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from indexing.embedding import EmbedderConfig, SELECTED_EMBEDDER_CONFIG
from indexing.vector_store import QdrantStoreConfig


@dataclass
class RetrievalConfig:
    """Central configuration for the selected retrieval baseline."""

    qdrant: QdrantStoreConfig = field(default_factory=QdrantStoreConfig)
    embedder: EmbedderConfig = field(
        default_factory=lambda: EmbedderConfig(
            **SELECTED_EMBEDDER_CONFIG.__dict__
        )
    )
    bm25_path: Path = Path("data/vector_db/bm25_index.pkl")
    dense_top_k: int = 30
    sparse_top_k: int = 30
    # Frozen after DEV retrieval tuning:
    # Dense/BM25 top-30 each -> RRF candidate pool top-30 -> reranker -> final top-5.
    candidate_pool_top_k: int = 30
    final_top_k: int = 5
    rrf_k: int = 60
    reranker_model_name: str = "BAAI/bge-reranker-v2-m3"
    # Embedding query encoding runs on CPU; reserve GPU for the reranker.
    reranker_device: str = "cuda"
    reranker_batch_size: int = 16
    # DEV-calibrated candidate boundary; see G5 iteration 15 threshold sweep.
    # Keep the exact evidence guard for lower-scoring retrieved contexts.
    ood_threshold: float = 0.25
    # Scores in the DEV separation band still require exact-facet verification
    # before generation to protect population and condition boundaries.
    direct_generation_threshold: float = 0.30

    def __post_init__(self) -> None:
        for name in (
            "dense_top_k",
            "sparse_top_k",
            "candidate_pool_top_k",
            "final_top_k",
            "rrf_k",
            "reranker_batch_size",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} phải > 0")
        if self.final_top_k > self.candidate_pool_top_k:
            raise ValueError(
                "final_top_k không được lớn hơn candidate_pool_top_k."
            )
        if not 0.0 < self.ood_threshold <= self.direct_generation_threshold <= 1.0:
            raise ValueError("retrieval thresholds must satisfy 0 < ood_threshold <= direct_generation_threshold <= 1")


def default_retrieval_config(project_root: Optional[Path] = None) -> RetrievalConfig:
    """Create production retrieval config rooted at the project directory."""
    root = project_root or Path.cwd()
    return RetrievalConfig(
        qdrant=QdrantStoreConfig(),
        bm25_path=root / "data" / "vector_db" / "bm25_index.pkl",
    )

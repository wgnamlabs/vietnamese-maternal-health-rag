"""Conservative, source-traceable pre-retrieval safety routing."""

from .router import SafetyDecision, route_safety

__all__ = ["SafetyDecision", "route_safety"]

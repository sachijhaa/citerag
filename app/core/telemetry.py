"""Per-request telemetry, token/cost tracking, and percentile helpers."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

# Free-tier / reference pricing per 1K tokens (USD) for cost estimation
PROVIDER_COST_PER_1K: dict[str, tuple[float, float]] = {
    "extractive": (0.0, 0.0),
    "ollama": (0.0, 0.0),
    "gemini": (0.00010, 0.00040),
    "groq": (0.00005, 0.00010),
    "openai": (0.00015, 0.00060),
}


@dataclass
class StageTiming:
    stage: str
    duration_ms: float
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "duration_ms": round(self.duration_ms, 2),
            "detail": self.detail,
        }


@dataclass
class RequestTelemetry:
    started_at: float = field(default_factory=time.perf_counter)
    stages: list[StageTiming] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    model_calls: int = 0
    provider: str = "extractive"
    cache_hits: int = 0

    def record_stage(self, stage: str, duration_ms: float, detail: str = "") -> None:
        self.stages.append(StageTiming(stage=stage, duration_ms=duration_ms, detail=detail))

    def add_llm_usage(
        self,
        input_tokens: int,
        output_tokens: int,
        provider: str,
        cached: bool = False,
    ) -> None:
        self.provider = provider
        if cached:
            self.cache_hits += 1
        else:
            self.model_calls += 1
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def estimated_cost_usd(self) -> float:
        in_rate, out_rate = PROVIDER_COST_PER_1K.get(self.provider, (0.0, 0.0))
        return round((self.input_tokens / 1000.0) * in_rate + (self.output_tokens / 1000.0) * out_rate, 6)

    @property
    def total_latency_ms(self) -> float:
        return round((time.perf_counter() - self.started_at) * 1000.0, 2)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_latency_ms": self.total_latency_ms,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "model_calls": self.model_calls,
            "cache_hits": self.cache_hits,
            "provider": self.provider,
            "estimated_cost_usd": self.estimated_cost_usd,
            "stages": [s.to_dict() for s in self.stages],
        }


def percentile(values: list[float], p: float) -> float:
    """Compute percentile (0..100) using linear interpolation."""
    if not values:
        return 0.0
    ordered = sorted(values)
    k = (len(ordered) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return round(ordered[int(k)], 2)
    return round(ordered[f] * (c - k) + ordered[c] * (k - f), 2)

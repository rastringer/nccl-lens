"""Shared fixtures: build small, hand-crafted v2 traces for analyzer tests."""

from __future__ import annotations

import json
from collections.abc import Callable

import pytest
from nccl_lens.trace import SCHEMA_VERSION, TraceRecord, load_trace

MIB = 1024 * 1024


def _make_rows(
    *,
    world: int = 4,
    iters: int = 6,
    baseline_us: float = 3000.0,
    arrive: Callable[[int, int], float] | None = None,
    service_extra: Callable[[int], float] | None = None,
    op: str = "all_reduce",
    nbytes: int = 16 * MIB,
    run_id: str = "test-run",
    warmup_iters: int = 0,
    residual_us: float = 0.0,
    start_us: float = 1_000_000.0,
) -> list[dict]:
    """Build trace records as raw dicts.

    arrive(i, r): microseconds added to rank r's arrival in iteration i.
    service_extra(i): microseconds added to the collective's completion in iteration i.
    """
    rows: list[dict] = []
    for i in range(iters):
        lateness = [arrive(i, r) if arrive else 0.0 for r in range(world)]
        extra = service_extra(i) if service_extra else 0.0
        last_arrival = max(lateness)
        base_t = start_us + i * 10_000.0
        for r in range(world):
            rows.append(
                {
                    "schema": SCHEMA_VERSION,
                    "run_id": run_id,
                    "rank": r,
                    "world_size": world,
                    "iter": i,
                    "call": 0,
                    "op": op,
                    "bytes": nbytes,
                    "warmup": i < warmup_iters,
                    "t_arrive_us": base_t + lateness[r],
                    "t_end_us": base_t + last_arrival + baseline_us + extra,
                    "clock_residual_us": residual_us,
                }
            )
    return rows


@pytest.fixture
def make_rows() -> Callable[..., list[dict]]:
    return _make_rows


@pytest.fixture
def load_rows(tmp_path):
    """Write raw dict rows to JSONL and load them through the real parser."""

    def _load(rows: list[dict]) -> list[TraceRecord]:
        path = tmp_path / "trace.jsonl"
        path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
        return load_trace(path)

    return _load

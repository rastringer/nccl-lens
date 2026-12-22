"""nccl-lens trace format v2: parsing and validation.

A trace is JSON Lines with one record per ``(run, iteration, call, op, rank)``.
All timestamps are microseconds on a single shared, monotonic clock (see
``docs/trace-format.md`` for the full contract).
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "nccl-lens.trace/v2"


class TraceError(ValueError):
    """A malformed trace. The message names the offending line or group when known."""


@dataclass(frozen=True, slots=True)
class TraceRecord:
    """One rank's timing for one collective call.

    ``t_arrive_us`` is when the rank's stream is *ready to execute* the
    collective (not when the host enqueued it), ``t_end_us`` is when the
    collective completes on that rank. Both must come from the same
    cross-rank aligned clock.
    """

    run_id: str
    rank: int
    world_size: int
    iter: int
    op: str
    bytes: int
    t_arrive_us: float
    t_end_us: float
    t_start_us: float | None = None
    call: int = 0
    warmup: bool = False
    host: str | None = None
    device: int | None = None
    clock_domain: str = "host:aligned"
    clock_residual_us: float = 0.0


def _require(data: Mapping[str, Any], key: str, line_no: int) -> Any:
    if key not in data:
        raise TraceError(f"line {line_no}: missing required field '{key}'")
    return data[key]


def _as_str(value: Any, key: str, line_no: int) -> str:
    if not isinstance(value, str) or not value:
        raise TraceError(f"line {line_no}: '{key}' must be a non-empty string, got {value!r}")
    return value


def _as_int(value: Any, key: str, line_no: int, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TraceError(f"line {line_no}: '{key}' must be an integer, got {value!r}")
    if minimum is not None and value < minimum:
        raise TraceError(f"line {line_no}: '{key}' must be >= {minimum}, got {value}")
    return value


def _as_float(value: Any, key: str, line_no: int) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TraceError(f"line {line_no}: '{key}' must be a number, got {value!r}")
    return float(value)


def record_from_dict(data: Any, line_no: int) -> TraceRecord:
    """Validate one decoded JSON value and build a :class:`TraceRecord`.

    Unknown fields are ignored so older readers can still consume traces that
    carry fields added by newer writers.
    """
    if not isinstance(data, dict):
        raise TraceError(f"line {line_no}: expected a JSON object, got {type(data).__name__}")

    schema = data.get("schema")
    if schema != SCHEMA_VERSION:
        raise TraceError(
            f"line {line_no}: unsupported schema {schema!r}; expected {SCHEMA_VERSION!r}"
        )

    rank = _as_int(_require(data, "rank", line_no), "rank", line_no, minimum=0)
    world_size = _as_int(_require(data, "world_size", line_no), "world_size", line_no, minimum=1)
    if rank >= world_size:
        raise TraceError(f"line {line_no}: rank {rank} is out of range for world_size {world_size}")

    t_arrive = _as_float(_require(data, "t_arrive_us", line_no), "t_arrive_us", line_no)
    t_end = _as_float(_require(data, "t_end_us", line_no), "t_end_us", line_no)
    if t_end < t_arrive:
        raise TraceError(
            f"line {line_no}: t_end_us ({t_end}) is earlier than t_arrive_us ({t_arrive})"
        )

    t_start: float | None = None
    if data.get("t_start_us") is not None:
        t_start = _as_float(data["t_start_us"], "t_start_us", line_no)
        if not (t_arrive <= t_start <= t_end):
            raise TraceError(
                f"line {line_no}: t_start_us ({t_start}) must lie between "
                f"t_arrive_us ({t_arrive}) and t_end_us ({t_end})"
            )

    warmup = data.get("warmup", False)
    if not isinstance(warmup, bool):
        raise TraceError(f"line {line_no}: 'warmup' must be a boolean, got {warmup!r}")

    host = data.get("host")
    if host is not None and not isinstance(host, str):
        raise TraceError(f"line {line_no}: 'host' must be a string, got {host!r}")

    device = data.get("device")
    if device is not None:
        device = _as_int(device, "device", line_no, minimum=0)

    residual = _as_float(data.get("clock_residual_us", 0.0), "clock_residual_us", line_no)
    if residual < 0:
        raise TraceError(f"line {line_no}: 'clock_residual_us' must be >= 0, got {residual}")

    return TraceRecord(
        run_id=_as_str(_require(data, "run_id", line_no), "run_id", line_no),
        rank=rank,
        world_size=world_size,
        iter=_as_int(_require(data, "iter", line_no), "iter", line_no, minimum=0),
        call=_as_int(data.get("call", 0), "call", line_no, minimum=0),
        op=_as_str(_require(data, "op", line_no), "op", line_no),
        bytes=_as_int(_require(data, "bytes", line_no), "bytes", line_no, minimum=1),
        warmup=warmup,
        t_arrive_us=t_arrive,
        t_start_us=t_start,
        t_end_us=t_end,
        host=host,
        device=device,
        clock_domain=_as_str(data.get("clock_domain", "host:aligned"), "clock_domain", line_no),
        clock_residual_us=residual,
    )


def parse_jsonl(text: str) -> list[TraceRecord]:
    """Parse JSON Lines text into records. Blank lines are ignored."""
    records: list[TraceRecord] = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            data = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise TraceError(f"line {line_no}: invalid JSON: {exc.msg}") from exc
        records.append(record_from_dict(data, line_no))
    return records


def load_trace(path: str | Path) -> list[TraceRecord]:
    """Read and parse a trace file."""
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise TraceError(f"cannot read {path}: {exc.strerror or exc}") from exc
    return parse_jsonl(text)


def validate_trace(records: Iterable[TraceRecord]) -> None:
    """Cross-record checks: unique ranks, complete rank sets, consistent shapes."""
    seen: set[tuple[str, int, int, str, int]] = set()
    groups: dict[tuple[str, int, int, str], list[TraceRecord]] = {}
    for rec in records:
        key = (rec.run_id, rec.iter, rec.call, rec.op, rec.rank)
        if key in seen:
            raise TraceError(
                f"duplicate record: run={rec.run_id!r} iter={rec.iter} call={rec.call} "
                f"op={rec.op!r} rank={rec.rank}"
            )
        seen.add(key)
        groups.setdefault((rec.run_id, rec.iter, rec.call, rec.op), []).append(rec)

    for (run_id, it, call, op), recs in groups.items():
        label = f"run={run_id!r} iter={it} call={call} op={op!r}"
        worlds = {r.world_size for r in recs}
        if len(worlds) != 1:
            raise TraceError(f"{label}: inconsistent world_size {sorted(worlds)}")
        sizes = {r.bytes for r in recs}
        if len(sizes) != 1:
            raise TraceError(f"{label}: inconsistent bytes {sorted(sizes)}")
        world = next(iter(worlds))
        ranks = sorted(r.rank for r in recs)
        expected = list(range(world))
        if ranks != expected:
            raise TraceError(f"{label}: expected ranks 0..{world - 1}, got {ranks}")

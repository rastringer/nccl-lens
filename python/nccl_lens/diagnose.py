"""Tier-1 attribution: who arrived late, and did that explain the excess?

For each collective iteration, on a shared clock:

    median_arrival = median(t_arrive over ranks)
    arrival_skew   = max(t_arrive) - median_arrival
    T_end          = max(t_end)
    service        = T_end - max(t_arrive)          # duration once the last rank was ready
    service_excess = service - baseline
    total_excess   = arrival_skew + service_excess

If the excess is explained by arrival skew, the rank that arrived last is
blamed (it waits least *because* it arrived last). If everyone arrived
together but service is slow, tier-1 evidence cannot name a rank, so no rank
is blamed. Mixed iterations blame the late arrival but keep both components
visible.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from statistics import median
from typing import Any, Literal

from .trace import TraceRecord

Verdict = Literal["healthy", "late_arrival", "service_slow", "mixed"]

_SEVERITY = {"healthy": 0, "late_arrival": 1, "service_slow": 2, "mixed": 3}


@dataclass(frozen=True, slots=True)
class IterationResult:
    run_id: str
    iter: int
    call: int
    op: str
    bytes: int
    n_ranks: int
    baseline_us: float
    arrival_skew_us: float
    service_us: float
    service_excess_us: float
    total_excess_us: float
    verdict: Verdict
    critical_rank: int
    blamed_rank: int | None
    lateness_us: dict[int, float]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class RankSummary:
    rank: int
    lateness_p50_us: float
    lateness_p95_us: float
    lateness_max_us: float
    last_to_arrive: int
    blamed: int


@dataclass(frozen=True, slots=True)
class GroupSummary:
    run_id: str
    op: str
    bytes: int
    n_ranks: int
    iterations: tuple[IterationResult, ...]
    baseline_us: float
    tolerance_us: float
    verdict_counts: dict[str, int]
    dominant_verdict: Verdict
    ranks: tuple[RankSummary, ...]

    @property
    def n_iterations(self) -> int:
        return len(self.iterations)

    @property
    def culprit(self) -> RankSummary | None:
        worst = max(self.ranks, key=lambda r: (r.blamed, -r.rank), default=None)
        return worst if worst is not None and worst.blamed > 0 else None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        culprit = self.culprit
        data["culprit_rank"] = culprit.rank if culprit is not None else None
        return data


def _percentile(values: list[float], p: float) -> float:
    """Nearest-rank percentile for p in [0, 100]."""
    if not values:
        raise ValueError("percentile of empty sequence")
    ordered = sorted(values)
    k = max(0, min(len(ordered) - 1, math.ceil(p / 100.0 * len(ordered)) - 1))
    return ordered[k]


def diagnose(
    records: Iterable[TraceRecord],
    *,
    baseline_us: float | None = None,
    tolerance_us: float | None = None,
) -> list[GroupSummary]:
    """Analyse a trace and return one summary per (run, op, bytes) series.

    ``baseline_us`` is the known-healthy duration for the op and size. If
    omitted, the fastest observed iteration is used, which means a slowdown
    present in *every* iteration of a run cannot be detected without an
    explicit baseline.

    ``tolerance_us`` is the noise threshold. If omitted:
    ``max(2 * clock_residual, 10% of baseline)``.
    """
    if baseline_us is not None and baseline_us <= 0:
        raise ValueError(f"baseline_us must be positive, got {baseline_us}")
    if tolerance_us is not None and tolerance_us < 0:
        raise ValueError(f"tolerance_us must be >= 0, got {tolerance_us}")

    # Group records into iterations first, then into (run, op, bytes) series.
    series: dict[tuple[str, str, int], list[tuple[int, int, list[TraceRecord]]]] = defaultdict(list)
    grouped: dict[tuple[str, int, int, str, int], list[TraceRecord]] = defaultdict(list)
    for rec in records:
        if not rec.warmup:
            grouped[(rec.run_id, rec.iter, rec.call, rec.op, rec.bytes)].append(rec)

    for (run_id, it, call, op, nbytes), recs in grouped.items():
        series[(run_id, op, nbytes)].append((it, call, recs))

    summaries: list[GroupSummary] = []
    for (run_id, op, nbytes), iterations in sorted(series.items()):
        iterations.sort(key=lambda x: (x[0], x[1]))

        # Best estimate of "how long the collective takes once the last rank is ready".
        services = []
        for _, _, recs in iterations:
            services.append(max(r.t_end_us for r in recs) - max(r.t_arrive_us for r in recs))

        group_baseline = baseline_us if baseline_us is not None else min(services)
        max_residual = max(
            (r.clock_residual_us for _, _, recs in iterations for r in recs), default=0.0
        )
        group_tolerance = (
            tolerance_us
            if tolerance_us is not None
            else max(2.0 * max_residual, 0.10 * group_baseline)
        )

        results: list[IterationResult] = []
        lateness_by_rank: dict[int, list[float]] = defaultdict(list)

        for it, call, recs in iterations:
            arrivals = {r.rank: r.t_arrive_us for r in recs}
            t_end = max(r.t_end_us for r in recs)
            median_arrival = median(arrivals.values())
            latest_arrival = max(arrivals.values())

            skew = latest_arrival - median_arrival
            service = t_end - latest_arrival
            service_excess = service - group_baseline
            total_excess = skew + service_excess

            late = skew > group_tolerance
            slow = service_excess > group_tolerance
            if late and slow:
                verdict: Verdict = "mixed"
            elif late:
                verdict = "late_arrival"
            elif slow:
                verdict = "service_slow"
            else:
                verdict = "healthy"

            # Lowest rank wins ties so results are deterministic.
            critical_rank = max(sorted(arrivals), key=lambda rank: arrivals[rank])
            blamed_rank = critical_rank if late else None

            lateness = {rank: arrivals[rank] - median_arrival for rank in sorted(arrivals)}
            for rank, value in lateness.items():
                lateness_by_rank[rank].append(value)

            results.append(
                IterationResult(
                    run_id=run_id,
                    iter=it,
                    call=call,
                    op=op,
                    bytes=nbytes,
                    n_ranks=len(recs),
                    baseline_us=group_baseline,
                    arrival_skew_us=skew,
                    service_us=service,
                    service_excess_us=service_excess,
                    total_excess_us=total_excess,
                    verdict=verdict,
                    critical_rank=critical_rank,
                    blamed_rank=blamed_rank,
                    lateness_us=lateness,
                )
            )

        counts = Counter(result.verdict for result in results)
        dominant: Verdict = max(counts, key=lambda verdict: (counts[verdict], _SEVERITY[verdict]))  # type: ignore[assignment]

        ranks = tuple(
            RankSummary(
                rank=rank,
                lateness_p50_us=median(values),
                lateness_p95_us=_percentile(values, 95),
                lateness_max_us=max(values),
                last_to_arrive=sum(1 for r in results if r.critical_rank == rank),
                blamed=sum(1 for r in results if r.blamed_rank == rank),
            )
            for rank, values in sorted(lateness_by_rank.items())
        )

        summaries.append(
            GroupSummary(
                run_id=run_id,
                op=op,
                bytes=nbytes,
                n_ranks=len(ranks),
                iterations=tuple(results),
                baseline_us=group_baseline,
                tolerance_us=group_tolerance,
                verdict_counts=dict(counts),
                dominant_verdict=dominant,
                ranks=ranks,
            )
        )

    return summaries


def human_bytes(n: int) -> str:
    if n >= 1024**3:
        return f"{n / 1024**3:.2f} GiB"
    if n >= 1024**2:
        return f"{n / 1024**2:.1f} MiB"
    if n >= 1024:
        return f"{n / 1024:.1f} KiB"
    return f"{n} B"


def _signed_ms(us: float) -> str:
    return f"{us / 1000.0:+.2f}ms"


def format_report(summaries: list[GroupSummary] | tuple[GroupSummary, ...]) -> str:
    """Human-readable report, one block per (run, op, bytes)."""
    return "\n\n".join(_format_group(summary) for summary in summaries)


def _format_group(summary: GroupSummary) -> str:
    n = summary.n_iterations
    plural = "" if n == 1 else "s"
    verdict_bits = ", ".join(
        f"{verdict}={count}"
        for verdict, count in sorted(summary.verdict_counts.items(), key=lambda kv: (-kv[1], kv[0]))
    )
    non_healthy = n - summary.verdict_counts.get("healthy", 0)

    header = (
        f"{summary.run_id} · {summary.op} · {human_bytes(summary.bytes)} · {n} iteration{plural}"
        f"  (baseline {summary.baseline_us / 1000.0:.2f} ms, "
        f"tolerance {summary.tolerance_us / 1000.0:.2f} ms)"
    )
    lines = [
        header,
        f"  dominant verdict: {summary.dominant_verdict}  ({verdict_bits})",
    ]
    culprit = summary.culprit
    if culprit is not None:
        lines.append(
            f"  culprit: rank {culprit.rank}  "
            f"(blamed in {culprit.blamed}/{non_healthy} non-healthy iterations)"
        )
    else:
        lines.append("  culprit: none attributed at tier 1")

    lines.append("")
    lines.append(
        f"    {'rank':>4} {'late_p50':>10} {'late_p95':>10} {'late_max':>10} "
        f"{'last_in':>8} {'blamed':>7}"
    )
    for r in summary.ranks:
        lines.append(
            f"    {r.rank:>4} {_signed_ms(r.lateness_p50_us):>10} "
            f"{_signed_ms(r.lateness_p95_us):>10} {_signed_ms(r.lateness_max_us):>10} "
            f"{r.last_to_arrive:>8} {r.blamed:>7}"
        )
    return "\n".join(lines)

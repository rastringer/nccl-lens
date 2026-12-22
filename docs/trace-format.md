# nccl-lens trace format — `nccl-lens.trace/v2`

A trace is **JSON Lines**: one JSON object per `(run_id, iter, call, op, rank)`.
Unknown fields are ignored by readers, so new fields can be added without
breaking older tools; bump `schema` only for breaking changes.

All timestamps are **microseconds** on a single shared, monotonic clock
(the `clock_domain` describes which one). "Microseconds since arbitrary epoch"
is fine; what matters is that values are comparable across ranks.

## Fields

| Field | Type | Required | Meaning |
|---|---|---|---|
| `schema` | string | yes | Must be `"nccl-lens.trace/v2"`. |
| `run_id` | string | yes | Groups records belonging to one trace/run. |
| `rank` | int ≥ 0 | yes | MPI rank. |
| `world_size` | int ≥ 1 | yes | Number of ranks in the job. |
| `iter` | int ≥ 0 | yes | Iteration (or training step) index. Warmup iterations get `warmup: true` and are skipped by the analyzer. |
| `call` | int ≥ 0 | no (default `0`) | Index of the collective call within `iter`, for steps that issue several collectives. |
| `op` | string | yes | Collective name: `all_reduce`, `all_gather`, `reduce_scatter`, `all_to_all`, `broadcast`, … |
| `bytes` | int ≥ 1 | yes | Message size per rank, in bytes. |
| `warmup` | bool | no (default `false`) | Excluded from analysis. |
| `t_arrive_us` | number | yes | When this rank's stream is **ready to execute** the collective. This is *not* host enqueue time (enqueue is async). |
| `t_start_us` | number | no | When the collective kernel starts on GPU. If present: `t_arrive_us ≤ t_start_us ≤ t_end_us`. |
| `t_end_us` | number | yes | When the collective completes on this rank. A collective's completion time for an iteration is `max(t_end_us)` across ranks. |
| `host` | string | no | Hostname, for multi-node traces. |
| `device` | int ≥ 0 | no | Local CUDA device index. |
| `clock_domain` | string | no (default `"host:aligned"`) | Name of the shared clock the timestamps live on. |
| `clock_residual_us` | number ≥ 0 | no (default `0`) | Estimated alignment error for this rank. Feeds the analyzer's default noise tolerance. |

## Integrity rules

Checked by `nccl_lens.trace.validate_trace`:

- Ranks in an `(run_id, iter, call, op)` group are exactly `0 .. world_size-1`.
- `world_size` and `bytes` agree across all ranks of a group.
- A rank appears at most once per `(run_id, iter, call, op)`.

## Minimal example

```json
{"schema":"nccl-lens.trace/v2","run_id":"demo","rank":0,"world_size":2,"iter":0,"op":"all_reduce","bytes":16777216,"t_arrive_us":1000000.0,"t_end_us":1003000.0}
{"schema":"nccl-lens.trace/v2","run_id":"demo","rank":1,"world_size":2,"iter":0,"op":"all_reduce","bytes":16777216,"t_arrive_us":1000000.0,"t_end_us":1003000.0}
```

## How the tier-1 analyzer reads it

For each iteration and each `(run_id, op, bytes)` series:

```
median_arrival = median(t_arrive_us)
arrival_skew   = max(t_arrive_us) - median_arrival
service        = max(t_end_us) - max(t_arrive_us)
service_excess = service - baseline
total_excess   = arrival_skew + service_excess
```

`baseline` is `--baseline-ms` if given, otherwise the fastest observed
`service` in the series. That fallback cannot see a slowdown present in every
iteration of a run — pass an explicit baseline (or wait for the alpha-beta
model) when that matters.

Verdict per iteration, with `tol = max(2 * clock_residual_us, 10% of baseline)`
unless `--tolerance-ms` is given:

- `healthy` — skew and service excess both ≤ `tol`
- `late_arrival` — skew > `tol`, service excess ≤ `tol`; the last rank to arrive is blamed
- `service_slow` — skew ≤ `tol`, service excess > `tol`; no rank is blamed at tier 1
- `mixed` — both > `tol`; the last arriver is blamed but both components are reported

Per-rank lateness is `t_arrive_us - median_arrival` for that iteration. A
second straggler shows up in lateness and `late_p95` / `late_max`, even when
the latest arriver is the one on the critical path.

import json

import pytest
from nccl_lens.diagnose import diagnose, format_report


def by_rank(summary, rank):
    return next(r for r in summary.ranks if r.rank == rank)


def test_healthy_run_with_noise_within_tolerance(make_rows, load_rows):
    jitter = [0.0, 15.0, -10.0, 5.0]
    rows = make_rows(
        iters=5,
        arrive=lambda i, r: jitter[r],
        service_extra=lambda i: 40.0,
    )
    (summary,) = diagnose(load_rows(rows))

    assert summary.verdict_counts == {"healthy": 5}
    assert summary.dominant_verdict == "healthy"
    assert summary.culprit is None
    assert all(it.blamed_rank is None for it in summary.iterations)
    # clock residual is 0, so tolerance is 10% of baseline
    assert summary.tolerance_us == pytest.approx(304.0)


def test_late_arrival_blames_the_rank_that_arrived_last(make_rows, load_rows):
    # Rank 3 is 5 ms late on every 5th iteration.
    def arrive(i, r):
        return 5000.0 if (r == 3 and i % 5 == 4) else 0.0

    (summary,) = diagnose(load_rows(make_rows(iters=20, arrive=arrive)))

    assert summary.baseline_us == pytest.approx(3000.0)
    assert summary.verdict_counts == {"healthy": 16, "late_arrival": 4}
    assert summary.dominant_verdict == "healthy"

    culprit = summary.culprit
    assert culprit is not None
    assert culprit.rank == 3
    assert culprit.blamed == 4
    assert culprit.last_to_arrive == 4

    late_iters = [it for it in summary.iterations if it.verdict == "late_arrival"]
    assert len(late_iters) == 4
    for it in late_iters:
        assert it.critical_rank == 3
        assert it.blamed_rank == 3
        assert it.arrival_skew_us == pytest.approx(5000.0)
        assert it.service_excess_us == pytest.approx(0.0)
        assert it.total_excess_us == pytest.approx(5000.0)

    rank3 = by_rank(summary, 3)
    assert rank3.lateness_max_us == pytest.approx(5000.0)
    assert rank3.lateness_p95_us == pytest.approx(5000.0)

    rank0 = by_rank(summary, 0)
    assert rank0.lateness_max_us == pytest.approx(0.0)
    assert rank0.blamed == 0


def test_slow_service_without_a_baseline_is_a_documented_blind_spot(make_rows, load_rows):
    # Every iteration is 2 ms slower than healthy, and arrivals are aligned.
    rows = make_rows(iters=4, service_extra=lambda i: 2000.0)

    # Without a baseline the analyzer only knows "fastest observed iteration",
    # so a slowdown that affects the whole run looks healthy.
    (estimated,) = diagnose(load_rows(rows))
    assert estimated.baseline_us == pytest.approx(5000.0)
    assert estimated.verdict_counts == {"healthy": 4}


def test_slow_service_with_a_baseline_is_not_blamed_on_a_rank(make_rows, load_rows):
    rows = make_rows(iters=4, service_extra=lambda i: 2000.0)

    (summary,) = diagnose(load_rows(rows), baseline_us=3000.0)

    assert summary.verdict_counts == {"service_slow": 4}
    assert summary.dominant_verdict == "service_slow"
    assert summary.culprit is None
    assert all(it.blamed_rank is None for it in summary.iterations)
    assert all(it.arrival_skew_us == pytest.approx(0.0) for it in summary.iterations)
    assert all(it.service_excess_us == pytest.approx(2000.0) for it in summary.iterations)


def test_mixed_iteration_reports_both_components(make_rows, load_rows):
    rows = make_rows(
        iters=3,
        arrive=lambda i, r: 4000.0 if r == 1 else 0.0,
        service_extra=lambda i: 1500.0,
    )
    (summary,) = diagnose(load_rows(rows), baseline_us=3000.0)

    assert summary.verdict_counts == {"mixed": 3}
    assert summary.culprit is not None and summary.culprit.rank == 1

    first = summary.iterations[0]
    assert first.verdict == "mixed"
    assert first.blamed_rank == 1
    assert first.arrival_skew_us == pytest.approx(4000.0)
    assert first.service_excess_us == pytest.approx(1500.0)
    assert first.total_excess_us == pytest.approx(5500.0)


def test_second_straggler_is_visible_in_lateness_but_masked_for_blame(make_rows, load_rows):
    # Rank 2 is 5 ms late, rank 1 is 2 ms late: only rank 2 is on the critical path.
    def arrive(i, r):
        return {1: 2000.0, 2: 5000.0}.get(r, 0.0)

    (summary,) = diagnose(load_rows(make_rows(iters=2, arrive=arrive)))
    it = summary.iterations[0]

    # arrivals [0, 2000, 5000, 0] -> median 1000, skew 4000
    assert it.verdict == "late_arrival"
    assert it.critical_rank == 2
    assert it.blamed_rank == 2
    assert it.arrival_skew_us == pytest.approx(4000.0)
    assert it.service_excess_us == pytest.approx(0.0)
    assert it.lateness_us == {
        0: pytest.approx(-1000.0),
        1: pytest.approx(1000.0),
        2: pytest.approx(4000.0),
        3: pytest.approx(-1000.0),
    }

    # Rank 1's lateness is still visible in the per-rank stats, one step behind rank 2.
    assert by_rank(summary, 1).lateness_max_us == pytest.approx(1000.0)
    assert by_rank(summary, 2).lateness_max_us == pytest.approx(4000.0)


def test_warmup_iterations_are_excluded(make_rows, load_rows):
    rows = make_rows(iters=6, warmup_iters=2)
    (summary,) = diagnose(load_rows(rows))

    assert summary.n_iterations == 4
    assert [it.iter for it in summary.iterations] == [2, 3, 4, 5]


def test_tolerance_override_can_suppress_a_small_skew(make_rows, load_rows):
    rows = make_rows(iters=2, arrive=lambda i, r: 400.0 if r == 1 else 0.0)

    # default tolerance is 300 us (10% of 3 ms)
    (default,) = diagnose(load_rows(rows))
    assert default.iterations[0].verdict == "late_arrival"

    (loose,) = diagnose(load_rows(rows), tolerance_us=1000.0)
    assert loose.iterations[0].verdict == "healthy"


def test_clock_residual_widens_the_default_tolerance(make_rows, load_rows):
    rows = make_rows(iters=2, arrive=lambda i, r: 350.0 if r == 2 else 0.0, residual_us=200.0)
    (summary,) = diagnose(load_rows(rows))

    # tolerance = max(2 * 200, 10% * 3000) = 400 us, so a 350 us skew is noise
    assert summary.tolerance_us == pytest.approx(400.0)
    assert summary.iterations[0].verdict == "healthy"


def test_series_are_split_by_run_op_and_size(make_rows, load_rows):
    rows = make_rows(iters=2, op="all_reduce", nbytes=16 * 1024 * 1024)
    rows += make_rows(iters=2, op="all_gather", nbytes=1 * 1024 * 1024)
    rows += make_rows(iters=2, op="all_reduce", nbytes=16 * 1024 * 1024, run_id="other-run")

    summaries = diagnose(load_rows(rows))

    keys = [(s.run_id, s.op, s.bytes) for s in summaries]
    assert keys == [
        ("other-run", "all_reduce", 16 * 1024 * 1024),
        ("test-run", "all_gather", 1 * 1024 * 1024),
        ("test-run", "all_reduce", 16 * 1024 * 1024),
    ]
    assert [s.n_iterations for s in summaries] == [2, 2, 2]


def test_report_names_the_culprit_and_is_json_serialisable(make_rows, load_rows):
    rows = make_rows(iters=5, arrive=lambda i, r: 5000.0 if (r == 3 and i == 4) else 0.0)
    (summary,) = diagnose(load_rows(rows))

    text = format_report([summary])
    assert "late_arrival" in text
    assert "culprit: rank 3" in text
    assert "test-run · all_reduce · 16.0 MiB · 5 iterations" in text

    payload = json.loads(json.dumps([summary.to_dict()]))
    assert payload[0]["dominant_verdict"] == "healthy"
    assert payload[0]["iterations"][4]["blamed_rank"] == 3


def test_bad_parameters_are_rejected():
    with pytest.raises(ValueError, match="baseline_us"):
        diagnose([], baseline_us=0.0)
    with pytest.raises(ValueError, match="tolerance_us"):
        diagnose([], tolerance_us=-1.0)

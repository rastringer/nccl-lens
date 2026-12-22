import json

from nccl_lens.__main__ import main
from nccl_lens.trace import SCHEMA_VERSION


def write_trace(path, rows):
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")


def make_late_trace(iters=5, world=4, bad_rank=2, delay_us=5000.0):
    rows = []
    for i in range(iters):
        late = delay_us if (i == iters - 1) else 0.0
        for r in range(world):
            arrival = late if r == bad_rank else 0.0
            rows.append(
                {
                    "schema": SCHEMA_VERSION,
                    "run_id": "cli-run",
                    "rank": r,
                    "world_size": world,
                    "iter": i,
                    "op": "all_reduce",
                    "bytes": 16 * 1024 * 1024,
                    "t_arrive_us": 1000.0 + i * 10000.0 + arrival,
                    "t_end_us": 1000.0 + i * 10000.0 + late + 3000.0,
                }
            )
    return rows


def test_diagnose_prints_a_report(tmp_path, capsys):
    trace = tmp_path / "trace.jsonl"
    write_trace(trace, make_late_trace())

    code = main(["diagnose", str(trace)])

    out = capsys.readouterr().out
    assert code == 0
    assert "late_arrival=1" in out
    assert "culprit: rank 2" in out


def test_diagnose_json_output(tmp_path, capsys):
    trace = tmp_path / "trace.jsonl"
    write_trace(trace, make_late_trace())

    code = main(["diagnose", str(trace), "--json"])

    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload[0]["run_id"] == "cli-run"
    assert payload[0]["iterations"][-1]["blamed_rank"] == 2
    assert payload[0]["culprit_rank"] == 2


def test_diagnose_reports_trace_errors_without_a_traceback(tmp_path, capsys):
    trace = tmp_path / "bad.jsonl"
    trace.write_text('{"schema": "nccl-lens.trace/v1"}\n', encoding="utf-8")

    code = main(["diagnose", str(trace)])

    err = capsys.readouterr().err
    assert code == 2
    assert "unsupported schema" in err


def test_diagnose_empty_trace_exits_nonzero(tmp_path, capsys):
    trace = tmp_path / "empty.jsonl"
    trace.write_text("", encoding="utf-8")

    code = main(["diagnose", str(trace)])

    assert code == 1
    assert "no non-warmup records" in capsys.readouterr().err

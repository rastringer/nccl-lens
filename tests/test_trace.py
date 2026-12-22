import json

import pytest
from nccl_lens.trace import (
    SCHEMA_VERSION,
    TraceError,
    load_trace,
    parse_jsonl,
    validate_trace,
)


def row(**overrides):
    base = {
        "schema": SCHEMA_VERSION,
        "run_id": "r",
        "rank": 0,
        "world_size": 2,
        "iter": 0,
        "op": "all_reduce",
        "bytes": 1024,
        "t_arrive_us": 10.0,
        "t_end_us": 20.0,
    }
    base.update(overrides)
    return base


def test_parses_minimal_record_and_applies_defaults():
    (rec,) = parse_jsonl(json.dumps(row()))
    assert rec.rank == 0
    assert rec.call == 0
    assert rec.warmup is False
    assert rec.t_start_us is None
    assert rec.clock_domain == "host:aligned"
    assert rec.clock_residual_us == 0.0


def test_blank_lines_are_ignored():
    text = json.dumps(row()) + "\n\n" + json.dumps(row(rank=1)) + "\n"
    assert len(parse_jsonl(text)) == 2


def test_unknown_fields_are_ignored_for_forward_compatibility():
    (rec,) = parse_jsonl(json.dumps(row(future_field={"x": 1})))
    assert rec.rank == 0


@pytest.mark.parametrize(
    ("patch", "match"),
    [
        ({"schema": "nccl-lens.trace/v1"}, "unsupported schema"),
        ({"t_end_us": 5.0}, "t_end_us"),
        ({"t_arrive_us": "10"}, "t_arrive_us"),
        ({"rank": 2}, "out of range"),
        ({"bytes": 0}, "bytes"),
        ({"warmup": "yes"}, "warmup"),
        ({"clock_residual_us": -1.0}, "clock_residual_us"),
        ({"t_start_us": 25.0}, "t_start_us"),
    ],
)
def test_rejects_invalid_records(patch, match):
    with pytest.raises(TraceError, match=match):
        parse_jsonl(json.dumps(row(**patch)))


def test_missing_field_is_named():
    data = row()
    del data["op"]
    with pytest.raises(TraceError, match="missing required field 'op'"):
        parse_jsonl(json.dumps(data))


def test_invalid_json_reports_line_number():
    with pytest.raises(TraceError, match="line 2: invalid JSON"):
        parse_jsonl(json.dumps(row()) + "\n{oops\n")


def test_t_start_between_arrive_and_end_is_accepted():
    (rec,) = parse_jsonl(json.dumps(row(t_start_us=15.0)))
    assert rec.t_start_us == 15.0


def test_load_trace_reads_file(tmp_path):
    path = tmp_path / "trace.jsonl"
    path.write_text(json.dumps(row()) + "\n", encoding="utf-8")
    assert len(load_trace(path)) == 1


def test_load_trace_reports_missing_file(tmp_path):
    with pytest.raises(TraceError, match="cannot read"):
        load_trace(tmp_path / "nope.jsonl")


def test_validate_accepts_a_complete_group():
    validate_trace(parse_jsonl("\n".join(json.dumps(row(rank=r)) for r in range(2))))


def test_validate_rejects_duplicate_rank():
    text = "\n".join(json.dumps(row(rank=0)) for _ in range(2))
    with pytest.raises(TraceError, match="duplicate record"):
        validate_trace(parse_jsonl(text))


def test_validate_rejects_missing_rank():
    # world_size is 2 but only rank 0 is present
    with pytest.raises(TraceError, match=r"expected ranks 0\.\.1, got \[0\]"):
        validate_trace(parse_jsonl(json.dumps(row(rank=0))))


def test_validate_rejects_inconsistent_world_size():
    text = "\n".join([json.dumps(row(rank=0)), json.dumps(row(rank=1, world_size=3))])
    with pytest.raises(TraceError, match="inconsistent world_size"):
        validate_trace(parse_jsonl(text))


def test_validate_rejects_inconsistent_bytes():
    text = "\n".join([json.dumps(row(rank=0)), json.dumps(row(rank=1, bytes=2048))])
    with pytest.raises(TraceError, match="inconsistent bytes"):
        validate_trace(parse_jsonl(text))

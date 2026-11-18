"""V0101B-W31 acceptance tests for the param history core. CPU-only, no I/O except tmp_path."""
import json

import pytest

from app.wp_history import param_history as P


def _p(i):
    return {"detail_scale": 48 + i, "overall_amount": 0.5, "bokeh_protect": 0.75}


def test_identical_record_is_skipped():
    h = P.ParamHistory()
    assert h.record("start", _p(0)) is True
    assert h.record("again", _p(0)) is False
    assert len(h.entries) == 1


def test_record_appends_when_changed():
    h = P.ParamHistory()
    h.record("a", _p(0))
    assert h.record("b", _p(1)) is True
    assert [e.label for e in h.entries] == ["a", "b"]


def test_cap_drops_oldest_non_snapshot_only():
    h = P.ParamHistory(cap=5)
    h.snapshot("keep me", _p(999))
    for i in range(20):
        h.record(f"s{i}", _p(i))
    non_snap = [e for e in h.entries if e.snapshot is None]
    assert len(non_snap) == 5
    assert [e.label for e in non_snap] == [f"s{i}" for i in range(15, 20)]
    snaps = [e for e in h.entries if e.snapshot is not None]
    assert [s.snapshot for s in snaps] == ["keep me"]


def test_default_cap_is_200():
    assert P.HISTORY_CAP == 200


def test_restore_appends_and_keeps_older_entries():
    h = P.ParamHistory()
    h.record("first", _p(0))
    h.record("second", _p(1))
    before = list(h.entries)
    params = h.restore(0)
    assert params == _p(0)
    assert h.entries[:2] == before
    assert len(h.entries) == 3
    assert h.entries[-1].label == "Restored: first"
    assert h.entries[-1].params == _p(0)


def test_restore_returns_copy_not_alias():
    h = P.ParamHistory()
    h.record("x", _p(0))
    got = h.restore(0)
    got["detail_scale"] = 999
    assert h.entries[0].params["detail_scale"] == 48


def test_restore_bad_index_raises():
    h = P.ParamHistory()
    with pytest.raises(IndexError):
        h.restore(0)


def test_snapshot_needs_name_and_stores_params():
    h = P.ParamHistory()
    with pytest.raises(ValueError):
        h.snapshot("  ", _p(0))
    h.snapshot("look A", _p(3))
    assert h.entries[-1].snapshot == "look A"
    assert h.entries[-1].params == _p(3)


def test_round_trip(tmp_path):
    h = P.ParamHistory()
    h.record("a", _p(0))
    h.snapshot("s", _p(1))
    h.record("b", _p(2))
    path = tmp_path / "param_history.json"
    P.write_history_file(path, h)
    h2 = P.load_history_file(path)
    assert h2.to_dict() == h.to_dict()
    assert json.loads(path.read_text(encoding="utf-8"))["schema"] == "deblur.param_history"


@pytest.mark.parametrize("payload", [
    "not json at all {",
    json.dumps([1, 2, 3]),
    json.dumps({"schema": "other", "version": 1, "entries": []}),
    json.dumps({"schema": "deblur.param_history", "version": 99, "entries": []}),
    json.dumps({"schema": "deblur.param_history", "version": 1, "entries": "bad"}),
    json.dumps({"schema": "deblur.param_history", "version": 1, "entries": [{"label": 5}]}),
])
def test_corrupt_or_unknown_gives_empty(tmp_path, payload):
    path = tmp_path / "param_history.json"
    path.write_text(payload, encoding="utf-8")
    h = P.load_history_file(path)
    assert h.entries == []


def test_missing_file_gives_empty(tmp_path):
    assert P.load_history_file(tmp_path / "nope.json").entries == []


def test_ten_thousand_records_stay_within_cap():
    h = P.ParamHistory()
    for i in range(10000):
        h.record(f"s{i}", {"detail_scale": i})
    non_snap = [e for e in h.entries if e.snapshot is None]
    assert len(non_snap) <= P.HISTORY_CAP
    assert non_snap[-1].label == "s9999"


def test_debounced_save_through_injected_function(tmp_path):
    saved = []
    h = P.ParamHistory(save_fn=saved.append, debounce_s=2.0)
    h.record("a", _p(0))
    assert h.maybe_save(now=10.0) is True  # first save goes through
    h.record("b", _p(1))
    assert h.maybe_save(now=11.0) is False  # inside debounce window
    assert h.maybe_save(now=12.5) is True
    assert len(saved) == 2
    assert saved[-1]["entries"][-1]["label"] == "b"
    assert h.maybe_save(now=20.0) is False  # nothing dirty


def test_labels_builds_readable_change_text():
    assert P.labels({"detail_scale": 48}, {"detail_scale": 60}) == "Detail scale 48 -> 60"
    assert P.labels({"a": 1}, {"a": 1}) == "No change"
    assert P.labels({"a": 0.5, "b": 1}, {"a": 0.75, "b": 1}) == "A 0.5 -> 0.75"
    both = P.labels({"a": 1, "b": 2}, {"a": 3, "b": 4})
    assert both == "A 1 -> 3, B 2 -> 4"


def test_load_accepts_contract_schema_version_without_version_key():
    """W25 sidecar store guarantees `schema_version`; a file without our own `version` key must still load."""
    h = P.ParamHistory(); h.record('a', {'x': 1})
    d = h.to_dict(); d.pop('version'); d['schema_version'] = 1
    assert [e.label for e in P.from_dict(d).entries] == ['a']
    d['schema_version'] = 2
    assert P.from_dict(d).entries == []


def test_flush_saves_dirty_state_ignoring_debounce():
    saved = []
    h = P.ParamHistory(save_fn=saved.append, debounce_s=60.0)
    h.record('a', {'x': 1}); assert h.maybe_save(0.0) is True
    h.record('b', {'x': 2}); assert h.maybe_save(1.0) is False and h.dirty
    assert h.flush() is True and len(saved) == 2 and not h.dirty
    assert h.flush() is False

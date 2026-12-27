"""Backend selection and the pure logic of the built-in backend."""
import sys
import types

import pytest

import src.tracker.factory as factory
from src.tracker.ultralytics_backend import resolve_variants, select_frame_times


def _module(monkeypatch, name, **attrs):
    m = types.ModuleType(name)
    for k, v in attrs.items():
        setattr(m, k, v)
    monkeypatch.setitem(sys.modules, name, m)
    return m


def test_selection_order(monkeypatch):
    monkeypatch.delenv("TRACK_BACKEND", raising=False)
    assert factory.load_backend({}).__name__ == "src.tracker.ultralytics_backend"
    a = _module(monkeypatch, "backend_a", create_tracker=lambda params, **k: ("a", k["classes"]))
    b = _module(monkeypatch, "backend_b", create_tracker=lambda params, **k: "b")
    monkeypatch.setenv("TRACK_BACKEND", "backend_a")
    assert factory.load_backend({}) is a
    assert factory.load_backend({"tracker_backend": "backend_b"}) is b      # the config wins
    assert factory.create_tracker({}, 0.1, classes=["person"]) == ("a", ["person"])


def test_module_without_create_tracker(monkeypatch):
    _module(monkeypatch, "not_a_backend")
    with pytest.raises(TypeError):
        factory.load_backend({"tracker_backend": "not_a_backend"})


def test_batch_streams_uses_run_batch(monkeypatch):
    import src.eval.runner as runner
    seen = []

    def run_batch(tests, max_streams):
        seen.append((len(tests), max_streams))
        return [{"params": t, "result": {"mota": 1.0}} for t in tests]
    _module(monkeypatch, "backend_batch", create_tracker=lambda *a, **k: None, run_batch=run_batch)
    monkeypatch.setattr(runner, "display_results", lambda cfg, out, cols, key: out)
    monkeypatch.setattr(runner, "_write_eval_summary_json", lambda *a: None)
    out = runner.track_test({"num_workers": 1, "batch_streams": 8, "columns": [], "sort_key": "mota",
                             "tests": {"t": {"config": {"tracker_backend": "backend_batch"}, "min_interval": -1}},
                             "datasets": {"x": {"path": "x.json", "group": "static"}, "y": {"path": "y.json"}}})
    assert seen == [(2, 8)]
    assert [o.get("group") for o in out] == ["static", None]


def test_hint_variants():
    p = {"conf": 0.1, "conf(hint:bodycam)": 0.2, "tracker_args": {"a": 1, "b": 2},
         "tracker_args(hint:bodycam)": {"b": 3}}
    assert resolve_variants(p) == {"conf": 0.1, "tracker_args": {"a": 1, "b": 2}}
    assert resolve_variants(p, "bodycam") == {"conf": 0.2, "tracker_args": {"a": 1, "b": 3}}
    assert p["tracker_args"] == {"a": 1, "b": 2}                  # the input is not touched
    with pytest.raises(ValueError):
        resolve_variants({"conf(class:vehicle)": 0.1})


def test_select_frame_times():
    assert len(select_frame_times(30.0, 1.0, 0.0)) == 31          # every frame
    assert select_frame_times(30.0, 1.0, 0.1) == pytest.approx([i / 10 for i in range(11)])
    assert select_frame_times(10.0, 1.0, 0.1) == pytest.approx([i / 10 for i in range(11)])
    assert select_frame_times(10.0, 9.0, 0.5, start_time=1.0, end_time=2.0) == pytest.approx([1.0, 1.5, 2.0])

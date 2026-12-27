"""src/cli.py verbs: each must reach its entry point with the right
arguments. No tracker, no GPU: the entry points are monkeypatched."""
import pytest

import src.cli as cli


def test_eval_dispatch(monkeypatch, tmp_path, capsys):
    calls = {}
    import src.track_search as ts_
    monkeypatch.setattr(ts_, "eval_track", lambda *a, **k: calls.update(args=a, kw=k))
    monkeypatch.setattr(cli.util, "rmdir", lambda *a: None)
    monkeypatch.setattr(cli.util, "makedir", lambda *a: None)
    monkeypatch.setattr(cli.util, "configure_root_logger", lambda *a, **k: None)
    assert cli.main(["eval", "--split", "val", "--permissive", "off",
                     "--results-location", "R", "--tracker-config", "T"]) == 0
    assert calls["args"] == (None,)
    assert calls["kw"] == {"split": "val", "convention_permissive": False,
                           "results_location": "R", "tracker_config": "T"}
    assert cli.main(["eval", "probe.yaml"]) == 0 and calls["args"] == ("probe.yaml",)


def test_other_dispatches(monkeypatch):
    for f in ("rmdir", "makedir", "configure_root_logger"):
        monkeypatch.setattr(cli.util, f, lambda *a, **k: None)
    seen = []
    import src.track_search as ts_
    import src.eval.runner as runner
    import src.core.display as disp
    monkeypatch.setattr(ts_, "search_track", lambda y: seen.append(("search", y)))
    monkeypatch.setattr(runner, "track_test", lambda y: seen.append(("test", y)))
    monkeypatch.setattr(disp, "display_trackset", lambda **k: seen.append(("view", k["trackset_gt"])))
    monkeypatch.setattr(cli, "test_track", lambda *a, **k: seen.append(("track", a, k)))
    monkeypatch.setattr(cli, "compare_track", lambda *a, **k: seen.append(("compare", a, k)))
    monkeypatch.setitem(cli.IMPORTERS, "mot", lambda **k: seen.append(("import", "mot", k)))
    cli.main(["search", "s.yaml"]); cli.main(["test", "t.yaml"]); cli.main(["view", "v.json"])
    cli.main(["track", "g.json", "--config", "c.yaml", "--display", "--save-trackset", "r"])
    cli.main(["compare", "c.yaml", "--no-display"]); cli.main(["import", "mot"])
    assert seen == [("search", "s.yaml"), ("test", "t.yaml"), ("view", "v.json"),
                    ("track", ("g.json", "c.yaml"), {"display": True, "output": None, "save_trackset": "r"}),
                    ("compare", (None,), {"compare_config": "c.yaml", "display": False}),
                    ("import", "mot", {"amodal": False})]


def test_corpus_dispatch(monkeypatch):
    for f in ("rmdir", "makedir", "configure_root_logger"):
        monkeypatch.setattr(cli.util, f, lambda *a, **k: None)
    import src.corpus.manifest as manifest
    import src.corpus.derive as derive
    seen = []
    monkeypatch.setattr(manifest, "build", lambda c: seen.append(("build", c)))
    monkeypatch.setattr(manifest, "verify", lambda c: seen.append(("verify", c)) or False)
    monkeypatch.setattr(derive, "derive_tracking", lambda c, **k: seen.append(("derive", c, k)))
    monkeypatch.setattr(derive, "check_tracking", lambda c, **k: seen.append(("check", c, k)))
    assert cli.main(["corpus", "build", "a", "b"]) == 0
    assert cli.main(["corpus", "verify", "a"]) == 1                       # False -> exit 1
    assert cli.main(["corpus", "derive", "a", "--hint", "bodycam", "--divisor", "1", "--max-seconds", "120"]) == 0
    assert cli.main(["corpus", "check", "a", "--purge-legacy"]) == 0
    assert seen == [("build", "a"), ("build", "b"), ("verify", "a"),
                    ("derive", "a", {"hint": "bodycam", "max_seconds": 120.0, "divisor": 1}),
                    ("check", "a", {"purge_legacy": True})]


def test_paths_verb(capsys):
    assert cli.main(["paths"]) == 0
    assert "tier1" in capsys.readouterr().out


def test_unknown_verb():
    with pytest.raises(SystemExit):
        cli.main(["frobnicate"])


def test_logging_value_and_tmp_log_order(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(cli.util, "rmdir", lambda p: calls.append(("rmdir", p)))
    monkeypatch.setattr(cli.util, "makedir", lambda p: calls.append(("makedir", p)))
    monkeypatch.setattr(cli.util, "configure_root_logger", lambda cfg, log_dir=None: calls.append(("logger", cfg, log_dir)))
    import src.track_search as ts_
    monkeypatch.setattr(ts_, "search_track", lambda y: calls.append(("search", y)))
    monkeypatch.chdir(tmp_path)
    cli.main(["--logging", "debug:file", "search", "s.yaml"])
    import os
    assert calls == [("rmdir", os.path.join(str(tmp_path), "tmp")),
                     ("makedir", os.path.join(str(tmp_path), "tmp/log")),
                     ("logger", "debug:file", os.path.join(str(tmp_path), "tmp/log")),
                     ("search", "s.yaml")]


def test_import_and_corpus_verbs_do_not_touch_tmp(monkeypatch):
    calls = []
    monkeypatch.setattr(cli.util, "rmdir", lambda p: calls.append("rmdir"))
    monkeypatch.setattr(cli.util, "configure_root_logger", lambda *a, **k: calls.append("logger"))
    monkeypatch.setitem(cli.IMPORTERS, "mot", lambda **k: calls.append("mot"))
    import src.corpus.manifest as manifest
    monkeypatch.setattr(manifest, "verify", lambda c: calls.append("verify"))
    cli.main(["import", "mot"]); cli.main(["corpus", "verify", "x"])
    assert calls == ["mot", "verify"]


def test_track_default_config(monkeypatch):
    for f in ("rmdir", "makedir", "configure_root_logger"):
        monkeypatch.setattr(cli.util, f, lambda *a, **k: None)
    seen = []
    monkeypatch.setattr(cli, "test_track", lambda *a, **k: seen.append(a))
    import src.paths as paths
    cli.main(["track", "g.json"])
    assert seen == [("g.json", paths.tracker_config())]


def test_amodal_is_a_personpath22_option():
    with pytest.raises(SystemExit):
        cli.main(["import", "mot", "--amodal"])

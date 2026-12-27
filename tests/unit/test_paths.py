import os

import src.paths as paths


def test_defaults(monkeypatch):
    for k in list(os.environ):
        if k.startswith("TRACK_"):
            monkeypatch.delenv(k)
    assert paths.mldata() == "/mldata"
    assert paths.tier1("mot") == "/mldata/tracking_original/mot"
    assert paths.tier2("mot", "annotation") == "/mldata/tracking/mot/annotation"
    assert paths.downloads("other", "JAAD") == "/mldata/downloaded_datasets/other/JAAD"
    assert paths.tracker_config() == os.path.join(paths.repo_root(), "configs/trackers/ultralytics.yaml")
    assert paths.search_yaml() == os.path.join(paths.repo_root(), "configs/search/objective.yaml")
    assert os.path.isfile(paths.tracker_config()) and os.path.isfile(paths.search_yaml())
    assert set(paths.describe()) >= {"tier1", "tier2", "tracker_config", "search_yaml"}


def test_env_overrides_are_read_at_call_time(monkeypatch):
    monkeypatch.setenv("TRACK_MLDATA", "/elsewhere")
    assert paths.tier1() == "/elsewhere/tracking_original"        # cascades from MLDATA
    monkeypatch.setenv("TRACK_TIER1", "/t1")
    assert paths.tier1("c") == "/t1/c"                             # specific root wins
    monkeypatch.setenv("TRACK_TRACKER_CONFIG", "/cfg/x.yaml")
    assert paths.tracker_config() == "/cfg/x.yaml"
    monkeypatch.setenv("TRACK_TIER1", "")                          # empty = unset
    assert paths.tier1() == "/elsewhere/tracking_original"

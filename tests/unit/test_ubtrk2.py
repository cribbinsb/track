"""UBTRK2 round trip through TrackSet."""
import numpy as np

import src.util as util
from src.core.trackset import TrackSet


def test_round_trip(tiny_trackset_json, tmp_path):
    ts = TrackSet(tiny_trackset_json)
    ts.frames[0]["debug"] = {"motion_field": {"type": "motion_field", "data": {"flow": np.arange(8).reshape(2, 2, 2)}}}
    path = str(tmp_path / "run.ubtrk2")
    ts.export_track_file(path)
    assert util.is_ubtrk2_file(path) and not util.is_ubtrk2_file(tiny_trackset_json)
    back = TrackSet(path)
    assert back.frame_times == ts.frame_times and back.metadata["classes"] == ts.metadata["classes"]
    assert back.frames[1]["objects"][1]["box"] == ts.frames[1]["objects"]["1"]["box"]
    assert (back.frames[0]["debug"]["motion_field"]["data"]["flow"] == np.arange(8).reshape(2, 2, 2)).all()

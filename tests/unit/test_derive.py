# Pure-logic tests for the lite dataset import: divisor choice, scaling,
# and annotation subsetting (incl. BDD's sparse 5fps GT case). No ffmpeg.

import src.corpus.derive as dl


def test_choose_divisor():
    assert dl.choose_divisor(30.0, 5) == 6      # meva static -> exactly 5fps
    assert dl.choose_divisor(30.0, 12) == 2     # bdd moving -> 15fps
    assert dl.choose_divisor(29.97, 12) == 2    # NTSC -> 14.985 >= 12
    assert dl.choose_divisor(26.6, 5) == 5      # otw oddball -> 5.32
    assert dl.choose_divisor(4.0, 5) == 1       # below floor: keep everything
    assert dl.choose_divisor(30.0, 30) == 1


def test_scale_dims():
    assert dl.scale_dims(1920, 1080) == (1280, 720)
    assert dl.scale_dims(1080, 1920) == (720, 1280)
    assert dl.scale_dims(1280, 720) == (1280, 720)   # no-op at the cap
    assert dl.scale_dims(640, 640) == (640, 640)     # never upscale
    w, h = dl.scale_dims(1919, 1079)
    assert w <= 1280 and w % 2 == 0 and h % 2 == 0


def _frames(times):
    return [{"frame_time": t, "objects": {}} for t in times]


def test_rewrite_annotation_dense_30fps():
    d = {"metadata": {"frame_rate": 30.0, "width": 1920, "height": 1080,
                      "classes": ["person"]},
         "frames": _frames([i / 30.0 for i in range(300)])}
    out, kept, dropped = dl.rewrite_annotation(d, 30.0, 6, (1280, 720), None,
                                               "/x/video_lite/a.mp4")
    assert kept == 50 and dropped == 250
    # retained frames are EXACTLY the every-6th cadence, times unchanged
    assert out["frames"][1]["frame_time"] == 6 / 30.0
    md = out["metadata"]
    assert md["frame_rate"] == 5.0
    assert (md["width"], md["height"]) == (1280, 720)
    assert md["original_video"] == "/x/video_lite/a.mp4"
    assert md["lite"]["divisor"] == 6


def test_rewrite_annotation_bdd_sparse_gt():
    # BDD: GT only every 6th source frame (5fps on 30fps video). With the
    # moving divisor N=2 every GT frame lands on the retained cadence —
    # nothing may be dropped.
    d = {"metadata": {"frame_rate": 30.0, "width": 1280, "height": 720},
         "frames": _frames([i * 6 / 30.0 for i in range(200)])}
    out, kept, dropped = dl.rewrite_annotation(d, 30.0, 2, (1280, 720), None, "v")
    assert kept == 200 and dropped == 0


def _walk(ids, src_fps):
    # somebody walks right, .01 of the width in each native frame
    return [{"frame_id": i + 1, "frame_time": i / src_fps,
             "objects": {"7": {"box": [i * .01, .2, i * .01 + .1, .6], "class": 0, "conf": 1.0}}} for i in ids]


def test_labels_between_the_retained_pictures_are_moved_not_lost():
    # PersonPath22: labels each 200 ms of 23.976 fps, so on 0, 5, 10, 14, 19, ...
    fps = 24000 / 1001
    ids = [int(k * 0.2 * fps + 0.5) for k in range(20)]
    assert ids[:6] == [0, 5, 10, 14, 19, 24]
    out, kept, _ = dl.rewrite_annotation({"metadata": {}, "frames": _walk(ids, fps)}, fps, 5, (1280, 720), None, "v")
    grid = [round(fr["frame_time"] * fps) for fr in out["frames"]]
    assert grid == list(range(0, ids[-1] + 1, 5))
    for g, fr in zip(grid, out["frames"]):
        assert abs(fr["objects"]["7"]["box"][0] - g * .01) < 1e-3   # where they are in that picture


def test_no_label_is_made_up_in_a_hole_or_beyond_the_ends():
    fps = 24.0
    ids = [2, 7, 12] + [62, 67, 72, 73]        # 2 s without a label
    out, _, _ = dl.rewrite_annotation({"metadata": {}, "frames": _walk(ids, fps)}, fps, 5, (1280, 720), None, "v")
    assert [round(fr["frame_time"] * fps) for fr in out["frames"]] == [5, 10, 65, 70]


def test_time_cap_holds_for_moved_labels():
    fps = 24.0
    out, _, _ = dl.rewrite_annotation({"metadata": {}, "frames": _walk(range(1, 60, 4), fps)}, fps, 5, (1280, 720), 1.0, "v")
    assert out["frames"][-1]["frame_time"] <= 1.0


def test_rewrite_annotation_time_cap():
    d = {"metadata": {"frame_rate": 30.0, "width": 1920, "height": 1080},
         "frames": _frames([i / 30.0 for i in range(9000)])}   # 300s meva
    out, kept, dropped = dl.rewrite_annotation(d, 30.0, 6, (1280, 720), 120.0, "v")
    assert kept == 601                       # 0..120s inclusive at 5fps
    assert out["frames"][-1]["frame_time"] <= 120.0
    assert out["metadata"]["lite"]["max_seconds"] == 120.0

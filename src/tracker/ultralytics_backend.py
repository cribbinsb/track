"""The built-in tracker backend: an Ultralytics detector with one of the
trackers Ultralytics ships (ByteTrack, BoT-SORT, ...).

Config keys (configs/trackers/ultralytics.yaml is a documented example):

  model                   weights name or path, passed to ultralytics.YOLO
  imgsz, conf, iou, device, half    passed to YOLO.track when present
  tracker_args            the Ultralytics tracker yaml, inline; tracker_type
                          selects the tracker and its shipped yaml supplies
                          every key that is not given
  class_map               {output class: [detector class names]}
  min_time_delta_process  minimum seconds between processed frames

Any key may carry a `(hint:x)` variant, which replaces (or, for a section,
is merged over) its base key when the clip's stream_hint is x.
"""
import copy
import logging
import os
import re
import tempfile

import yaml

import src.core.objects as core_objects

DEFAULT_CLASS_MAP = {
    "person": ["person"],
    "vehicle": ["bicycle", "car", "motorcycle", "bus", "train", "truck"],
    "animal": ["bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe"],
}
PREDICT_KEYS = ("imgsz", "conf", "iou", "device", "half")
_VARIANT = re.compile(r"^(.*)\((\w+):([^)]*)\)$")


def _merge(dst, src):
    for k, v in src.items():
        if isinstance(v, dict) and isinstance(dst.get(k), dict):
            _merge(dst[k], v)
        else:
            dst[k] = copy.deepcopy(v)


def resolve_variants(params, hint=None):
    """A copy of params with the `(hint:<hint>)` variants applied and every
    variant key removed. Any other kind of variant raises: this backend has
    no per-class parameters, and ignoring one would let a search spend its
    time on a knob that does nothing."""
    out = {}
    variants = []
    for key, value in params.items():
        m = _VARIANT.match(key) if isinstance(key, str) else None
        if m is None:
            out[key] = resolve_variants(value, hint) if isinstance(value, dict) else value
            continue
        base, axis, name = m.groups()
        if axis != "hint":
            raise ValueError(f"{key}: the ultralytics backend only supports (hint:x) variants")
        if name == hint:
            variants.append((base, resolve_variants(value, hint) if isinstance(value, dict) else value))
    for base, value in variants:
        _merge(out, {base: value})
    return out


def select_frame_times(fps, duration, min_interval, start_time=0.0, end_time=float("inf")):
    """Times of the video frames to process: at least min_interval apart."""
    times = []
    k = 0
    while k / fps <= duration + 1e-6:
        t = k / fps
        k += 1
        if t < start_time or t > end_time:
            continue
        if not times or t - times[-1] >= min_interval - 1e-6:
            times.append(t)
    return times


class UltralyticsTracker:
    def __init__(self, params, track_min_interval, start_time=0, end_time=1e6, classes=None):
        try:
            from ultralytics import YOLO
            from ultralytics.utils.checks import check_yaml
        except ImportError as e:
            raise ImportError("the ultralytics tracker backend needs `pip install ultralytics`") from e

        params = dict(params)
        gt = params.pop("original_trackset", None)
        params = resolve_variants(params, params.get("stream_hint"))
        self.classes = list(classes or ["person"])

        # a negative interval means "leave it to the tracker config"
        interval = track_min_interval if track_min_interval is not None and track_min_interval >= 0 else 0.0
        interval = max(interval, float(params.get("min_time_delta_process", 0.0)))
        self.frame_times = None
        if hasattr(gt, "metadata"):
            self.frame_times = select_frame_times(float(gt.metadata["frame_rate"]), gt.duration_seconds(),
                                                  interval, start_time, end_time)

        tracker_args = dict(params.get("tracker_args") or {})
        tracker_args.setdefault("tracker_type", "bytetrack")
        with open(check_yaml(tracker_args["tracker_type"] + ".yaml")) as f:
            args = yaml.safe_load(f)
        args.update(tracker_args)
        fd, self.tracker_yaml = tempfile.mkstemp(prefix="track_", suffix=".yaml")
        with os.fdopen(fd, "w") as f:
            yaml.safe_dump(args, f)

        # a new YOLO object per clip: tracker state lives in its predictor
        self.model = YOLO(params.get("model", "yolo11n.pt"))
        class_map = params.get("class_map") or DEFAULT_CLASS_MAP
        self.class_index = {}                # detector class id -> index into self.classes
        for det_id, name in self.model.names.items():
            for out_name, det_names in class_map.items():
                if name in det_names and out_name in self.classes:
                    self.class_index[int(det_id)] = self.classes.index(out_name)
        if not self.class_index:
            raise ValueError(f"no class of {params.get('model')} maps onto the requested classes {self.classes}")
        self.predict = {k: params[k] for k in PREDICT_KEYS if k in params}
        logging.debug(f"ultralytics backend: {args['tracker_type']}, classes {self.class_index}")

    def __del__(self):
        path = getattr(self, "tracker_yaml", None)
        if path and os.path.isfile(path):
            os.remove(path)

    def get_frame_times(self):
        """None: every frame of the video."""
        return self.frame_times

    def needs_frames(self):
        return True

    def track_frame(self, frame, time, debug_enable=False):
        result = self.model.track(frame, persist=True, tracker=self.tracker_yaml, verbose=False,
                                  classes=sorted(self.class_index), **self.predict)[0]
        objects = []
        boxes = result.boxes
        if boxes is not None and boxes.id is not None:
            for box, track_id, cl, conf in zip(boxes.xyxyn.tolist(), boxes.id.int().tolist(),
                                               boxes.cls.int().tolist(), boxes.conf.tolist()):
                obj = core_objects.Object(box=[min(1.0, max(0.0, v)) for v in box],
                                          cl=self.class_index[cl], conf=conf, time=time)
                obj.track_id = track_id
                objects.append(obj)
        return {"frame_time": time, "result_type": "tracked_full", "objects": objects}


def create_tracker(params, track_min_interval, debug_enable=False, start_time=0, end_time=1e6, classes=None):
    return UltralyticsTracker(params, track_min_interval, start_time=start_time, end_time=end_time, classes=classes)

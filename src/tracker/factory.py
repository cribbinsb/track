"""Tracker backend selection.

A backend is an importable module that defines

    create_tracker(params, track_min_interval, debug_enable=False,
                   start_time=0, end_time=1e6, classes=None) -> tracker

and optionally run_batch(tests, max_streams). docs/specs/tracker_backends.md
is the full contract. The backend is chosen, in order, by

  1. `tracker_backend:` in the tracker config,
  2. the TRACK_BACKEND environment variable,
  3. the built-in "ultralytics" backend.

A value is either a built-in name or a dotted module path.
"""
import importlib
import os

BUILTIN = {"ultralytics": "src.tracker.ultralytics_backend"}
DEFAULT = "ultralytics"


def backend_name(params=None):
    return (params or {}).get("tracker_backend") or os.environ.get("TRACK_BACKEND") or DEFAULT


def load_backend(params=None):
    name = backend_name(params)
    module = importlib.import_module(BUILTIN.get(name, name))
    if not hasattr(module, "create_tracker"):
        raise TypeError(f"tracker backend {name!r} ({module.__name__}) has no create_tracker()")
    return module


def create_tracker(
    param_dict,
    track_min_interval,
    debug_enable=False,
    start_time=0,
    end_time=1000000.0,
    classes=None,
):
    return load_backend(param_dict).create_tracker(
        param_dict,
        track_min_interval=track_min_interval,
        debug_enable=debug_enable,
        start_time=start_time,
        end_time=end_time,
        classes=classes,
    )

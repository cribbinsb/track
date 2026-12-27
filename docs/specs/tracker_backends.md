# Tracker backends

A backend is a Python module that lets `track`, `compare`, `eval`,
`search` and `test` run a tracker. The built-in one is
`src/tracker/ultralytics_backend.py`; it is a complete example.

## Choosing a backend

In order:

1. `tracker_backend:` in the tracker config yaml,
2. the `TRACK_BACKEND` environment variable,
3. `ultralytics`.

The value is `ultralytics` or a dotted module path that Python can
import, for example `my_package.track_backend`.

## create_tracker (required)

```python
def create_tracker(params, track_min_interval, debug_enable=False,
                   start_time=0, end_time=1e6, classes=None):
    ...
    return tracker
```

- `params`: the tracker config as a dict, with the test's
  `main_config_override` merged in, plus every extra key of the test and
  dataset entries (such as `stream_hint`). `params["original_trackset"]`
  is the clip's GT `TrackSet`; read `metadata["original_video"]` and
  `metadata["frame_rate"]` from it, and nothing else, or the tracker is
  being shown the answers.
- `track_min_interval`: minimum seconds between processed frames. A
  negative value means "use the tracker config".
- `classes`: the output class names to report. An object's class is an
  index into this list.

The returned object has:

| method | meaning |
|---|---|
| `get_frame_times()` | the times, in seconds, that will be passed to `track_frame`, or `None` for every video frame |
| `needs_frames()` | `True` to be given decoded BGR frames, `False` if the backend decodes the video itself |
| `track_frame(frame, time, debug_enable=False)` | the result for one frame, as below |

`track_frame` returns a dict:

| key | meaning |
|---|---|
| `frame_time` | required |
| `objects` | list of `src.core.objects.Object` with `box` (normalised x1, y1, x2, y2), `cl`, `confidence` and `track_id` set; `None` if the frame was not processed |
| `result_type` | optional; a value starting with `skip` marks a frame that was not processed |
| `motion_score`, `motion_roi`, `inference_roi`, `inference_dets`, `clip_embedding` | optional, stored with the run |
| `debug` | optional `{name: {"type": ..., "data": ...}}` overlays |

The viewer draws debug entries of type `detections`, `roi`,
`box_prediction`, `motion_field` and `cost_map`.

## run_batch (optional)

```python
def run_batch(tests, max_streams):
    ...
    return [{"params": test, "result": score, "time": datetime.now()}, ...]
```

By default each clip runs in a worker process with its own tracker. A
runtime that can track many clips on one loaded engine can implement
`run_batch` instead; it is used when the eval yaml sets
`batch_streams: N`. Each test is a dict with `ds_path` (the GT json),
`config`, `min_interval` and the other keys described above. Compute
`score` with
`src.eval.metrics.score_tracksets(TrackSet(test["ds_path"]), tracked, test)`.

## Variants

A config key can have a variant for one kind of clip, written
`key(hint:bodycam)` and selected by the clip's `stream_hint`, or for one
object class, `key(class:vehicle)`. The search can create and tune
variants, but applying them is the backend's job. The Ultralytics backend
supports `hint` variants and raises an error on `class` variants.

`corpus derive` also reads `min_time_delta_process` and its hint variants
from the tracker config, whatever the backend.

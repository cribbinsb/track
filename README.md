# Track

`track` evaluates and tunes multi-object trackers. It answers three
questions:

- **How good is this tracker config?** Run it over a fixed set of
  labelled clips and score it with MOT metrics against one agreed
  objective (`eval`).
- **Which parameter values make it better?** Coordinate-descent search
  over the tracker config, scored on the same objective (`search`).
- **Where do the labelled clips come from?** Importers that turn public
  datasets into one annotation format, and a derivation step that
  produces the copies the tracker is evaluated on (`import`, `corpus`).

It also replays ground truth and tracked runs with overlays (`view`).

The tracker is pluggable. The built-in backend runs an
[Ultralytics](https://github.com/ultralytics/ultralytics) detector with
one of the trackers that ship with it (ByteTrack, BoT-SORT, ...). To
evaluate your own tracker, write a small Python module; see
[docs/specs/tracker_backends.md](docs/specs/tracker_backends.md).

## Quick start

```bash
git clone https://github.com/cribbinsb/track.git
cd track
conda env create -f environment.yml && conda activate track
# or: pip install -r requirements.txt
python -m pytest -q                      # a few seconds, no GPU or data
python -m src.cli --help
```

You also need `ffmpeg` and `ffprobe` on `PATH`. The viewer (`view`,
`--display`) needs `pycairo`, which `requirements.txt` leaves out because
pip builds it from source and needs the cairo headers; the conda
environment includes it. Run every command from the repo root.

A first evaluation, on MOT17 and MOT20:

```bash
export TRACK_MLDATA=/path/to/data        # default: /mldata
# unzip MOT17 and MOT20 into $TRACK_MLDATA/downloaded_datasets/other/
python -m src.cli import mot             # writes the canonical and the eval copies
python -m src.cli track $TRACK_MLDATA/tracking/mot/annotation/MOT17-09.json
python -m src.cli eval --split val --results-location runs/eval/before
```

`eval` reads `configs/search/objective.yaml`, an example over MOT17. Its
clip paths assume `/mldata`; edit them if your data is elsewhere.

## Concepts

### Data tiers

```
$TRACK_MLDATA/downloaded_datasets/        tier 0   raw downloads, never modified
$TRACK_MLDATA/tracking_original/<corpus>/ tier 1   canonical import: video + GT + MANIFEST.json
$TRACK_MLDATA/tracking/<corpus>/          tier 2   derived eval copies: what eval and search read
```

Tier 1 is the source of truth. Tier 2 is disposable: every clip is the
tier-1 clip capped at 1280 on the long side, decimated to the frame rate
the tracker config asks for, and re-encoded without B-frames, with the
annotation subset to the retained frames.
`python -m src.cli corpus derive <corpus>` regenerates it and
`corpus check` verifies it. Full contract:
[docs/specs/data_tiers_and_corpus_registry.md](docs/specs/data_tiers_and_corpus_registry.md).

### Annotations

One json per clip, the same shape in every tier:

```jsonc
{"metadata": {"frame_rate": 10.0, "width": 1280, "height": 720,
              "classes": ["person", "vehicle", "other"],
              "original_video": "/mldata/tracking/mot/video/MOT17-09.mp4",
              "box_convention": "fullbody", "hint": "static", "lite": {...}},
 "frames": [{"frame_id": 1, "frame_time": 0.0,
             "objects": {"0": {"box": [x1, y1, x2, y2], "class": 0, "conf": 1.0}}}]}
```

Boxes are normalised to the frame, so a resolution change never touches
the GT. `frame_time` is seconds on the timeline the tracker sees; eval
interpolates GT between frames, so sparse keyframe GT is fine. Class
`other` is an ignore region: neither a false negative when missed nor a
false positive when matched.

### Supported datasets

The datasets are not included. Download each from its owner and check its
licence.

| `import` name | camera | box convention | notes |
|---|---|---|---|
| mot (MOT17, MOT20) | static and moving | fullbody | crowd scenes, CC BY-NC-SA |
| personpath22 | handheld | visible | keyframe GT |
| jaad | dashcam | fullbody | selected subjects only |
| chirla | static indoor | visible | multi-camera re-id |
| uvg_vcm | static 4K | visible | professional labels |
| bdd100k | dashcam | fullbody | keyframe GT |
| roundabouthd | static 4K | visible | vehicles only |
| meva, otw | static | fullbody / visible | only the scripted actors are labelled |

### The objective

`eval` with no path and `search` read the same yaml, so they cannot
describe different datasets. It lists the clips, tags each with a `group`
and an optional `stream_hint`, names the parameters the search may move,
and names the score:

- per clip and class, `fitness = MOTA - 0.35 * honest_fp_tracks_per_second - 0.002 * fp_per_frame`,
  combined over classes as `fitness_multi` with `fitness_weights`;
- summed within each group;
- averaged across groups with `group_weights` into the `_groupmean` row.

`_groupmean` is the number to quote. `_overall` is box-count weighted and
is not the objective. Details:
[docs/user_guides/optimization_flow.md](docs/user_guides/optimization_flow.md).

## Command line

`python -m src.cli <verb> ...`. `--logging level[:console|file]` goes
before the verb.

| verb | what it does | main options |
|---|---|---|
| `eval [yaml]` | score a tracker; no yaml means the objective config | `--split train\|val\|both`, `--results-location DIR`, `--tracker-config YAML`, `--permissive auto\|on\|off` |
| `search YAML` | coordinate-descent parameter search | see the optimisation guide |
| `test YAML` | benchmark several tracker configs over datasets from a test yaml | |
| `track GT.json` | track one clip with one config and print metrics | `--config`, `--display`, `--output mp4`, `--save-trackset run.ubtrk2` |
| `compare YAML` | several configs over one clip with per-frame MOTA | `--no-display` |
| `view PATH` | replay a GT json or a `.ubtrk2` run with boxes | |
| `import CORPUS` | tier 0 to tier 1 for a known dataset | `--amodal` (personpath22) |
| `corpus build\|verify\|derive\|check CORPUS...` | manifest, hash check, tier-2 derivation, conformance check | `--hint static\|bodycam`, `--divisor N`, `--max-seconds S` |
| `paths` | print every filesystem root in effect | |

`python -m src.eval_compare DIR [DIR ...]` prints two or more eval runs
side by side: both objective rows, the group breakdown and the biggest
per-clip movers. The first directory is the baseline.

## Workflows

**Evaluate a tracker change.** Run the objective before and after,
compare, and quote the group-mean row.

```bash
python -m src.cli eval --split val --results-location runs/eval/before
python -m src.cli eval --split val --results-location runs/eval/after --tracker-config candidate.yaml
python -m src.eval_compare runs/eval/before runs/eval/after
```

**Tune parameters.** `python -m src.cli search configs/search/objective.yaml`.
The results directory gets a text log, a live HTML report and a journal
that `resume_from` can continue. Guide:
[docs/user_guides/optimization_flow.md](docs/user_guides/optimization_flow.md).

**Import a dataset.** Write a parser in `src/formats/<name>.py` and a
`convert_<name>` driver in `src/corpus/importers.py`, declare the corpus
in `src/corpus/manifest.py`, then build, derive and check it. Guide:
[docs/user_guides/import_and_annotation.md](docs/user_guides/import_and_annotation.md).

**Debug one clip.** `view` for the GT, `track --display --save-trackset`
to watch and keep a run, `view run.ubtrk2` to replay it later.

## Configuration

`src/paths.py` resolves every root from the environment:

| variable | default |
|---|---|
| `TRACK_MLDATA` | `/mldata` |
| `TRACK_DOWNLOADS` | `$TRACK_MLDATA/downloaded_datasets` |
| `TRACK_TIER1` | `$TRACK_MLDATA/tracking_original` |
| `TRACK_TIER2` | `$TRACK_MLDATA/tracking` |
| `TRACK_CONFIG_DIR` | `configs/` in this repo |
| `TRACK_TRACKER_CONFIG` | `$TRACK_CONFIG_DIR/trackers/ultralytics.yaml` |
| `TRACK_SEARCH_YAML` | `$TRACK_CONFIG_DIR/search/objective.yaml` |
| `TRACK_BACKEND` | `ultralytics` (used when the tracker config has no `tracker_backend`) |

## Repository layout

| path | contents |
|---|---|
| `configs/` | the default tracker config and the example objective |
| `src/cli.py` | the command line |
| `src/paths.py` | every filesystem root |
| `src/util/` | boxes, tables, drawing, video access, the work queue, the UBTRK2 container |
| `src/core/` | `trackset` (TrackSet: storage, time interpolation), `objects`, `display` (viewer) |
| `src/formats/` | one parser per dataset format |
| `src/corpus/` | `importers` (tier 0 to 1), `manifest` (registry), `derive` (tier 2), `media` (ffprobe/ffmpeg) |
| `src/tracker/` | `factory` (backend selection), `ultralytics_backend`, `run` (drives a tracker into a TrackSet) |
| `src/eval/` | `matching`, `metrics`, `runner` (work queue), `report` (rollups, json and html) |
| `src/track_search.py`, `src/eval_compare.py` | the search loop and the run comparator |
| `tools/camera_motion.py` | classifies clips as static or moving camera |
| `tests/` | pytest suite; `tests/smoke_eval.py` is an end-to-end check |
| `docs/` | guides and specs |

`tests/test_import_graph.py` enforces the import layering and
`tests/test_no_literal_paths.py` keeps filesystem roots inside `paths.py`.

## Licence

[AGPL-3.0](LICENSE). `src/util/ap.py` is adapted from Ultralytics
(AGPL-3.0). The default backend uses the `ultralytics` package, which is
also AGPL-3.0.

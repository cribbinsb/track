# UBTRK2: saved tracker runs

`track --save-trackset run.ubtrk2` stores a run in UBTRK2, and `view`
replays it. The code is `src/util/ubtrk2.py`; the mapping to a TrackSet is
`TrackSet.export_track_file` and `import_track_file`.

UBTRK2 is a sequence of boxes, each a big-endian `uint32` size (header
included), a 4-character type and a payload:

1. `ubtf`: format version (major, minor as `uint16`)
2. `meta`: UTF-8 YAML with `schema_version`, `kind`, `source_video`,
   `frame_rate`, `width`, `height`, `classes`, `payload_encoding`
3. one `fram` box per processed frame

Unknown top-level boxes are skipped. Child boxes of `fram`:

| box | contents |
|---|---|
| `fhdr` | `frame_time`, `result_type`, `motion_score`, `motion_roi`, `inference_roi` |
| `trks` | tracked objects, keyed by track id |
| `dets` | optional raw detector output |
| `dbug` | optional debug overlays, `name -> {type, data}` |
| `imgp` | optional source image path |
| `xtra` | optional map of further fields |

An object record has `box`, `class`, `confidence`, and optionally
`subbox`, `subbox_conf`, `face_points`, `pose_points`, `attrs`,
`reid_vector`, `face_embedding`, `clip_embedding`, `face_jpeg`,
`clip_jpeg` and `fiqa_score`.

Payloads use a small tagged value codec: null, bool, int64, float64,
string, bytes, list, and dict with string keys. Arrays are stored as
`{"__payload_kind__": "ndarray", "dtype", "shape", "codec": "raw", "data"}`
and decoded by `util.decode_payload`. NaN and infinity are rejected.

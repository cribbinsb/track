# Data tiers and the corpus registry

## 1. The three tiers

```
tier 0   /mldata/downloaded_datasets/
         Raw downloads exactly as fetched (zips, raw YUV, AVI, PNG
         sequences). Never modified, never read by eval.

tier 1   /mldata/tracking_original/<corpus>/
             video/<clip>.mp4
             annotation/<clip>.json
             MANIFEST.json
         The canonical import: video, GT and manifest. Append-only: a
         re-import bumps the per-file `version` in the manifest. Video is
         a lossless remux where the source codec allows; otherwise a
         fixed transcode recipe recorded in the manifest.

tier 2   /mldata/tracking/<corpus>/
         The derived eval view, produced by `corpus derive` (section 5).
         Mutable, disposable, re-derivable at any time.
```

Anything in tier 2 must be regenerable from tier 1 plus the recorded
recipe. If losing it would hurt, it belongs in tier 1. Experiments that
want different media or GT change their tier-2 copies, never tier 1.

## 2. MANIFEST.json

One per tier-1 corpus, written only by `src/corpus/manifest.py`:

```jsonc
{
  "corpus": "roundabouthd",
  "license": "unconfirmed: MIT listed for software (Bath 1574)",
  "source_root": "/mldata/downloaded_datasets/other/bath_1574",
  "import_recipe": "import_roundabouthd: ...",
  "gt_passes": [],                      // changes made to the GT after import
  "generated": "...",
  "capabilities": {                     // section 3
    "box_convention": "visible",
    "completeness": "moving_vehicles_only(...)",
    "density": "per_frame",
    "geometry": "medIoU 0.84 (tight)",
    "occlusion": "occl0 2.2%",
    "artifacts": null,
    "approved_uses": ["gate_association"]
  },
  "files": {
    "video/roundabouthd_c001.mp4": {
      "sha256": "...", "bytes": 1937305198, "version": 1,
      "source": {"path": "...", "url": "...", "status": "present"}   // optional
    }
  }
}
```

- `files.*.version` goes up whenever the hash changes on a `build`.
- `files.*.source.status` is `present`, `deleted-refetchable` or
  `unknown-legacy`.
- `capabilities.audit` holds measured GT-quality numbers, if any were
  merged in with `set_audit`.

## 3. Capabilities

What the labels are, and what they may be used for. The `approved_uses`
vocabulary:

| use | meaning |
|---|---|
| screen | may appear in fast screening sets |
| val | may appear in a validation set |
| frozen_test | may appear in a frozen test set |
| gate_detection | may judge detection changes |
| gate_association | may judge association and identity changes |
| fp_gating | its false-positive counts are trustworthy (complete labelling) |
| recall_gating | may judge recall changes |
| train_detector, train_reid, train_joiner | usable as training data |

Partially labelled corpora (JAAD, RoundaboutHD, MEVA, OTW) do not get
`fp_gating` or `recall_gating`: a correct detection of an unlabelled
person would count as a false positive.

`build` refuses a corpus with no capabilities block and `verify` flags a
missing one. `search` logs a warning for clips whose corpus is not
approved for eval or tuning.

The licence of each corpus is recorded in the manifest. Check the
dataset's own terms before you rely on it.

## 4. Workflows

**Import**: see `docs/user_guides/import_and_annotation.md`.

**Replace media or GT**: write the new bytes with the importer, then
`build`; changed files get `version + 1`. If you changed the GT itself,
add an entry to `gt_passes`.

**Check integrity**: `python -m src.cli corpus verify <corpus>` re-hashes
every file and reports missing and unlisted ones.

## 5. Tier-2 derivation

`python -m src.cli corpus derive <corpus> --hint static|bodycam` produces,
per clip:

- video capped at 1280 on the longest side, decimated by an integer
  divisor to the rate that `min_time_delta_process` in the tracker config
  selects for the hint, h264 without B-frames, audio kept when the source
  has it (AAC copied, other codecs re-encoded);
- the annotation subset to the retained frames, with provenance and a
  `source_video` pointer back to tier 1.

The recipe is saved as `derive_recipe.json`, so a bare `derive <corpus>`
reuses it. Clips that are newer than their tier-1 sources are skipped.
NVENC is used when available, with libx264 as the fallback.

If you change `min_time_delta_process`, derive again.

## 6. API

| function | role |
|---|---|
| `manifest.build(corpus)` | hash and write the manifest |
| `manifest.verify(corpus)` | integrity check |
| `manifest.load_capabilities(corpus)`, `allows(corpus, use)` | read the registry |
| `manifest.set_audit(corpus, audit)` | merge measured GT-quality numbers |
| `manifest.set_file_source(corpus, rel, source)` | record where a file came from |
| `derive.derive_tracking(corpus, hint, max_seconds)` | tier-2 derivation |
| `derive.check_tracking(corpus)` | tier-2 conformance check |

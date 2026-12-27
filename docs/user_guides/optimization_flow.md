# Optimising tracker parameters with `search`

How a tracker config gets tuned: what `search` does, how to run it, how
to read what it produces, and how to apply the result without fooling
yourself.

## The pieces

| thing | where | role |
|---|---|---|
| tracker config | `configs/trackers/ultralytics.yaml` | the config being tuned |
| objective yaml | `configs/search/objective.yaml` | which clips, how they are weighted, which parameters move and by how much. Keep exactly one per project. |
| results dir | `result_log_file_path` in the yaml | per-run text log, jsonl journal and live HTML report |
| eval | `python -m src.cli eval` | runs the same yaml once, no search, for before/after comparisons |
| comparator | `python -m src.eval_compare` | prints two eval runs side by side |

Search and eval read the same yaml, so they cannot describe different
datasets. Do not copy the yaml to change a field. Every knob an eval
run needs is a command-line override.

## What the search optimises

Each candidate config is run over every clip in the train split. The
score is built up in layers:

1. **Per clip, per class**: `fitness = MOTA - 0.35 * honest_fp_tracks_per_second - 0.002 * fp_per_frame`.
   `fitness_multi` is the weighted sum over classes present in the
   clip, using `fitness_weights`. A
   class with no GT in a clip contributes nothing rather than zero.
2. **Per group**: clips are tagged with a `group`, such as `static` or
   `moving`. Counts are summed within a group. `clip_weight_cap_pctl`
   scales down any clip whose GT volume is above that percentile of its
   peers, so one crowd clip cannot own a group.
3. **Across groups**: `_groupmean` is the weighted mean of the group
   rollups using `group_weights`. Groups not listed weigh 1.0.

The yaml names the objective explicitly:

```yaml
result_test_opt_key: search_config      # which test block
result_dataset_opt_key: _groupmean      # which rollup row
result_dataset_opt_param: fitness_multi # which column
```

`_groupmean` is the objective. `_overall` is box-count weighted and is
not. Read these three lines before quoting any number.

The `tests.search_config` block carries the eval conditions: the tracker
config path, `min_interval`, `target_classes`, and optional scoring keys.
A `main_config_override` block is merged over the tracker config, for
settings that should differ between eval and normal use.

## Which parameters move

`search_params` lists each tunable with `min`, `max` and `step`:

```yaml
search_params:
  tracker_args.track_low_thresh:
    min: 0.02
    max: 0.3
    step: 0.01
  conf:
    min: 0.05
    max: 0.5
    step: 0.025
    split_hints: [bodycam]       # also tune conf(hint:bodycam)
```

- A bare name is found anywhere in the tracker config tree. A dotted
  path (`tracker_args.match_thresh`) is explicit.
- `split_hints` adds an independent `(hint:bodycam)` variant, so
  moving-camera clips can settle on a different value from static
  ones. `split_classes: [vehicle]` adds a `(class:vehicle)` variant, for
  backends with per-class parameters; the Ultralytics backend has none
  and rejects them. A variant
  that does not yet exist in the config starts at the base value, so
  iteration zero behaves exactly like the unsplit config.
- The starting value comes from the tracker config. Add `initial:` to
  override it.
- Float values are rounded to three decimals, so `step` must be at
  least 0.001.
- `protect: [{group, param, floor}]` at the top level rejects any
  candidate whose group rollup drops below a floor. Use it to say
  "do not break static cameras" as a hard constraint.

## The algorithm

Coordinate descent, one parameter at a time:

1. Score the starting vector on train and on val.
2. For the current parameter, try `value + mult*step` and
   `value - mult*step` in one eval pass. `mult` starts at
   `initial_mult` (4).
3. If either probe beats the best train score, keep it. After three
   improvements in a row on the same parameter, move on. Otherwise
   move to the next parameter.
4. After a full lap with no improvement, halve `mult`. Stop when it
   drops below `final_mult` (0.5).
5. Once at least four iterations have passed since the last validate
   and the best vector has changed, re-score it on the val split and
   log per-group deltas.

Everything scored is memoised by (split, vector), so bouncing off a
range limit or re-visiting a value costs nothing.

One iteration is two candidates over the train split. Time one `eval`
on the train split to estimate a full search, which can take hundreds of
iterations.

## Running it

```
python -m src.cli search configs/search/objective.yaml
```

Before launching:

- Check nothing else heavy is running on the GPU.
- If you changed the yaml or a clip, run a one-clip smoke test first
  so a bad path or a broken annotation fails in a minute, not at
  iteration 40.
- Decide the split. `do_train_split: true` optimises on train and
  validates on val. Setting it false uses every clip for both, which
  gives no overfitting signal at all.

`--tracker-config <path>` on `eval` substitutes a tracker config without
editing the yaml.

To resume a crashed run, add `resume_from: <path to search_journal_*.jsonl>`
to the yaml. Every candidate already scored is loaded into the cache
and the search continues from the same starting vector.

## Watching it

Three files appear in the results dir, all stamped with the start
time:

- `search_log_<stamp>.txt`. One line per iteration: which parameter,
  which direction won, the new score. Validate blocks show the val
  score, per-group levels and deltas since the last validate, and the
  cumulative improvement attributed to each parameter. The log opens
  with registry warnings for corpora not approved for tuning.
- `search_report_<stamp>.html`. Self-contained, regenerated at every
  validate: train trace, val markers, per-group traces, best vector.
  Open it in a browser during the run.
- `search_journal_<stamp>.jsonl`. Every evaluation as one json line.
  This is what `resume_from` reads.

Progress is measured in iterations done and elapsed time, not
estimates.

## Reading the result

The log ends with two vectors: best by train and best by val. They
differ. Prefer the val vector unless a parameter moved in a way that
makes no physical sense, and look at the per-group levels before
trusting a headline gain. A gain on `_groupmean` that comes entirely
from one group while another got worse is not a gain.

Measure the run-to-run spread by repeating an eval of the same config.
An improvement inside that band is noise.

## Applying the result

1. Establish the baseline first:

   ```
   python -m src.cli eval --split val --results-location runs/eval/before
   ```

2. Apply the change to the tracker config, then:

   ```
   python -m src.cli eval --split val --results-location runs/eval/after
   python -m src.eval_compare runs/eval/before runs/eval/after
   ```

   The comparator prints both objective rows, the group breakdown and
   the biggest per-clip movers. The first directory is the baseline
   for deltas.

3. For an A/B that should not touch the tracker config, pass
   `--tracker-config <candidate.yaml>` to `eval` instead.

`eval` with no yaml path runs the objective config. Passing a path
is allowed for one-off probes and prints a loud warning that the
numbers are not comparable with search scores.

## Things that go wrong

- **Wrong row.** `_overall` is not the objective. Read
  `result_dataset_opt_key` in the yaml.
- **Family not included.** A dataset entry whose `family` is missing
  from `include_families` is skipped silently.
- **Knob not live.** A parameter name that matches nothing in the
  config raises at startup. A parameter that matches but is ignored by
  the tracker build does not. Prove a new knob changes behaviour with
  a log line or counter before spending a day searching it.
- **Variants the backend rejects.** See `docs/specs/tracker_backends.md`.
- **Two configs called canonical.** If you find yourself wanting a
  second search yaml with different weights, stop: scores from the two are not
  comparable.

# Testing

## 1. Unit suite (seconds, no GPU, no data)

```
python -m pytest -q
```

Parsers on tiny fixtures, the media recipes pinned to their ffmpeg command
lines, the metrics, the search logic, the CLI, backend selection, and two
structure tests:

- `tests/test_import_graph.py`: the allowed import edges between the
  package layers.
- `tests/test_no_literal_paths.py`: no `/mldata`, `/home` or `~/` literal
  outside `src/paths.py`.

CI runs this suite on every push.

## 2. Smoke eval (needs data)

```
python tests/smoke_eval.py --out runs/smoke/before
python tests/smoke_eval.py --compare runs/smoke/before runs/smoke/after
```

Runs the first three clips of the objective (`--clips` picks others)
through the real eval path. The compare reports every clip and rollup cell
that differs; float differences under 1e-9 relative are treated as
summation noise. `provenance.json` records the hashes of the two yamls and
the git revision, so a config edit shows up in the comparison.

## 3. Corpus and full-eval checks (by hand)

```
python -m src.cli corpus verify <corpus>      # tier-1 hashes
python -m src.cli corpus check <corpus>       # tier-2 conformance
python -m src.cli eval --split val --results-location runs/eval/<name>
python -m src.eval_compare runs/eval/<before> runs/eval/<name>
```

Mark tests that need a GPU with `@pytest.mark.gpu` and tests that read the
corpora with `@pytest.mark.data`; CI skips both.

Do not add `__init__.py` under `tests/`, and keep test basenames unique
across subdirectories.

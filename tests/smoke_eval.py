#!/usr/bin/env python
"""Smoke eval: a few clips of the objective, compared exactly between runs.

Builds a one-off eval yaml FROM the objective config at run time (so it
cannot drift from it), runs it, and writes the eval's results-*.json plus
a provenance.json (sha256 of the objective and tracker yamls, git rev,
dirty files) into --out.

    python tests/smoke_eval.py --out runs/smoke/before [--clips NAME ...]
    python tests/smoke_eval.py --compare runs/smoke/before runs/smoke/after

--clips defaults to the first three datasets of the objective. --compare
checks every clip and metric, exits 1 and prints every differing cell.
"""
import argparse
import glob
import hashlib
import json
import os
import subprocess
import sys

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)      # run as a script, sys.path starts at tests/
import src.paths as paths  # noqa: E402

OBJECTIVE = paths.search_yaml()
# keys copied from the objective
COPY_KEYS = ("result_test_opt_key", "result_dataset_opt_key",
             "result_dataset_opt_param", "fitness_weights", "tests", "classes",
             "columns", "sort_key", "batch_streams")



def build_yaml(out_dir, objective=OBJECTIVE, clips=None):
    c = yaml.safe_load(open(objective))
    e = {k: c[k] for k in COPY_KEYS if k in c}
    e["datasets"] = {k: c["datasets"][k] for k in clips or list(c["datasets"])[:3]}
    e["num_workers"] = 1
    e["results_location"] = out_dir
    return e


def _sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def provenance(objective=OBJECTIVE):
    tracker_cfg = yaml.safe_load(open(objective))["tests"]["search_config"]["config"]
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True,
                                    text=True).stdout.strip()
    return {"objective_yaml": objective, "objective_sha256": _sha(objective),
            "tracker_config": tracker_cfg, "tracker_config_sha256": _sha(tracker_cfg),
            "git_head": git("rev-parse", "HEAD"),
            "git_dirty": git("status", "--short").split("\n") if git("status", "--short") else []}


def load_rows(out_dir):
    paths = sorted(glob.glob(os.path.join(out_dir, "results-*.json")))
    if not paths:
        raise SystemExit(f"no results-*.json in {out_dir}")
    d = json.load(open(paths[-1]))
    (test,) = d["tests"].values()
    return paths[-1], test


REL_TOL = 1e-9   # below this a float difference is summation-order noise (seen: MOTP, 1 ulp)


def _same(x, y):
    if isinstance(x, float) and isinstance(y, float):
        return x == y or abs(x - y) <= REL_TOL * max(abs(x), abs(y))
    return x == y


def compare(a_dir, b_dir):
    """Cell-by-cell diff of every clip and rollup metric. Float cells within
    REL_TOL (relative) are reported as ulp-level noise, not differences.
    Returns the list of differing cells (empty = identical)."""
    pa, ta = load_rows(a_dir)
    pb, tb = load_rows(b_dir)
    diffs = []
    noise = []
    for section in ("clips", "groups", "overall", "groupmean", "arithmean"):
        va, vb = ta.get(section), tb.get(section)
        if section in ("clips", "groups"):
            for key in sorted(set(va) | set(vb)):
                ra, rb = va.get(key), vb.get(key)
                if ra is None or rb is None:
                    diffs.append((section, key, "<missing>", ra is None, rb is None)); continue
                for m in sorted(set(ra) | set(rb)):
                    if ra.get(m) != rb.get(m):
                        (noise if _same(ra.get(m), rb.get(m)) else diffs).append(
                            (section, key, m, ra.get(m), rb.get(m)))
        else:
            for m in sorted(set(va or {}) | set(vb or {})):
                x, y = (va or {}).get(m), (vb or {}).get(m)
                if x != y:
                    (noise if _same(x, y) else diffs).append((section, "", m, x, y))
    print(f"A: {pa}\nB: {pb}")
    for f in ("provenance.json",):
        qa, qb = os.path.join(a_dir, f), os.path.join(b_dir, f)
        if os.path.isfile(qa) and os.path.isfile(qb):
            ja, jb = json.load(open(qa)), json.load(open(qb))
            for k in ("objective_sha256", "tracker_config_sha256", "git_head"):
                flag = "" if ja.get(k) == jb.get(k) else "   <-- DIFFERS"
                print(f"  {k}: {str(ja.get(k))[:12]} vs {str(jb.get(k))[:12]}{flag}")
    for d in noise:
        print("   ulp-level noise (ignored):", *d)
    if diffs:
        print(f"{len(diffs)} differing cells:")
        for d in diffs:
            print("  ", *d)
    else:
        print("identical: every clip and rollup metric matches" + (f" ({len(noise)} ulp-level float cells ignored)" if noise else ""))
    return diffs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", help="results dir (eval writes results-*.json here)")
    ap.add_argument("--compare", nargs=2, metavar="DIR", help="exact-diff two results dirs")
    ap.add_argument("--clips", nargs="+", default=None, help="objective dataset names")
    a = ap.parse_args()
    if a.compare:
        sys.exit(1 if compare(*a.compare) else 0)
    if not a.out:
        ap.error("--out or --compare required")
    os.makedirs(a.out, exist_ok=True)
    ypath = os.path.join(a.out, "smoke.yaml")
    with open(ypath, "w") as f:
        yaml.safe_dump(build_yaml(a.out, clips=a.clips), f)
    with open(os.path.join(a.out, "provenance.json"), "w") as f:
        json.dump(provenance(), f, indent=1)
    cmd = [sys.executable, "-m", "src.cli", "eval", ypath, "--split", "both"]
    print("+", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, cwd=ROOT)
    sys.exit(r.returncode)


if __name__ == "__main__":
    main()

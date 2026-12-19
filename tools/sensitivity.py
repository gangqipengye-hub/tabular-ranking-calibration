"""Independent stratified and row-order diagnostics. Use Python 3.13 and NumPy 2.3.5.

Run python -B sensitivity.py to print the results on stdout. Pass --save-new
once to create sensitivity.json in results (refuses overwrite).
All evidence, author predictions and summaries are opened read-only.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parents[1] / 'results'
PROJECT = HERE.parents[2]
EVIDENCE = HERE.parent / "evidence"
DEFAULT_RAW = PROJECT / "A100_20261219" / "session_041948" / "CPU_REPORT" / "BINARY_V1"
SEEDS = (42, 102, 202)
MODES = ("raw", "temperature", "isotonic")
MODELS = ("XGBoost", "LightGBM", "CatBoost", "TabularMLP", "TabularResNet",
          "PLRResNet", "GPR-Net")
B = 1000
N = 500_000


def read(path):
    return json.loads(path.read_bytes())


def check_inputs(raw):
    inventory = {key: (n, sha) for key, n, sha, _ in read(EVIDENCE / "drive_checksums.json")}
    keys = []
    for dataset in ("airlines", "higgs"):
        keys.append(f"{dataset}/rows.npz")
        for seed in SEEDS:
            keys.extend(f"{dataset}/{seed}/{m}.npz" for m in MODELS)
    for key in keys:
        nbytes, digest = inventory[key]
        path = raw / key
        with path.open("rb") as handle:
            if path.stat().st_size != nbytes or hashlib.file_digest(handle, "sha256").hexdigest() != digest:
                raise ValueError(f"Input digest mismatch for {key}")
    return len(keys)


def labels(raw, dataset):
    with np.load(raw / dataset / "rows.npz", allow_pickle=False) as data:
        y = data["y_test"]
        if len(y) != N or not np.all(np.diff(data["id_test"]) > 0):
            raise ValueError("Unexpected test order or length")
        return y


def probability(raw, dataset, seed, model, mode):
    with np.load(raw / dataset / str(seed) / f"{model}.npz", allow_pickle=False) as data:
        return data["p_" + mode]


def mass_sensitivity(raw, dataset, seed):
    """Use one shared row permutation for all seven models and the labels."""
    y = labels(raw, dataset)
    meta = read(EVIDENCE / "BINARY_V1" / dataset / str(seed) / "comparison.json")
    scores = meta["modes"]["isotonic"]["metrics"]
    logloss = np.round([scores[m]["logloss"] for m in MODELS], 12)
    orders = {"source": np.arange(N), "reverse": np.arange(N - 1, -1, -1),
              "shuffle42": np.random.default_rng(42).permutation(N)}
    by_order = {k: [] for k in orders}
    for model in MODELS:
        p = probability(raw, dataset, seed, model, "isotonic")
        residual = p - y
        for name, row in orders.items():
            idx = row[np.argsort(p[row], kind="stable")]
            ece = sum(abs(chunk.sum()) for chunk in np.array_split(residual[idx], 15)) / N
            if name == "source" and abs(ece - scores[model]["ece15_equal_mass"]) > 1e-12:
                raise ValueError("Source-order ECE did not reproduce")
            by_order[name].append(float(ece))
    a, b = np.triu_indices(len(MODELS), 1)
    outputs = {}
    for name, values in by_order.items():
        e = np.round(values, 12)
        direction = np.sign(e[a] - e[b])
        if name == "source":
            reference = direction
        changed = np.flatnonzero(direction != reference)
        outputs[name] = {
            "D": int(np.sum((logloss[a] - logloss[b]) * direction < 0)),
            "ece_leader": MODELS[int(np.argmin(e))],
            "ece_order_changes_vs_source": len(changed),
            "changed_pairs": [[MODELS[a[k]], MODELS[b[k]]] for k in changed],
            "ece": dict(zip(MODELS, values)),
        }
    return {"dataset": dataset, "seed": seed, "mode": "isotonic", "orders": outputs}


def fixed_class_counts(raw, seed):
    """Fixed first and second by observed 15-bin ECE. No reselection per draw."""
    y = labels(raw, "airlines")
    groups = [np.flatnonzero(y == label) for label in (0, 1)]
    if [len(g) for g in groups] != [417482, 82518]:
        raise ValueError("Unexpected class counts")
    order = np.concatenate(groups)
    with (EVIDENCE / "BINARY_V1" / "panels.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = {r["mode"]: r for r in csv.DictReader(f)
                if r["data"] == "airlines" and int(r["seed"]) == seed}
    predictors = []
    edges = np.linspace(0.0, 1.0, 16)[1:-1]
    for mode in MODES:
        row = rows[mode]
        point = []
        for m in (row["ece_leader"], row["runner"]):
            p = probability(raw, "airlines", seed, m, mode)
            bins = np.searchsorted(edges, p[order], side="right")
            residual = np.ascontiguousarray((p - y)[order], dtype=float)
            predictors.append((bins, residual))
            point.append(np.abs(np.bincount(bins, weights=residual, minlength=15)).sum() / N)
        if abs(point[1] - point[0] - float(row["leader_gap"])) > 1e-12:
            raise ValueError("Observed gap did not reproduce")
    rng = np.random.default_rng(9000 + seed)
    boot = np.empty((B, len(predictors)))
    weights = np.empty(N, dtype=float)
    scratch = np.empty_like(weights)
    for draw in range(B):
        offset = 0
        for group in groups:
            n = len(group)
            weights[offset:offset + n] = np.bincount(rng.integers(0, n, n), minlength=n)
            offset += n
        for j, (bins, residual) in enumerate(predictors):
            np.multiply(weights, residual, out=scratch)
            errors = np.bincount(bins, weights=scratch, minlength=15)
            boot[draw, j] = np.abs(errors).sum() / N
    outputs = []
    for j, mode in enumerate(MODES):
        r = rows[mode]
        gap = boot[:, 2*j + 1] - boot[:, 2*j]
        lo, hi = np.quantile(gap, [.025, .975], method="linear")
        outputs.append({
            "dataset": "airlines", "seed": seed, "mode": mode,
            "ece_leader": r["ece_leader"], "runner": r["runner"],
            "observed_gap": float(r["leader_gap"]),
            "reported_ordinary_CI": [float(r["lo"]), float(r["hi"])],
            "fixed_class_CI": [float(lo), float(hi)],
            "fixed_class_includes_zero": bool(lo <= 0 <= hi),
            "draws_strictly_preferring_first_over_second": int((gap > 0).sum()),
        })
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=DEFAULT_RAW)
    parser.add_argument("--save-new", action="store_true")
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=3)
    args = parser.parse_args()
    verified = check_inputs(args.raw)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(fixed_class_counts, args.raw, seed) for seed in SEEDS]
        mass = [mass_sensitivity(args.raw, d, s) for d in ("airlines", "higgs") for s in SEEDS]
        paired = [r for job in futures for r in job.result()]
    output = {
        "scope": "Post-hoc referee diagnostics on fixed predictions. No retraining.",
        "python": sys.version.split()[0], "numpy": np.__version__,
        "npz_files_verified_against_drive_checksums": verified,
        "mass_method": "Isotonic. Stable ascending sort in source, reverse or NumPy default_rng(42) "
                       "permuted row order, common across predictors. Split into 15 equal-count "
                       "groups with numpy.array_split. Compare with fixed log loss at 12 decimals.",
        "mass_order_sensitivity": mass,
        "paired_method": "Airlines. Fixed first two observed 15-bin ECE models. Gap is second minus "
                         "first in unscaled ECE units. In each of 1000 paired draws, use "
                         "default_rng(9000 + seed), sample with replacement within y=0 then y=1 "
                         "(417482 negatives and 82518 positives), sharing weights across predictors "
                         "and modes. Linear percentile endpoints. Ordinary intervals from panels.csv.",
        "airlines_fixed_class_bootstrap": paired,
        "airlines_intervals_including_zero": sum(r["fixed_class_includes_zero"] for r in paired),
    }
    result = json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.save_new:
        with (HERE / "sensitivity.json").open("x", encoding="utf-8", newline="\n") as file:
            file.write(result)
    else:
        print(result, end="")


if __name__ == "__main__":
    main()


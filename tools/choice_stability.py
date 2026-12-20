"""Post hoc HIGGS model choices and two-sided leader gaps on both tasks.

Run python -B tools/choice_stability.py to regenerate all six CSVs. Add
--rows row_outputs.zip to recompute the 20-bin ECE array from the fixed
test predictions and common bootstrap weights (g++/C++17). No model or
calibration map is trained here.

higgs_ece20.npy axes: observation 0 then draws 1 to 1000, training seed
(42, 102, 202), candidate (raw, temperature, isotonic in that order, with
the seven MODELS in each block). Log loss is independent of the ECE grid.
The cap and all sensitivity checks were chosen after inspecting the data.
"""

import argparse
import csv
import ctypes as ct
import hashlib
import io
import json
import os
import subprocess
import tempfile
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from selection_geometry import MODELS, ROOT, SEEDS, read_scores

OUT = ROOT / "results/choices"
E20 = OUT / "higgs_ece20.npy"
MAPS = ("raw", "temperature", "isotonic")
LABELS = [m + "/" + kind for kind in MAPS for m in MODELS]
N = len(MODELS)
TEMP_RES = LABELS.index("TabularResNet/temperature")
MLP = MODELS.index("TabularMLP")
CAP = 0.004
CAPS = (
    0.00380,
    0.00390,
    0.00392,
    0.00395,
    0.00399,
    CAP,
    0.00401,
    0.00405,
    0.00410,
    0.00420,
)


def read(path):
    with (ROOT / path).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def save(name, rows):
    with (OUT / (name + ".csv")).open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def row_replay(archive, fixed):
    """Recreate the extra grid from row data. Keep exact boundary ties on the right."""
    checksums = {
        path: sha
        for path, _, sha, _ in json.loads(
            (ROOT / "evidence/drive_checksums.json").read_bytes()
        )
    }

    def load(file_name):
        path = "higgs/" + file_name + ".npz"
        with zipfile.ZipFile(archive) as z:
            data = z.read("original_npz/" + path)
        assert hashlib.sha256(data).hexdigest() == checksums[path], path
        return np.load(io.BytesIO(data), allow_pickle=False)

    with load("rows") as labels:
        y = labels["y_test"].astype("f8")
    n = len(y)
    meta = json.loads((ROOT / "results/resampling.json").read_bytes())
    B = meta["n"]
    spec = meta["arrays"]["higgs_test"]
    assert n == spec["rows"] == 500000 and y.sum() == 264507 and B == 1000
    edges = np.linspace(0, 1, 21)[1:-1]
    scores = np.empty((B + 1, len(SEEDS), len(LABELS)))
    with tempfile.TemporaryDirectory() as tmp:
        libpath = Path(tmp) / ("sums.dll" if os.name == "nt" else "sums.so")
        subprocess.run(
            [
                "g++",
                "-O3",
                "-ffp-contract=off",
                "-std=c++17",
                "-shared",
                "-static" if os.name == "nt" else "-fPIC",
                str(ROOT / "tools/bin_sums.cpp"),
                "-o",
                str(libpath),
            ],
            check=True,
        )
        weight_path = Path(tmp) / "weights.npy"
        weights = np.lib.format.open_memmap(
            weight_path, mode="w+", dtype=np.uint8, shape=(B, n)
        )
        rng = np.random.default_rng(spec["seed"])
        for b in range(B):
            mult = np.bincount(rng.integers(0, n, n), minlength=n)
            assert mult.max() < 256 and mult.sum() == n
            weights[b] = mult
        weights.flush()
        with weight_path.open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == spec["sha256"]
        lib = ct.CDLL(str(libpath))
        fn = lib.sums
        fn.restype = None
        fn.argtypes = [ct.c_void_p] * 4 + [ct.c_int] * 2

        def job(pair):
            i, m = pair
            with load(f"{SEEDS[i]}/{MODELS[m]}") as arr:
                for j, kind in enumerate(MAPS):
                    col = j * N + m
                    p = arr["p_" + kind].astype("f8")
                    assert p.shape == (n,) and np.all((p >= 0) & (p <= 1))
                    # Spot-check the published 15-bin scores and bin-independent loss.
                    u = p.clip(1e-15, 1 - 1e-15)
                    loss = -np.where(y == 1, np.log(u), np.log1p(-u))
                    residual = np.ascontiguousarray(p - y)
                    bin15 = np.searchsorted(
                        np.linspace(0, 1, 16)[1:-1], p, side="right"
                    )
                    bins = np.searchsorted(edges, p, side="right").astype("u1")
                    # The shared kernel allocates 60 columns. Use only columns 0 to 19.
                    sums = np.zeros((B, 60))
                    fn(
                        weights.ctypes.data,
                        bins.ctypes.data,
                        residual.ctypes.data,
                        sums.ctypes.data,
                        n,
                        B,
                    )
                    scores[1:, i, col] = np.abs(sums[:, :20]).sum(1) / n
                    scores[0, i, col] = (
                        np.abs(np.bincount(bins, weights=residual)).sum() / n
                    )
                    for draw in (0, 1, 716, 1000):
                        w = 1 if draw == 0 else weights[draw - 1]
                        direct = [
                            np.abs(np.bincount(b, weights=w * residual)).sum() / n
                            for b in (bin15, bins)
                        ]
                        assert (
                            np.max(
                                np.abs(
                                    fixed[draw, i, col] - [(w * loss).mean(), direct[0]]
                                )
                            )
                            < 1e-12
                        )
                        assert abs(scores[draw, i, col] - direct[1]) < 1e-12

        try:
            pairs = [(i, j) for i in range(len(SEEDS)) for j in range(N)]
            with ThreadPoolExecutor(3) as pool:
                list(pool.map(job, pairs))
        finally:
            weights = fn = None
            if os.name == "nt":
                import _ctypes

                _ctypes.FreeLibrary(lib._handle)
    if E20.exists():
        assert np.max(abs(scores - np.load(E20, allow_pickle=False))) < 1e-12
    np.save(E20, scores)
    print(
        "Verified row hashes and test draws. Rebuilt 20-bin ECE",
        scores.shape,
        flush=True,
    )


def higgs_scores():
    obs = {
        (r["dataset"], int(r["seed"]), r["model"], r["mode"]): [
            float(r[k]) for k in ("logloss", "ece15")
        ]
        for r in read("evidence/BINARY_V1/scores.csv")
    }
    maps = list(read_scores("higgs", obs))
    assert tuple(k for k, _ in maps) == MAPS
    fixed = np.concatenate([v for _, v in maps], axis=2).transpose(1, 0, 2, 3)
    assert fixed.shape == (1001, 3, 21, 2) and np.isfinite(fixed).all()
    return fixed


def front(v):
    """True for candidates not beaten on both scores, with both minimized."""
    return ~((v[..., :, None, :] > v[..., None, :, :]).all(-1)).any(-1)


def kept(v):
    """The leaders on each metric agree with draw 0 at every supplied seed."""
    winners = v.argmin(-2)
    return (winners == winners[:1]).reshape(len(v), -1).all(1)


def choice(v, cap):
    """Eligible candidates have ECE <= cap. Return -1 if none qualify."""
    ok = v[..., 1] <= cap
    return np.where(ok.any(-1), np.where(ok, v[..., 0], np.inf).argmin(-1), -1)


def name(i):
    return LABELS[i] if i >= 0 else "infeasible"


def choices(k, scores, output):
    # Use arithmetic means of the two separate scores, never pooled predictions.
    avg = scores.mean(1).round(12)
    fit = scores.round(12)
    raw = avg[:, :N]
    original_fits = fit[:, :, :N]
    all_draws = np.arange(len(avg)) > 0
    eligible = all_draws & kept(original_fits) & kept(raw)
    ff = front(original_fits)
    mf = front(raw)
    changed = (mf != mf[:1]).any(1)
    any_fit = (ff != ff[:1]).any((1, 2))
    only_mean = eligible & changed & ~any_fit
    expanded_mean = all_draws & kept(avg)
    expanded_joint = expanded_mean & kept(fit)
    # Compare with Table B.3 before computing the decision cross-tabulation.
    ref = next(
        r
        for r in read("results/robustness/cross_grid.csv")
        if int(r["bins"]) == k and r["selection"] == "matched_per_grid"
    )
    assert [
        eligible.sum(),
        (eligible & any_fit).sum(),
        (eligible & changed).sum(),
        only_mean.sum(),
    ] == [int(ref[key]) for key in ["eligible", "any_fit", "mean_changed", "mean_only"]]
    q = choice(raw, CAP)
    r = choice(avg, CAP)
    seed_choices = choice(original_fits, CAP)
    assert np.all(q >= 0) and np.all(r >= 0)
    assert np.all(mf[np.arange(len(q)), q])
    # The raw mean-frontier and decision use the same baseline and draw set.
    for flag, label in [(False, "unchanged"), (True, "changed")]:
        subset = eligible & (changed == flag)
        output["cross_tab"].append(
            dict(
                bins=k,
                frontier=label,
                unchanged=(q[subset] == q[0]).sum(),
                changed=(q[subset] != q[0]).sum(),
                total=subset.sum(),
            )
        )
    # Positive margins mean that the specified candidate beats all rivals.
    margin = np.delete(avg[:, :, 0], TEMP_RES, axis=1).min(1) - avg[:, TEMP_RES, 0]
    assert margin.min() > 0 and avg[:, TEMP_RES, 1].max() <= CAP
    screens = {
        "all": all_draws,
        "raw_eligible": eligible,
        "raw_mean_only": only_mean,
        "expanded_mean": expanded_mean,
        "expanded_joint": expanded_joint,
    }
    for label, subset in screens.items():
        if not subset.any():
            continue
        output["summary"].append(
            dict(
                bins=k,
                screen=label,
                n=subset.sum(),
                raw_changes=(q[subset] != q[0]).sum(),
                expanded_changes=(r[subset] != r[0]).sum(),
                temperature_resnet_selected=(r[subset] == TEMP_RES).sum(),
                max_temperature_resnet_ece=avg[subset, TEMP_RES, 1].max(),
                min_temperature_resnet_loss_margin=margin[subset].min().round(12),
                raw_original=name(q[0]),
                expanded_original=name(r[0]),
                **{m: int((q[subset] == i).sum()) for i, m in enumerate(MODELS)},
            )
        )
        # Keep the draw IDs fixed for all illustrative caps, including the seven
        # cases selected solely on raw 20-bin frontier changes.
        for cap in CAPS:
            u = choice(raw, cap)
            v = choice(avg, cap)
            output["thresholds"].append(
                dict(
                    bins=k,
                    screen=label,
                    cap=cap,
                    n=subset.sum(),
                    raw_mlp_selected=(u[subset] == MLP).sum(),
                    temperature_resnet_selected=(v[subset] == TEMP_RES).sum(),
                    raw_changes=(u[subset] != u[0]).sum(),
                    expanded_changes=(v[subset] != v[0]).sum(),
                    raw_infeasible=(u[subset] < 0).sum(),
                    expanded_infeasible=(v[subset] < 0).sum(),
                    raw_original=name(u[0]),
                    expanded_original=name(v[0]),
                )
            )
    for i in range(len(avg)):
        output["draws"].append(
            dict(
                bins=k,
                draw=i,
                raw_eligible=int(eligible[i]),
                any_fit_front_change=int(any_fit[i]),
                mean_front_change=int(changed[i]),
                raw_mean_only=int(only_mean[i]),
                expanded_mean=int(expanded_mean[i]),
                expanded_joint=int(expanded_joint[i]),
                raw_choice=name(q[i]),
                expanded_choice=name(r[i]),
                **{
                    "raw_choice_" + str(seed): name(seed_choices[i, j])
                    for j, seed in enumerate(SEEDS)
                },
                temperature_resnet_loss=avg[i, TEMP_RES, 0],
                temperature_resnet_ece=avg[i, TEMP_RES, 1],
                temperature_resnet_loss_margin=margin[i].round(12),
            )
        )
        if k == 20 and (i == 0 or only_mean[i]):
            for j, model in enumerate(LABELS):
                output["examples"].append(
                    dict(
                        draw=i,
                        candidate=model,
                        mean_loss=avg[i, j, 0],
                        mean_ece=avg[i, j, 1],
                        feasible=int(avg[i, j, 1] <= CAP),
                        selected_raw=int(q[i] == j),
                        selected_expanded=int(r[i] == j),
                    )
                )


def switch_gaps():
    """Use the same two classifiers before and after refitting, on the same rows."""
    rows = []
    for task in ("airlines", "higgs"):
        for mode, col, suffix in [
            ("temperature", 3, "refit"),
            ("isotonic", 5, "iso_scipy"),
        ]:
            totals = np.zeros(4, dtype=int)
            for seed in SEEDS:
                path = ROOT / f"results/{task}/{seed}"

                def ece(source, column):
                    return np.column_stack(
                        [
                            np.load(path / f"{m}_{source}.npy", allow_pickle=False)[
                                :, column
                            ]
                            for m in MODELS
                        ]
                    ).round(12)

                a, b = ece("fixed", col), ece(suffix, 1)
                assert a.shape == b.shape == (1000, N)
                old, new = a.argmin(1), b.argmin(1)
                sw = old != new
                idx = np.arange(len(old))
                pre = a[idx, new] - a[idx, old]
                post = b[idx, old] - b[idx, new]
                # This last diagnostic uses each ranking's own runner-up.
                clear = np.minimum(
                    *[np.diff(np.sort(s, axis=1)[:, :2], axis=1)[:, 0] for s in (a, b)]
                )
                totals += [
                    sw.sum(),
                    (sw & (post > 0.001)).sum(),
                    (sw & (pre > 0.001) & (post > 0.001)).sum(),
                    (sw & (clear > 0.001)).sum(),
                ]
            ref = next(
                r
                for r in read("results/robustness/switches.csv")
                if r["task"] == task and r["method"] == mode
            )
            assert totals[:3].tolist() == [
                int(ref[k]) for k in ("switches", "over001", "both_over001")
            ]
            rows.append(
                dict(
                    dataset=task,
                    map=mode,
                    switches=totals[0],
                    refit_gap_gt_001=totals[1],
                    both_gaps_gt_001=totals[2],
                    both_top_two_gt_001=totals[3],
                )
            )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rows", type=Path, help="rebuild HIGGS ECE20 from row_outputs.zip first"
    )
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    fixed = higgs_scores()
    if args.rows:
        row_replay(args.rows, fixed)
    e20 = np.load(E20, allow_pickle=False)
    assert e20.shape == fixed.shape[:-1] and np.isfinite(e20).all()
    output = {
        key: [] for key in ("cross_tab", "draws", "summary", "examples", "thresholds")
    }
    choices(15, fixed, output)
    choices(20, np.stack([fixed[..., 0], e20], axis=-1), output)
    output["switches"] = switch_gaps()
    for key, rows in output.items():
        save(key, rows)
        print(key, len(rows), "rows")


if __name__ == "__main__":
    main()

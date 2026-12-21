"""Check fixed-map decisions independently using the original row archive.

Run python -B tools/check_fixed_decisions.py row_outputs.zip --workers 3.
Optional CPU check with Numba and NumPy. No scorer or selection function
from the main analysis is imported. Recreates the per-candidate discrepancy
file and checks winners and frontier membership for all 1,001 samples.
"""

import argparse
import csv
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
from numba import get_num_threads, njit, prange, set_num_threads

home = Path(__file__).resolve().parents[1]
out = home / "results"


def loadrows(s):
    with (home / s).open("r", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def save(name, rows):
    with (out / name).open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


m = "XGBoost LightGBM CatBoost TabularMLP TabularResNet PLRResNet GPR-Net".split()
ss = [42, 102, 202]
kinds = ["raw", "temperature", "isotonic"]
names = [i + "/" + j for j in kinds for i in m] + ["none"]
o = {
    (q["dataset"], int(q["seed"]), q["model"], q["mode"]): [
        float(q["logloss"]),
        float(q["ece15"]),
    ]
    for q in loadrows("evidence/BINARY_V1/scores.csv")
}


def values(task, grid=15):
    x = np.empty((1001, 3, 21, 2))
    for si, s in enumerate(ss):
        for j, clf in enumerate(m):
            path = home / "results" / task / str(s)
            fx = np.load(path / (clf + "_fixed.npy"), allow_pickle=False)
            x[1:, si, j::7, :] = fx.reshape(1000, 3, 2)
            x[0, si, j::7, :] = [o[task, s, clf, z] for z in kinds]
    if grid == 20:
        assert task == "higgs"
        x[:, :, :, 1] = np.load(
            home / "results/choices/higgs_ece20.npy", allow_pickle=False
        )
    assert np.isfinite(x).all()
    return x


def choose(z, t=0.004):
    # Among the feasible candidates only, minimize natural-log loss.
    ok = z[..., 1] <= t
    return np.where(ok.any(-1), np.argmin(np.where(ok, z[..., 0], np.inf), -1), -1)


def fronts(arr):
    # Sort from the smallest loss. Record each new minimum of ECE.
    assert (np.diff(np.sort(arr[..., 0], axis=-1), axis=-1) > 0).all()
    order = np.argsort(arr[..., 0], axis=-1)
    e = np.take_along_axis(arr[..., 1], order, axis=-1)
    mask = np.concatenate(
        [
            np.ones_like(e[..., :1], bool),
            e[..., 1:] < np.minimum.accumulate(e[..., :-1], axis=-1),
        ],
        axis=-1,
    )
    return np.take_along_axis(mask, order.argsort(axis=-1), -1)


# Independent CPU test-row replay for all fixed candidates, without the repository's compiled routines.
meta = json.loads((home / "results/resampling.json").read_bytes())["arrays"]
digests = {
    k: v
    for k, _, v, _ in json.loads((home / "evidence/drive_checksums.json").read_bytes())
}


def readrows(zz, folder):
    fn = folder + ".npz"
    v = zz.read("original_npz/" + fn)
    assert hashlib.sha256(v).hexdigest() == digests[fn]
    return np.load(io.BytesIO(v), allow_pickle=False)


def gen_weights(q):
    # The first sample is the observed sample. The archived hash covers draws only.
    n = q["rows"]
    gen = np.random.default_rng(q["seed"])
    w = np.ones((1001, n), np.uint8)
    for b in range(1, 1001):
        c = np.bincount(gen.integers(0, n, n), minlength=n)
        assert c.max() < 256
        w[b] = c
    h = hashlib.sha256()
    np.lib.format.write_array_header_1_0(
        hdr := io.BytesIO(), np.lib.format.header_data_from_array_1_0(w[1:])
    )
    h.update(hdr.getvalue())
    h.update(memoryview(w[1:]))
    assert h.hexdigest() == q["sha256"]
    return w


@njit(parallel=True)
def replay(w, loss, err, q, r, use20):
    B, n = w.shape
    scores = np.zeros((B, 3))
    for ib in prange(B):
        sm = 0.0
        a = np.zeros(15)
        b = np.zeros(20)
        for j in range(n):
            mass = w[ib, j]
            d = err[j] * mass
            sm += mass * loss[j]
            a[q[j]] += d
            if use20:
                b[r[j]] += d
        scores[ib, 0] = sm / n
        scores[ib, 1] = np.sum(np.abs(a)) / n
        scores[ib, 2] = np.sum(np.abs(b)) / n
    return scores


def run(zip_path, workers):
    if workers < 1:
        raise ValueError("Choose a positive number of threads.")
    set_num_threads(min(workers, get_num_threads()))
    with zip_path.open("rb") as fh:
        assert (
            hashlib.file_digest(fh, "sha256").hexdigest()
            == "24345fe3e9e4e669d7a2cd927a9bd057249ef025fd906aaf1fe0aeca09342fd1"
        )
    records = []
    with zipfile.ZipFile(zip_path) as zz:
        for task in ("higgs", "airlines"):
            with readrows(zz, task + "/rows") as dic:
                y = dic["y_test"].astype("f8")
                assert len(y) == 500000 and y.sum() == (
                    264507 if task == "higgs" else 82518
                )
                ids = [dic["id_" + k] for k in ["train", "stop", "cal", "test"]]
                sz = 10000000 if task == "airlines" else 11000000
                assert [len(u) for u in ids] == [sz - 1000000, 250000, 250000, 500000]
                assert (np.bincount(np.concatenate(ids), minlength=sz) == 1).all()
                del ids
            w = gen_weights(meta[task + "_test"])
            expected = values(task)
            if task == "higgs":
                other = values(task, 20)
            actual = np.zeros((1001, 3, 21, 3))
            for si, seed in enumerate(ss):
                for j, clf in enumerate(m):
                    with readrows(zz, f"{task}/{seed}/{clf}") as dic:
                        for k, t in enumerate(kinds):
                            p = dic["p_" + t].astype("f8")
                            assert (
                                p.shape == y.shape and np.min(p) >= 0 and np.max(p) <= 1
                            )
                            u = p.clip(1e-15, 1 - 1e-15)
                            nll = -np.where(y == 1, np.log(u), np.log1p(-u))

                            def group(g):
                                return np.searchsorted(
                                    np.linspace(0, 1, g + 1)[1:-1], p, side="right"
                                ).astype("u1")

                            col = 7 * k + j
                            a = replay(
                                w, nll, p - y, group(15), group(20), task == "higgs"
                            )
                            actual[:, si, col] = a
                            er = np.max(
                                np.abs(a[:, :2] - expected[:, si, col, :]), axis=0
                            )
                            e20 = (
                                np.max(np.abs(a[:, 2] - other[:, si, col, 1]))
                                if task == "higgs"
                                else 0.0
                            )
                            records.append(
                                dict(
                                    task=task,
                                    seed=seed,
                                    candidate=names[col],
                                    samples=len(a),
                                    max_abs_loss=er[0],
                                    max_abs_ece15=er[1],
                                    max_abs_ece20=e20 if task == "higgs" else "",
                                )
                            )
                            assert max(er[0], er[1], e20) < 2e-10, records[-1]
                print("PASS", task, seed, "21 candidates x 1001 samples", flush=True)
            for grid in [15, 20] if task == "higgs" else [15]:
                a = actual[:, :, :, [0, 1 if grid == 15 else 2]].mean(axis=1).round(12)
                e = values(task, grid).mean(axis=1).round(12)
                for n in (7, 21):
                    assert np.all(choose(a[:, :n]) == choose(e[:, :n]))
                    assert np.array_equal(fronts(a[:, :n]), fronts(e[:, :n]))
                    print(
                        "Confirmed decisions and frontier identities",
                        task,
                        grid,
                        n,
                        flush=True,
                    )
            del w
    assert len(records) == 126
    save("fixed_replay.csv", records)
    print(
        "Maximum absolute discrepancies",
        max(q["max_abs_loss"] for q in records),
        max(q["max_abs_ece15"] for q in records),
        max(q["max_abs_ece20"] for q in records if q["task"] == "higgs"),
    )
    print(
        "PASS 126 x 1001 fixed candidate evaluations, matching stored membership and decisions. No training or refitting."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    opt = parser.parse_args()
    run(opt.archive, opt.workers)

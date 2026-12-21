"""Recreate the post hoc internal-validation arrays with fixed probabilities.

python -B tools/replay_holdout.py row_outputs.zip --workers 4
Needs NumPy and a g++ compiler. Run outside the original training environment.
See HOLDOUT_PROTOCOL.md. No fitting, sampling with replacement or GPU use.
"""

from pathlib import Path
import argparse
import ctypes as ct
import hashlib
import io
import json
import os
import subprocess
import tempfile
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from selection_geometry import ROOT, SEEDS, MODELS

OUT = ROOT / "results/holdout"
ZIP_SHA = "24345fe3e9e4e669d7a2cd927a9bd057249ef025fd906aaf1fe0aeca09342fd1"
GEN = {"airlines": 191201, "higgs": 191202}
N, HALF, SUB, DRAWS = 500000, 250000, 200000, 1000
MAPS = ("raw", "temperature", "isotonic")
LAYOUT = ["logloss", "ece15", "ece20"]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def raw_hash(x):
    return digest(memoryview(np.ascontiguousarray(x)))


def pcg(seed):
    return np.random.Generator(np.random.PCG64(seed))


def partition(task, design, fixed):
    """The single mask makes it impossible for a row to belong to both roles."""
    if design == 0:
        rng = pcg(GEN[task])
    else:
        a, b = [np.flatnonzero(fixed == j) for j in (0, 1)]
        rng_a, rng_b = [pcg(GEN[task] + offs) for offs in (10, 20)]
        assert (len(a), len(b)) == (HALF, HALF)
        assert not np.intersect1d(a, b).size
    masks = np.empty((DRAWS, N), dtype=np.uint8)
    for i, mask in enumerate(masks):
        if design == 0:
            mask.fill(1)
            mask[rng.permutation(N)[:HALF]] = 0
            assert np.count_nonzero(mask) == HALF
        else:
            mask.fill(2)
            mask[a[rng_a.permutation(HALF)[:SUB]]] = 0
            mask[b[rng_b.permutation(HALF)[:SUB]]] = 1
            assert np.count_nonzero(mask == 0) == np.count_nonzero(mask == 1) == SUB
    return masks


def load_npz(rows, hashes, key):
    key += ".npz"
    with zipfile.ZipFile(rows) as z:
        binary = z.read("original_npz/" + key)
    assert digest(binary) == hashes[key], key
    return np.load(io.BytesIO(binary), allow_pickle=False)


def compile_cpu(folder):
    name = Path(folder) / ("split.dll" if os.name == "nt" else "split.so")
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O3",
            "-ffp-contract=off",
            "-shared",
            "-static" if os.name == "nt" else "-fPIC",
            str(ROOT / "tools/split_score.cpp"),
            "-o",
            str(name),
        ],
        check=True,
    )
    lib = ct.CDLL(str(name))
    fn = lib.split_score
    fn.argtypes = [ct.c_int] * 3 + [ct.c_void_p] * 6
    fn.restype = None
    return lib


def replay(task, rows, hashes, lib, workers):
    with load_npz(rows, hashes, task + "/rows") as allrows:
        ids = [allrows["id_" + k] for k in ("train", "stop", "cal", "test")]
        y = allrows["y_test"].astype(np.float64)
    size = 10000000 if task == "airlines" else 11000000
    assert [x.size for x in ids] == [size - 1000000, HALF, HALF, N]
    assert np.array_equal(np.bincount(np.concatenate(ids)), np.ones(size, np.int64))
    assert y.shape == (N,) and np.isin(y, [0, 1]).all()
    assert y.sum() == {"airlines": 82518, "higgs": 264507}[task]
    info = dict(
        seed=GEN[task],
        pool_a_seed=GEN[task] + 10,
        pool_b_seed=GEN[task] + 20,
        test_id_sha256=raw_hash(ids[-1].astype("<i8")),
        test_label_sha256=raw_hash(y.astype(np.uint8)),
        masks={},
    )
    del ids
    result = np.full((2, DRAWS, 2, 3, 21, 3), np.nan)
    fixed = None
    edges = [np.linspace(0, 1, k + 1)[1:-1] for k in (15, 20)]
    for design, (key, m) in enumerate([("halves", HALF), ("pools", SUB)]):
        print("Generating", task, key, "row assignments", flush=True)
        masks = partition(task, design, fixed)
        if design == 0:
            fixed = masks[0].copy()
        info["masks"][key] = dict(rows_per_role=m, mask_sha256=raw_hash(masks))
        print(task, key, info["masks"][key], flush=True)

        def one(job):
            s, i = job
            model = MODELS[i]
            filename = f"{task}/{SEEDS[s]}/{model}"
            with load_npz(rows, hashes, filename) as data:
                for j, cal in enumerate(MAPS):
                    p = data["p_" + cal].astype(np.float64)
                    assert p.shape == (N,) and 0 <= p.min() <= p.max() <= 1
                    q = np.clip(p, 1e-15, 1 - 1e-15)
                    loss = -np.where(y == 1, np.log(q), np.log1p(-q))
                    residual = p - y
                    bins = [
                        np.searchsorted(e, p, side="right").astype(np.uint8)
                        for e in edges
                    ]
                    target = np.empty((DRAWS, 2, 3))
                    arrays = (masks, loss, residual, *bins, target)
                    assert all(a.flags.c_contiguous for a in arrays)
                    assert bins[0].max() < 15 and bins[1].max() < 20
                    lib.split_score(DRAWS, N, m, *(a.ctypes.data for a in arrays))
                    assert np.isfinite(target).all() and target.min() >= 0
                    result[design, :, :, s, 7 * j + i, :] = target
            return filename

        jobs = [(s, i) for s in range(3) for i in range(7)]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for number, done in enumerate(pool.map(one, jobs), 1):
                if number % 7 == 0:
                    print(key, done, number, "of 21 classifier fits", flush=True)
        masks = None  # release the completed design before allocating the next mask
    assert np.isfinite(result).all()
    path = OUT / (task + "_scores.npy")
    if path.is_file():
        np.testing.assert_allclose(
            np.load(path, allow_pickle=False), result, rtol=0, atol=1e-11
        )
    np.save(path, result, allow_pickle=False)
    print("Saved", path.name, result.shape, flush=True)
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--workers", default=3, type=int)
    opt = parser.parse_args()
    if opt.workers < 1:
        parser.error("Choose a positive number of workers")
    with opt.archive.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == ZIP_SHA
    hashes = {
        name: sha
        for name, _, sha, _ in json.loads(
            (ROOT / "evidence/drive_checksums.json").read_bytes()
        )
    }
    OUT.mkdir(parents=True, exist_ok=True)
    obj = {
        "protocol_sha256": digest((ROOT / "HOLDOUT_PROTOCOL.md").read_bytes()),
        "row_archive_sha256": ZIP_SHA,
        "numpy": np.__version__,
        "generator": "PCG64",
        "shape": [2, DRAWS, 2, 3, 21, 3],
        "axes": ["design", "split", "side", "training_seed", "candidate", "metric"],
        "designs": ["halves", "pools"],
        "sides": ["A", "B"],
        "seeds": list(SEEDS),
        "candidates": [x + "/" + z for z in MAPS for x in MODELS],
        "metrics": LAYOUT,
        "tasks": {},
    }
    with tempfile.TemporaryDirectory() as tmp:
        lib = compile_cpu(tmp)
        try:
            for task in GEN:
                obj["tasks"][task] = replay(
                    task, opt.archive, hashes, lib, min(opt.workers, 21)
                )
        finally:
            if os.name == "nt":
                import _ctypes

                _ctypes.FreeLibrary(lib._handle)
    (OUT / "design.json").write_bytes((json.dumps(obj, indent=2) + "\n").encode("utf8"))
    print(
        "PASS split-level scores for both tasks, both designs. Fixed probabilities, CPU only."
    )


if __name__ == "__main__":
    main()

"""Rebuild every HIGGS refitted ECE on the 20-bin grid, CPU only.

Use the checked temperature fits already in *_refit.npy. Refit the isotonic
maps on the same weighted calibration samples with SciPy's PAV routine.
Compare both 15-bin ECEs to the stored scores for every seed and draw.
The new array has the same layout as results/choices/higgs_ece20.npy.
The uncalibrated columns and the original sample are shared across arrays.
No test labels are used to estimate the calibration maps.
"""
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
from pathlib import Path

import numpy as np
from scipy.optimize import isotonic_regression
from scipy.special import expit

from choice_stability import ROOT, SEEDS, MODELS, E20, N

TARGET = E20.parent / "higgs_refit_ece20.npy"


def weights(part):
    info = json.loads((ROOT / "results/resampling.json").read_bytes())
    spec = info["arrays"]["higgs_" + part]
    n = spec["rows"]
    rng = np.random.default_rng(spec["seed"])
    w = np.empty((info["n"], n), dtype=np.uint8)
    for row in w:
        mass = np.bincount(rng.integers(0, n, n), minlength=n)
        assert mass.max() < 256 and mass.sum() == n
        row[:] = mass
    # Hash the canonical .npy header followed by the row multiplicities.
    header = io.BytesIO()
    np.lib.format.write_array_header_1_0(header, np.lib.format.header_data_from_array_1_0(w))
    digest = hashlib.sha256(header.getvalue())
    digest.update(memoryview(w))
    assert digest.hexdigest() == spec["sha256"]
    return w


def library(folder):
    dll = Path(folder) / ("dual.dll" if os.name == "nt" else "dual.so")
    subprocess.run(["g++", "-std=c++17", "-O3", "-ffp-contract=off", "-shared",
                    "-static" if os.name == "nt" else "-fPIC",
                    str(ROOT / "tools/dual_grid.cpp"), "-o", str(dll)], check=True)
    lib = ct.CDLL(str(dll))
    lib.group_unique.argtypes = [ct.c_int] + [ct.c_void_p]*7
    lib.group_unique.restype = ct.c_int
    lib.dual_grid.argtypes = [ct.c_int]*2 + [ct.c_void_p]*9 + [ct.c_double, ct.c_void_p]
    lib.dual_grid.restype = ct.c_int
    return lib


def replay(archive, workers):
    hashes = {f: h for f, _, h, _ in json.loads((ROOT / "evidence/drive_checksums.json").read_bytes())}

    def get(name):
        path = "higgs/" + name + ".npz"
        with zipfile.ZipFile(archive) as z:
            payload = z.read("original_npz/" + path)
        assert hashlib.sha256(payload).hexdigest() == hashes[path], path
        return np.load(io.BytesIO(payload), allow_pickle=False)

    with get("rows") as r:
        yc, yt = [r["y_" + k].astype(np.uint8) for k in ("cal", "test")]
    assert len(yc) == 250000 and len(yt) == 500000 and yt.sum() == 264507
    wc, wt = weights("cal"), weights("test")
    z = np.load(E20, allow_pickle=False)
    assert z.shape == (1001, 3, 21)
    z[1:, :, N:] = np.nan
    g15, g20 = (np.linspace(0., 1., g + 1) for g in (15, 20))
    print("Calibration and test weights match both recorded SHA-256 digests.", flush=True)

    def job(pair):
        si, mi = pair
        seed, model = SEEDS[si], MODELS[mi]
        folder = ROOT / "results/higgs" / str(seed)
        with get(f"{seed}/{model}") as rows:
            pc = expit(rows["z_cal"].astype(float))
            pt = rows["p_raw"].astype(float)
            logits = rows["z_test"].astype(float)
        assert pc.shape == yc.shape and pt.shape == logits.shape == yt.shape
        np.testing.assert_allclose(pt, expit(logits), rtol=1e-14, atol=1e-15)
        t = np.load(folder / f"{model}_refit.npy", allow_pickle=False)
        iso = np.load(folder / f"{model}_iso_scipy.npy", allow_pickle=False)
        assert t.shape == (1000, 5) and iso.shape == (1000, 3)
        ci = np.lexsort((yc, pc)).astype(np.int32)
        ti = np.argsort(pt, kind="stable").astype(np.int32)
        x, y, count = np.empty((3, len(yc)))
        cal = [ci, pc[ci], yc[ci], x, y, count]
        test = [ti, pt[ti], logits[ti], yt[ti], g15, g20]
        assert all(v.flags.c_contiguous for v in cal + test)
        a = [v.ctypes.data for v in cal]
        b = [v.ctypes.data for v in test]
        result = np.empty((len(wt), 4))
        for d in range(len(wt)):
            n = lib.group_unique(len(yc), wc[d].ctypes.data, *a)
            assert 0 < n <= len(yc)
            fit = isotonic_regression(y[:n], weights=count[:n]).x
            assert fit.dtype == np.float64 and fit.flags.c_contiguous
            code = lib.dual_grid(n, len(yt), x.ctypes.data, fit.ctypes.data,
                                 wt[d].ctypes.data, *b, t[d, 4], result[d].ctypes.data)
            if code:
                raise ValueError((code, seed, model, d+1))
        err = np.abs(result[:, (0, 2)] - np.column_stack([t[:, 1], iso[:, 1]])).max(axis=0)
        assert np.isfinite(result).all() and err.max() < 1.e-10, (seed, model, err)
        z[1:, si, mi+N] = result[:, 1]
        z[1:, si, mi+2*N] = result[:, 3]
        print(seed, model, "max abs ECE15 error", *err, flush=True)

    with tempfile.TemporaryDirectory() as folder:
        lib = library(folder)
        try:
            jobs = [(i, j) for i in range(len(SEEDS)) for j in range(N)]
            with ThreadPoolExecutor(max_workers=workers) as pool:
                list(pool.map(job, jobs))
        finally:
            if os.name == "nt":
                import _ctypes
                _ctypes.FreeLibrary(lib._handle)
    assert np.isfinite(z).all() and np.min(z) >= 0 and np.max(z) <= 1
    if TARGET.exists():
        previous = np.load(TARGET, allow_pickle=False)
        np.testing.assert_allclose(z, previous, rtol=0, atol=1.e-11)
    np.save(TARGET, z)
    print("PASS 42,000 refitted ECE20 scores, checked against ECE15 on the same rows", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="intact row_outputs.zip")
    parser.add_argument("--workers", type=int, default=3)
    opts = parser.parse_args()
    replay(opts.archive, opts.workers)

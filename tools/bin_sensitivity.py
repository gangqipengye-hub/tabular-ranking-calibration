"""Recompute the HIGGS equal-width sensitivity check with the original row outputs.
Run python -B tools/bin_sensitivity.py [row_outputs.zip] from the analysis root.
Requires NumPy, Python 3.13 and a C++17 compiler named g++. No model fitting.
"""

import sys, json, os, subprocess, tempfile, hashlib, io, zipfile, csv, itertools
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np

tools = Path(__file__).resolve().parent
base = tools.parent
here = base / "results/robustness"
here.mkdir(exist_ok=True, parents=True)
archive = Path(sys.argv[1]) if len(sys.argv) > 1 else base / "row_outputs.zip"
records = {
    n: h
    for n, _, h, _ in json.loads((base / "evidence/drive_checksums.json").read_bytes())
}


def load(f, key):
    with zipfile.ZipFile(archive) as z:
        b = z.read("original_npz/higgs/" + f)
    assert hashlib.sha256(b).hexdigest() == records["higgs/" + f]
    with np.load(io.BytesIO(b), allow_pickle=False) as arr:
        return arr[key].astype(float)


y = load("rows.npz", "y_test")
models = "XGBoost LightGBM CatBoost TabularMLP TabularResNet PLRResNet GPR-Net".split()
seeds = (42, 102, 202)
widths = (5, 10, 15, 20, 30)
B = 1000
n = len(y)
assert n == 500000 and y.sum() == 264507
meta = json.loads((base / "results/resampling.json").read_bytes())["arrays"][
    "higgs_test"
]
obs = {
    (int(r["seed"]), r["model"]): r
    for r in csv.DictReader((base / "evidence/BINARY_V1/scores.csv").open())
    if r["dataset"] == "higgs" and r["mode"] == "raw"
}


def job(spec):
    s, m = spec
    v = load(f"{s}/{m}.npz", "p_raw")
    e = np.ascontiguousarray(v - y)
    b = np.searchsorted(np.linspace(0, 1, 61)[1:-1], v, side="right").astype("uint8")
    # Verify the finer partition against each direct assignment on all rows.
    for k in widths:
        direct = np.searchsorted(np.linspace(0, 1, k + 1)[1:-1], v, side="right")
        assert np.array_equal(direct, b // (60 // k))
    out = np.zeros((B + 1, 60))
    out[0] = np.bincount(b, weights=e, minlength=60)
    fn(w.ctypes.data, b.ctypes.data, e.ctypes.data, out[1:].ctypes.data, n, B)
    E = np.stack(
        [np.abs(out.reshape((B + 1, k, -1)).sum(-1)).sum(-1) / n for k in widths]
    )
    old = np.load(base / "results/higgs" / str(s) / (m + "_fixed.npy"))
    assert abs(E[2, 0] - float(obs[s, m]["ece15"])) < 1e-12
    assert np.max(np.abs(E[2, 1:] - old[:, 1])) < 1e-12
    for j in [0, 499, 999]:
        exact = np.bincount(b, weights=w[j] * e, minlength=60)
        assert np.allclose(exact, out[j + 1], rtol=0, atol=1e-9)
    L = np.r_[float(obs[s, m]["logloss"]), old[:, 0]]
    return E, L


with tempfile.TemporaryDirectory() as tmp:
    dst = Path(tmp) / ("agg.dll" if os.name == "nt" else "agg.so")
    subprocess.run(
        [
            "g++",
            "-O3",
            "-ffp-contract=off",
            "-std=c++17",
            "-shared",
            "-static" if os.name == "nt" else "-fPIC",
            str(tools / "bin_sums.cpp"),
            "-o",
            str(dst),
        ],
        check=True,
    )
    lib = ct.CDLL(str(dst))
    fn = lib.sums
    fn.restype = None
    fn.argtypes = [ct.c_void_p] * 4 + [ct.c_int] * 2
    a = Path(tmp) / "weights.npy"
    w = np.lib.format.open_memmap(a, mode="w+", dtype=np.uint8, shape=(B, n))
    rng = np.random.default_rng(meta["seed"])
    for j in range(B):
        w[j] = np.bincount(rng.integers(0, n, n), minlength=n)
    w.flush()
    with a.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == meta["sha256"]
    print("Verified shared resampling weights", meta["sha256"], flush=True)
    with ThreadPoolExecutor(3) as pool:
        items = list(pool.map(job, itertools.product(seeds, models)))
    del w, fn
    if os.name == "nt":
        import _ctypes

        _ctypes.FreeLibrary(lib._handle)
    del lib
E = np.round(
    np.stack([x[0] for x in items])
    .reshape(3, 7, len(widths), B + 1)
    .transpose(2, 0, 3, 1),
    12,
)
L = np.round(
    np.stack([x[1] for x in items]).reshape(3, 7, B + 1).transpose(0, 2, 1), 12
)


def names(row):
    return "+".join(m for m, a in zip(models, row) if a)


def save(file, rows):
    with (here / file).open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


summary = []
omits = []
draws = {"draw": np.arange(1, B + 1)}
for k, e in zip(widths, E):
    assert (np.diff(np.sort(L, axis=-1), axis=-1) > 0).all()
    assert (np.diff(np.sort(e, axis=-1), axis=-1) > 0).all()
    front = ~(
        (L[..., None, :] < L[..., :, None]) & (e[..., None, :] < e[..., :, None])
    ).any(-1)
    ll = L.argmin(-1)
    ec = e.argmin(-1)
    stable = (ll[:, 1:] == ll[:, 0, None]) & (ec[:, 1:] == ec[:, 0, None])
    delta = (front[:, 1:] != front[:, 0, None, :]).any(-1)
    for K in (3, 2, 1):
        for js in itertools.combinations(range(3), K):
            j = list(js)
            ok = stable[j].all(0)
            count = delta[j].sum(0)
            changes = ok & (count > 0)
            rec = dict(
                width_bins=k,
                seeds="|".join(str(seeds[i]) for i in j),
                eligible=int(ok.sum()),
                any_change=int(changes.sum()),
                all_change=int((ok & (count == K)).sum()),
                rate_pct=round(changes.sum() * 100 / ok.sum(), 2) if ok.sum() else None,
            )
            omits.append(rec)
            if K == 3:
                summary.append(
                    dict(
                        **rec,
                        observed_ece_winners="|".join(models[i] for i in ec[:, 0]),
                        observed_fronts="|".join(names(r) for r in front[:, 0]),
                        one_seed=int((ok & (count == 1)).sum()),
                        two_seeds=int((ok & (count == 2)).sum()),
                    )
                )
                draws[f"eligible_{k}"] = ok.astype(int)
                draws[f"changes_{k}"] = count
                if k == 15:
                    assert (ok.sum(), changes.sum(), (ok & (count == 3)).sum()) == (
                        599,
                        349,
                        16,
                    )
                print(summary[-1], flush=True)
save("bins.csv", summary)
save("seed_subsets.csv", omits)
save("bins_draws.csv", [dict(zip(draws, x)) for x in zip(*draws.values())])
print(
    "PASS 21 HIGGS raw predictors, 1000 paired test draws, same log losses, five equal-width partitions."
)

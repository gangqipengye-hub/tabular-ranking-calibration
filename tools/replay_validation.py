"""CPU replay of exploratory HIGGS sample-size and fixed-pool checks.

Use the v1.2.0 row_outputs.zip. This script reads saved probabilities only.
The original half-split experiment must be present. See VALIDATION.md.
"""

from concurrent.futures import ThreadPoolExecutor
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import replay_holdout as core

ROOT = core.ROOT
N = 500_000
HALF = 250_000
SHORT = 200_000
BATCH = 50
PARENTS = 200
PERMS = 5000


def load_raw(archive):
    digest = hashlib.sha256()
    with archive.open("rb") as f:
        for chunk in iter(lambda: f.read(2**23), b""):
            digest.update(chunk)
    assert digest.hexdigest() == core.ZIP_SHA
    hashes = {
        k: v
        for k, _, v, _ in json.loads(
            (ROOT / "evidence/drive_checksums.json").read_bytes()
        )
    }
    meta = json.loads((ROOT / "results/holdout/design.json").read_bytes())
    with core.load_npz(archive, hashes, "higgs/rows") as z:
        y = z["y_test"].astype(np.float64)
        ids = z["id_test"]
    assert y.shape == (N,) and np.isin(y, [0, 1]).all() and y.sum() == 264507
    assert np.unique(ids).size == N
    info = meta["tasks"]["higgs"]
    assert core.raw_hash(ids.astype("<i8")) == info["test_id_sha256"]
    assert core.raw_hash(y.astype(np.uint8)) == info["test_label_sha256"]

    def fetch(seed, model):
        with core.load_npz(archive, hashes, f"higgs/{seed}/{model}") as z:
            p = z["p_raw"].astype(np.float64)
        assert p.shape == y.shape and np.all((0 <= p) & (p <= 1))
        clipped = np.clip(p, 1e-15, 1 - 1e-15)
        ll = -np.where(y == 1, np.log(clipped), np.log1p(-clipped))
        bins = [
            np.searchsorted(np.linspace(0, 1, g + 1)[1:-1], p, "right").astype(np.uint8)
            for g in (15, 20)
        ]
        return (ll, p - y, *bins), p

    return y, [fetch(s, m) for s in core.SEEDS for m in core.MODELS]


def subset_metrics(y, p, idx):
    # A separate direct slice of probabilities and labels, with no C++ reduction.
    y, p = y[idx], p[idx]
    q = np.clip(p, 1e-15, 1 - 1e-15)
    result = [-np.mean(np.where(y == 1, np.log(q), np.log1p(-q)))]
    for g in (15, 20):
        bins = np.digitize(p, np.linspace(0, 1, g + 1)[1:-1], right=False)
        result.append(np.abs(np.bincount(bins, weights=p - y)).sum() / len(y))
    return result


def assignments(which):
    """Yield masks and the underlying 250k parents. Mask 2 means not used."""
    rng = core.pcg(191203 if which == "nested" else 191202)
    if which == "nested":
        for j in range(PERMS // BATCH):
            rows = np.stack([rng.permutation(N).reshape(2, HALF) for _ in range(BATCH)])
            for side_size in (HALF, SHORT):
                masks = np.full((BATCH, N), 2, np.uint8)
                for mask, pair in zip(masks, rows):
                    mask[pair[0, :side_size]] = 0
                    mask[pair[1, :side_size]] = 1
                yield j, side_size, masks, rows[-1]
    else:
        for j in range(PARENTS):
            a, b = np.sort(rng.permutation(N).reshape(2, HALF), axis=1)
            left, right = [core.pcg(191202 + offset + 10000 * j) for offset in (10, 20)]
            masks = np.full((BATCH, N), 2, np.uint8)
            for mask in masks:
                mask[a[left.permutation(HALF)[:SHORT]]] = 0
                mask[b[right.permutation(HALF)[:SHORT]]] = 1
            yield j, SHORT, masks, (a, b)


def run(which, out, y, inputs, cpu, pool):
    nested = which == "nested"
    ref = np.load(ROOT / "results/holdout/higgs_scores.npy", allow_pickle=False)
    dst = np.empty(((2, PERMS) if nested else (PARENTS, BATCH)) + (2, 3, 7, 3))
    logs = []
    errors = []
    for j, n, masks, parent in assignments(which):
        for side in (0, 1):
            assert np.all(np.count_nonzero(masks == side, axis=1) == n)
        if nested:
            if n == HALF:
                larger = masks
            else:
                assert np.all((masks == 2) | (masks == larger))
        else:
            assert not np.any(masks[:, parent[0]] == 1) and not np.any(
                masks[:, parent[1]] == 0
            )
        logs.append(core.raw_hash(masks))

        def score(item):
            x, _ = item
            target = np.empty((BATCH, 2, 3))
            arrays = (masks, *x, target)
            assert all(a.flags.c_contiguous for a in arrays)
            cpu.split_score(BATCH, N, n, *(a.ctypes.data for a in arrays))
            return target

        x = np.stack(list(pool.map(score, inputs)), axis=2).reshape(BATCH, 2, 3, 7, 3)
        if nested:
            dst[int(n == SHORT), j * BATCH : (j + 1) * BATCH] = x
        else:
            dst[j] = x
            if j == 0:
                assert np.max(abs(x - ref[1, :BATCH, :, :, :7, :])) < 1e-12
        if j in ([0, 49, 99] if nested else [0, 1, 36, 99, 199]):
            for side in range(2):
                idx = np.flatnonzero(masks[-1] == side)
                for i, (_, p) in enumerate(inputs):
                    s, m = divmod(i, 7)
                    errors.append(
                        np.max(abs(subset_metrics(y, p, idx) - x[-1, side, s, m]))
                    )
                    if not nested:
                        errors.append(
                            np.max(
                                abs(
                                    subset_metrics(y, p, parent[side])
                                    - ref[0, j, side, s, m]
                                )
                            )
                        )
            assert max(errors) < 1e-12
        if (j + 1) % 10 == 0 and n == SHORT:
            print(which, j + 1, "of", PERMS // BATCH if nested else PARENTS, flush=True)
    assert np.isfinite(dst).all() and len(logs) == len(set(logs)) == 200
    assert len(errors) == (252 if nested else 420)
    np.save(out / f"{which}_scores.npy", dst, allow_pickle=False)
    (out / f"{which}_masks.sha256").write_bytes(
        ("\n".join(logs) + "\n").encode("ascii")
    )
    print(
        "PASS",
        which,
        dst.shape,
        len(errors),
        "explicit score triples, max absolute error",
        max(errors),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("row_archive", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--design", choices=("nested", "outer", "both"), default="both")
    parser.add_argument("--out", type=Path, default=ROOT / "results/validation")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    y, inputs = load_raw(args.row_archive)
    print("PASS archive, 21 prediction hashes, ID order and labels", flush=True)
    with tempfile.TemporaryDirectory() as folder:
        cpu = core.compile_cpu(folder)
        try:
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                for key in (
                    ("nested", "outer") if args.design == "both" else (args.design,)
                ):
                    run(key, args.out, y, inputs, cpu, pool)
        finally:
            if os.name == "nt":
                import _ctypes

                _ctypes.FreeLibrary(cpu._handle)


if __name__ == "__main__":
    main()

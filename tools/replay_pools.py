"""Replay the two-task controls in POOL_PROTOCOL.md on a CPU.

python -B tools/replay_pools.py row_outputs.zip --workers 4
The HIGGS evaluation arrays are retained from VALIDATION.md and checked here.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from scipy.special import expit

import replay_holdout as core
from replay_validation import subset_metrics

ROOT = core.ROOT
PLAN = "ae409ff2573f9be6a7d227154e3f625ec4d17c6872c199cfb5150490d8fb3aa0"
SEEDS = {"higgs": (211211, 191203), "airlines": (211212, 191204)}
N, HALF, SUB, R, BATCH = 500000, 250000, 200000, 5000, 50
DIRECT = {0, 1, 2499, 4998, 4999}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load(archive, hashes, task):
    meta = json.loads((ROOT / "results/holdout/design.json").read_bytes())["tasks"][
        task
    ]
    with core.load_npz(archive, hashes, task + "/rows") as z:
        ids = [z["id_" + k] for k in ["train", "stop", "cal", "test"]]
        y, t = [z["y_" + side].astype(np.float64) for side in ("cal", "test")]
    size = 10000000 if task == "airlines" else 11000000
    assert [len(a) for a in ids] == [size - 1000000, HALF, HALF, N]
    counts = np.bincount(np.concatenate(ids), minlength=size)
    assert counts.size == size and (counts == 1).all()
    assert core.raw_hash(ids[-1].astype("<i8")) == meta["test_id_sha256"]
    assert core.raw_hash(t.astype(np.uint8)) == meta["test_label_sha256"]
    assert all(np.isin(a, [0, 1]).all() for a in (y, t))
    del ids, counts
    with (ROOT / "results/holdout/raw_partition_scores.csv").open(encoding="utf8") as f:
        orig = {
            (r["seed"], r["classifier"], r["side"]): r
            for r in csv.DictReader(f)
            if r["task"] == task
        }
    assert len(orig) == 42
    data = [[], []]
    err = []
    for seed in core.SEEDS:
        for model in core.MODELS:
            with core.load_npz(archive, hashes, f"{task}/{seed}/{model}") as z:
                cal = expit(z["z_cal"].astype(np.float64))
                test = z["p_raw"].astype(np.float64)
                assert np.max(np.abs(test - expit(z["z_test"].astype(float)))) < 1e-7
            for side, (target, probs, label) in enumerate(
                [(y, cal, "selection"), (t, test, "evaluation")]
            ):
                p = np.ascontiguousarray(probs)
                assert p.shape == target.shape and 0 <= p.min() <= p.max() <= 1
                fixed = orig[str(seed), model, label]
                check = subset_metrics(target, p, slice(None))
                err.append(
                    max(
                        abs(m - float(fixed[k]))
                        for m, k in zip(check, ("loss", "ece15", "ece20"))
                    )
                )
                q = np.clip(p, 1e-15, 1 - 1e-15)
                loss = -np.where(target == 1, np.log(q), np.log1p(-q))
                bins = [
                    np.searchsorted(np.linspace(0, 1, k + 1)[1:-1], p, "right").astype(
                        "u1"
                    )
                    for k in [15, 20]
                ]
                data[side].append(((loss, p - target, *bins), p))
    assert max(err) < 1e-12
    print(
        task,
        "PASS 21 raw fits, disjoint original IDs, 42 full score triples, max error",
        max(err),
        flush=True,
    )
    return (y, t), data


def score(cpu, pool, inputs, mask, n):
    def one(item):
        arrays, _ = item
        out = np.empty((BATCH, 2, 3))
        args = (mask, *arrays, out)
        assert all(a.flags.c_contiguous for a in args)
        cpu.split_score(BATCH, mask.shape[1], n, *(a.ctypes.data for a in args))
        return out

    return np.stack(list(pool.map(one, inputs)), axis=2).reshape(BATCH, 2, 3, 7, 3)


def check(target, inputs, ix, x, errors):
    for i, (_, p) in enumerate(inputs):
        s, m = divmod(i, 7)
        direct = np.array(subset_metrics(target, p, ix))
        errors.append(float(np.max(np.abs(direct - x[s, m]))))
    assert max(errors) < 1e-12


def run(task, archive, hashes, cpu, pool, out):
    (y, t), (a, b) = load(archive, hashes, task)
    cal = np.empty((R, 3, 7, 3))
    is_higgs = task == "higgs"
    test = (
        np.load(
            ROOT / "results/validation/nested_scores.npy",
            allow_pickle=False,
            mmap_mode="r",
        )
        if is_higgs
        else np.empty((2, R, 2, 3, 7, 3))
    )
    assert test.shape == (2, R, 2, 3, 7, 3)
    sc, sv = [core.pcg(k) for k in SEEDS[task]]
    chash, vhash, errors = [], [], []
    for j in range(0, R, BATCH):
        # Code 0 marks selected rows. The unused second score returned by
        # split_score must be exactly zero for the calibration mask.
        calmask = np.full((BATCH, HALF), 2, dtype="u1")
        for mask in calmask:
            mask[sc.permutation(HALF)[:SUB]] = 0
        assert np.all((calmask == 0).sum(1) == SUB)
        chash.append(core.raw_hash(calmask))
        x = score(cpu, pool, a, calmask, SUB)
        assert not np.any(x[:, 1])
        cal[j : j + BATCH] = x[:, 0]
        sampled = [h for h in sorted(DIRECT) if j <= h < j + BATCH]
        for h in sampled:
            check(y, a, np.flatnonzero(calmask[h - j] == 0), cal[h], errors)
        pair = np.stack([sv.permutation(N).reshape(2, HALF) for _ in range(BATCH)])
        for idx, size in enumerate([HALF, SUB]):
            masks = np.full((BATCH, N), 2, dtype="u1")
            for mask, (left, right) in zip(masks, pair):
                mask[left[:size]] = 0
                mask[right[:size]] = 1
            for side in [0, 1]:
                assert np.all((masks == side).sum(1) == size)
            if idx == 0:
                full = masks
            else:
                assert np.all((masks == 2) | (masks == full))
            vhash.append(core.raw_hash(masks))
            if not is_higgs:
                test[idx, j : j + BATCH] = score(cpu, pool, b, masks, size)
            for h in sampled:
                for side in [0, 1]:
                    check(
                        t,
                        b,
                        np.flatnonzero(masks[h - j] == side),
                        test[idx, h, side],
                        errors,
                    )
        if (j + BATCH) % 500 == 0:
            print(task, j + BATCH, "/", R, flush=True)
    assert np.isfinite(test).all() and np.isfinite(cal).all()
    assert len(errors) == 525 and len(set(chash + vhash)) == 300
    if is_higgs:
        assert (
            vhash
            == (ROOT / "results/validation/nested_masks.sha256")
            .read_text()
            .splitlines()
        )
    else:
        np.save(out / "airlines_eval.npy", test, allow_pickle=False)
        (out / "airlines_eval.sha256").write_bytes(
            ("\n".join(vhash) + "\n").encode("ascii")
        )
    np.save(out / f"{task}_select.npy", cal, allow_pickle=False)
    (out / f"{task}_select.sha256").write_bytes(
        ("\n".join(chash) + "\n").encode("ascii")
    )
    print(
        "PASS",
        task,
        len(errors),
        "explicit subset triples, max error",
        max(errors),
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("archive", type=Path)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--task", choices=["higgs", "airlines", "both"], default="both")
    ap.add_argument("--out", type=Path, default=ROOT / "results/pools")
    args = ap.parse_args()
    assert sha(ROOT / "POOL_PROTOCOL.md") == PLAN
    assert sha(args.archive) == core.ZIP_SHA
    hashes = {
        k: h
        for k, _, h, _ in json.loads(
            (ROOT / "evidence/drive_checksums.json").read_bytes()
        )
    }
    args.out.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory() as tmp:
        cpu = core.compile_cpu(tmp)
        try:
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                for task in list(SEEDS) if args.task == "both" else [args.task]:
                    run(task, args.archive, hashes, cpu, pool, args.out)
        finally:
            if os.name == "nt":
                import _ctypes

                _ctypes.FreeLibrary(cpu._handle)


if __name__ == "__main__":
    main()

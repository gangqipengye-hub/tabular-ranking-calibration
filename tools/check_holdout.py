"""Optional independent checks of held-out scores directly from v1.2.0 probabilities.
Use python -B tools/check_holdout.py row_outputs.zip. No compiled scorer is invoked.
The release's two candidate arrays must be present. Verify all role assignments,
full-sample identities and the prespecified five split IDs using explicit indices.
"""

from pathlib import Path
import argparse
import csv
import json
import hashlib
import io
import zipfile

import numpy as np

root = Path(__file__).resolve().parents[1]
out = root / "results/holdout"
check_ids = {1, 2, 500, 999, 1000}


def assignments(seed, fingerprints):
    # Shuffle explicit index vectors, rather than filling the scoring masks.
    r = np.random.default_rng(seed)
    fa = np.random.default_rng(seed + 10)
    fb = np.random.default_rng(seed + 20)
    digests = [hashlib.sha256(), hashlib.sha256()]
    chosen = {}
    for h in range(1, 1001):
        rows = np.arange(500000)
        r.shuffle(rows)
        a, b = rows.reshape(2, -1)
        if h == 1:
            left, right = np.sort(a), np.sort(b)
        lo, hi = left.copy(), right.copy()
        fa.shuffle(lo)
        fb.shuffle(hi)
        for j, (x, y) in enumerate(((a, b), (lo[:200000], hi[:200000]))):
            code = np.full(500000, 2, dtype=np.uint8)
            code[x] = 0
            code[y] = 1
            assert (code[x] == 0).all() and (code[y] == 1).all()
            digests[j].update(memoryview(code))
            if h in check_ids:
                chosen[j, h - 1, 0] = x.copy()
                chosen[j, h - 1, 1] = y.copy()
    for j, name in enumerate(["halves", "pools"]):
        assert digests[j].hexdigest() == fingerprints[name]["mask_sha256"]
    return chosen


def run(archive):
    info = json.loads((out / "design.json").read_bytes())
    with archive.open("rb") as f:
        assert (
            hashlib.file_digest(f, "sha256").hexdigest() == info["row_archive_sha256"]
        )
    hashes = {
        f: h
        for f, _, h, _ in json.loads(
            (root / "evidence/drive_checksums.json").read_bytes()
        )
    }
    with (root / "evidence/BINARY_V1/scores.csv").open(encoding="utf8") as f:
        obs = {
            (r["dataset"], int(r["seed"]), r["model"] + "/" + r["mode"]): r
            for r in csv.DictReader(f)
        }
    errors = []
    with zipfile.ZipFile(archive) as z:

        def fetch(key):
            buf = z.read("original_npz/" + key + ".npz")
            assert hashlib.sha256(buf).hexdigest() == hashes[key + ".npz"]
            return np.load(io.BytesIO(buf), allow_pickle=False)

        for task, seed in [("airlines", 191201), ("higgs", 191202)]:
            spec = info["tasks"][task]
            score = np.load(out / (task + "_scores.npy"), allow_pickle=False)
            with fetch(task + "/rows") as labels:
                y = labels["y_test"]
                ids = labels["id_test"]
                assert np.unique(ids).size == 500000
                assert (
                    hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest()
                    == spec["test_id_sha256"]
                )
                assert (
                    hashlib.sha256(y.astype("u1").tobytes()).hexdigest()
                    == spec["test_label_sha256"]
                )
            sets = assignments(seed, spec["masks"])
            print("PASS all 2,000 assignment masks for", task, flush=True)
            for si, trainseed in enumerate((42, 102, 202)):
                models = "XGBoost LightGBM CatBoost TabularMLP TabularResNet PLRResNet GPR-Net".split()
                for j, model in enumerate(models):
                    with fetch(f"{task}/{trainseed}/{model}") as m:
                        for block, mapping in enumerate(
                            ("raw", "temperature", "isotonic")
                        ):
                            i = block * 7 + j
                            p = m["p_" + mapping].astype("f8")
                            name = model + "/" + mapping
                            assert name == info["candidates"][i]
                            q = p.clip(1.0e-15, 1 - 1.0e-15)
                            loss = np.where(y, -np.log(q), -np.log1p(-q))
                            residual = p - y
                            bins = [
                                np.digitize(p, np.linspace(0, 1, k + 1)[1:-1])
                                for k in [15, 20]
                            ]

                            def metric(ix):
                                return np.array(
                                    [loss[ix].mean()]
                                    + [
                                        np.abs(
                                            np.bincount(t[ix], weights=residual[ix])
                                        ).sum()
                                        / len(ix)
                                        for t in bins
                                    ]
                                )

                            # Full-set averages are exactly recoverable for loss. Convexity
                            # gives a lower bound for the average of the two half ECEs.
                            full = metric(np.arange(len(y)))
                            record = obs[task, trainseed, name]
                            np.testing.assert_allclose(
                                full[:2],
                                [float(record["logloss"]), float(record["ece15"])],
                                atol=1e-11,
                                rtol=0,
                            )
                            m2 = score[0, :, :, si, i].mean(1)
                            assert np.allclose(m2[:, 0], full[0], rtol=0, atol=1e-11)
                            assert np.all(m2[:, 1:] >= full[1:] - 1e-11)
                            for (d, h, side), ix in sets.items():
                                t = metric(ix)
                                errors.append(np.abs(t - score[d, h, side, si, i]))
                print(
                    "PASS",
                    task,
                    trainseed,
                    "candidate scores on explicit row subsets",
                    flush=True,
                )
    assert len(errors) == 2520
    maximum = np.max(errors, axis=0)
    print(
        "Explicit slice triples",
        len(errors),
        "max abs differences",
        maximum,
        flush=True,
    )
    assert max(maximum) < 1e-11
    print(
        "PASS 4,000 disjoint split masks, full-set identities and 2,520 score triples."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    run(parser.parse_args().archive)

"""Post hoc check on the original, disjoint calibration and test samples.

Raw classifiers only. Run without an argument to regenerate the four choices.
To regenerate the underlying per-fit scores, supply the locked row_outputs.zip.
No weights, calibration maps or cutoffs are fitted in this analysis.
"""

from pathlib import Path
import csv
import hashlib
import json
import argparse
import numpy as np
from replay_holdout import ZIP_SHA, load_npz, ROOT, MODELS, SEEDS

BASE = ROOT / "results/holdout"
CUTOFF = 0.004
PLAN = "4427503d2af1167110549bed1dafa0c8c8faf77240aed82474b339d074778492"


def write(file, rows):
    with (BASE / file).open("w", encoding="utf8", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        wr.writeheader()
        wr.writerows(rows)


def metrics(y, p):
    assert (
        len(y) == len(p) and np.isin(y, [0, 1]).all() and 0 <= p.min() <= p.max() <= 1
    )
    z = np.clip(p, 1e-15, 1 - 1e-15)
    loss = -np.where(y, np.log(z), np.log1p(-z)).mean()

    def ece(k):
        group = np.digitize(p, np.linspace(0, 1, k + 1)[1:-1], right=False)
        return np.abs(np.bincount(group, weights=p - y, minlength=k)).sum() / len(y)

    return dict(loss=loss, ece15=ece(15), ece20=ece(20))


def rescore(archive):
    from scipy.special import expit

    with archive.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == ZIP_SHA
    hashes = {
        name: h
        for name, _, h, _ in json.loads(
            (ROOT / "evidence/drive_checksums.json").read_bytes()
        )
    }
    rows = []
    for task in ["airlines", "higgs"]:
        with load_npz(archive, hashes, task + "/rows") as d:
            ids = [d["id_" + k] for k in ["train", "stop", "cal", "test"]]
            size = 10000000 if task == "airlines" else 11000000
            assert [len(a) for a in ids] == [size - 1000000, 250000, 250000, 500000]
            assert np.all(np.bincount(np.concatenate(ids), minlength=size) == 1)
            ys = [d["y_cal"], d["y_test"]]
        del ids
        deviations = []
        for seed in SEEDS:
            for model in MODELS:
                with load_npz(archive, hashes, f"{task}/{seed}/{model}") as d:
                    cal = expit(d["z_cal"].astype(float))
                    test = d["p_raw"].astype(float)
                    diff = np.abs(test - expit(d["z_test"].astype(float)))
                    assert diff.max() < 1e-7
                    deviations.append(diff.max())
                for k, y, p in zip(("selection", "evaluation"), ys, (cal, test)):
                    rows.append(
                        dict(
                            task=task,
                            seed=seed,
                            classifier=model,
                            side=k,
                            rows=len(p),
                            **{name: f"{x:.15f}" for name, x in metrics(y, p).items()},
                        )
                    )
        print(task, "maximum test-probability discrepancy", max(deviations), flush=True)
    assert len(rows) == 84
    write("raw_partition_scores.csv", rows)


def decide(scores):
    base = min(range(len(MODELS)), key=lambda j: scores[j, 0])
    eligible = [i for i, x in enumerate(scores) if x[1] <= CUTOFF]
    choice = min(eligible, key=lambda j: scores[j, 0], default=None)
    return choice, base


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, nargs="?")
    opt = parser.parse_args()
    assert hashlib.sha256((ROOT / "RAW_CHECK.md").read_bytes()).hexdigest() == PLAN
    BASE.mkdir(parents=True, exist_ok=True)
    if opt.archive:
        rescore(opt.archive)
    with (BASE / "raw_partition_scores.csv").open(encoding="utf8") as f:
        raw = list(csv.DictReader(f))
    assert len(raw) == 84
    report = []
    for task in ["airlines", "higgs"]:
        for k in [15, 20]:

            def scores(side):
                data = []
                for model in MODELS:
                    group = [
                        x
                        for x in raw
                        if (x["task"], x["classifier"], x["side"])
                        == (task, model, side)
                    ]
                    assert [int(x["seed"]) for x in group] == list(SEEDS)
                    assert all(
                        int(x["rows"]) == (250000 if side == "selection" else 500000)
                        for x in group
                    )
                    data.append(
                        [[float(x["loss"]), float(x[f"ece{k}"])] for x in group]
                    )
                return np.mean(data, axis=1).round(12)

            s = scores("selection")
            constrained, base = decide(s)
            v = scores("evaluation")
            record = dict(task=task, bins=k, cap=f"{CUTOFF:.5f}")
            for tag, ix in (("chosen", constrained), ("loss_only", base)):
                record[tag] = MODELS[ix] if ix is not None else "none"
                for role, x in [("s", s), ("v", v)]:
                    for col, m in enumerate(["loss", "ece"]):
                        record[f"{tag}_{role}_{m}"] = (
                            f"{x[ix, col]:.12f}" if ix is not None else ""
                        )
                record[tag + "_pass"] = (
                    int(v[ix, 1] <= CUTOFF) if ix is not None else ""
                )
            report.append(record)
    write("raw_partition.csv", report)
    print("PASS 4 original partition checks. One decision per task and grid.")


if __name__ == "__main__":
    main()

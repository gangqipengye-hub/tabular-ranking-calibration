"""Compare loss ranks, seed-specific frontiers and the frontier of mean scores.

Run python -B tools/selection_geometry.py. Requires only NumPy and released
scores. Index zero is the observation, followed by 1,000 shared test draws.
"""

import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/robustness"
SEEDS = (42, 102, 202)
MODELS = "XGBoost LightGBM CatBoost TabularMLP TabularResNet PLRResNet GPR-Net".split()


def read_scores(task, obs):
    values = np.array(
        [
            [
                np.load(
                    ROOT / f"results/{task}/{seed}/{model}_fixed.npy",
                    allow_pickle=False,
                )
                for model in MODELS
            ]
            for seed in SEEDS
        ]
    ).transpose(0, 2, 1, 3)
    for j, mode in enumerate(("raw", "temperature", "isotonic")):
        original = np.array([[obs[task, s, m, mode] for m in MODELS] for s in SEEDS])
        z = np.concatenate((original[:, None], values[..., 2 * j : 2 * j + 2]), axis=1)
        assert z.shape == (3, 1001, 7, 2) and np.isfinite(z).all()
        yield mode, z


def save(name, rows):
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT / name).open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def line(xs):
    return "|".join(map(str, xs))


def audit(z, task, mode, rule):
    # z[fit, draw, model, metric]. Average scores before this rounding step.
    v = np.round(z, 12)
    assert np.all(np.diff(np.sort(v, axis=2), axis=2) > 0)
    winners = v.argmin(axis=2)
    keep = (winners[:, 1:] == winners[:, :1]).all(axis=(0, 2))
    assert keep.any()
    # Compare every competitor to each target directly.
    dominated = (v[..., None, :, :] < v[..., :, None, :]).all(-1).any(-1)
    changed = (dominated[:, 1:] != dominated[:, :1]).any(-1)
    loss = v[..., 0]
    leader_loss = np.take_along_axis(loss, winners[..., 1:2], axis=-1)
    ranks = 1 + (loss < leader_loss).sum(-1)
    retained = ranks[:, 1:][:, keep]
    locked = (ranks[:, 0] <= 2) & (retained.max(1) <= 2)
    # If the ECE winner stays in the first two loss positions, the two
    # retained winners exhaust the frontier (one model when they coincide).
    assert not changed[locked][:, keep].any()
    order = loss.argsort(-1)
    row = dict(
        dataset=task,
        condition=mode,
        rule=rule,
        eligible=int(keep.sum()),
        any_change=int(changed[:, keep].any(0).sum()),
        changes_by_fit=line(changed[:, keep].sum(1)),
        loss_winner=line(MODELS[i] for i in winners[:, 0, 0]),
        ECE_winner=line(MODELS[i] for i in winners[:, 0, 1]),
        ECE_leader_loss_rank=line(ranks[:, 0]),
        min_rank_in_retained=line(retained.min(1)),
        max_rank_in_retained=line(retained.max(1)),
        frontier_forced_by_top_two_in_all_fits=bool(locked.all()),
        fixed_loss_order_all_draws=bool((order == order[:, :1]).all()),
    )
    return row, keep, changed, dominated[:, 0], order


def matched_higgs(z, seedwise, mean):
    _, keep, changed, observed, order = seedwise
    _, mean_keep, mean_changed, mean_observed, mean_order = mean
    assert np.all(~keep | mean_keep)
    assert (observed == mean_observed).all() and (order == mean_order[0, 0]).all()
    seed_hits = changed[:, keep]
    mean_hits = mean_changed[0, keep]
    any_hits = seed_hits.any(0)
    assert not (mean_hits & ~any_hits).any()
    tab = []
    for n in range(4):
        flag = seed_hits.sum(0) == n
        tab.append(
            dict(
                seeds_changed=n,
                eligible=int(flag.sum()),
                mean_scores_changed=int((mean_hits & flag).sum()),
                mean_scores_unchanged=int((~mean_hits & flag).sum()),
            )
        )
    assert [r["mean_scores_changed"] for r in tab] == [0, 20, 41, 15]
    assert [r["mean_scores_unchanged"] for r in tab] == [250, 246, 26, 1]
    subset = []
    for name, hits in [
        *zip(SEEDS, seed_hits),
        ("fit_weighted_equally", seed_hits),
        ("any_seed", any_hits),
        ("mean_scores", mean_hits),
    ]:
        subset.append(
            dict(
                rule=str(name),
                changed=int(hits.sum()),
                eligible=hits.size,
                percent=round(100 * int(hits.sum()) / hits.size, 3),
            )
        )
    assert [r["changed"] for r in subset] == [91, 300, 57, 448, 349, 76]

    # Reselect the original winners and the eligible draws without GPR-Net.
    assert MODELS[-1] == "GPR-Net"
    reduced = z[:, :, :-1, :]
    for rule, values, total in [
        ("seedwise", reduced, 503),
        ("mean", reduced.mean(0, keepdims=True), 886),
    ]:
        row = audit(values, "higgs", "raw", rule)[0]
        assert (row["any_change"], row["eligible"]) == (0, total)
        assert row["frontier_forced_by_top_two_in_all_fits"]
        print(f"HIGGS raw without GPR-Net, {rule}: {row['any_change']}/{total}")
    save("higgs_count_cross_tab.csv", tab)
    save("higgs_matched_rules.csv", subset)


def main():
    with (ROOT / "evidence/BINARY_V1/scores.csv").open(encoding="utf8") as f:
        obs = {
            (r["dataset"], int(r["seed"]), r["model"], r["mode"]): [
                float(r[k]) for k in ("logloss", "ece15")
            ]
            for r in csv.DictReader(f)
        }
    rows = []
    for task in ("airlines", "higgs"):
        for mode, z in read_scores(task, obs):
            seedwise = audit(z, task, mode, "seedwise")
            mean = audit(z.mean(axis=0, keepdims=True), task, mode, "mean")
            rows.extend([seedwise[0], mean[0]])
            if task == "higgs" and mode == "raw":
                matched_higgs(z, seedwise, mean)
    assert [r["any_change"] for r in rows] == [
        0,
        0,
        25,
        0,
        86,
        0,
        349,
        108,
        0,
        0,
        24,
        0,
    ]
    assert [r["eligible"] for r in rows] == [
        699,
        881,
        28,
        276,
        95,
        319,
        599,
        932,
        68,
        334,
        33,
        389,
    ]
    means = rows[1::2]
    assert [int(r["ECE_leader_loss_rank"]) for r in means] == [1, 4, 1, 4, 2, 1]
    assert sum(r["frontier_forced_by_top_two_in_all_fits"] for r in means) == 4
    save("table_b2_geometry.csv", rows)
    print(
        "PASS 12 conditional counts, four constrained mean frontiers, 599 matched draws."
    )


if __name__ == "__main__":
    main()

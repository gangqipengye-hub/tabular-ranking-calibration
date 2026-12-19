"""Post-hoc checks using only the score-level release. Python 3 + NumPy.
Run python -B tools/aggregate_scores.py from the analysis root.
All fixed and refitted comparisons use matched test draw indices."""

from pathlib import Path
import csv, os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np

p = Path(__file__).resolve().parents[1]
out = p / "results/robustness"
out.mkdir(exist_ok=True, parents=True)
S = [42, 102, 202]
M = "XGBoost LightGBM CatBoost TabularMLP TabularResNet PLRResNet GPR-Net".split()


def rows(f):
    with Path(f).open(encoding="utf8") as h:
        return list(csv.DictReader(h))


def save(file, data):
    with (out / file).open("w", encoding="utf8", newline="") as h:
        w = csv.DictWriter(h, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)


obs = {
    (i["dataset"], int(i["seed"]), i["model"], i["mode"]): [
        float(i["logloss"]),
        float(i["ece15"]),
    ]
    for i in rows(p / "evidence/BINARY_V1/scores.csv")
}


def measure(z):
    # shape = seeds, draws with observation first, models, scores
    # Averaging (if any) precedes rounding. Neither rule pools probabilities.
    x = np.round(z, 12)
    assert np.all(np.diff(np.sort(x, axis=2), axis=2) > 0)
    a = x.argmin(2)
    keep = (a[:, 1:] == a[:, 0:1]).all((0, 2))
    order = x[..., 0].argsort(-1)
    e = np.take_along_axis(x[..., 1], order, axis=-1)
    rec = e == np.minimum.accumulate(e, axis=-1)
    f = np.take_along_axis(rec, order.argsort(-1), axis=-1)
    different = f[:, 1:] != f[:, 0:1]
    return keep, different


def score(d, file):
    return np.stack(
        [
            np.stack(
                [
                    np.load(
                        p / "results" / d / str(s) / (m + "_" + file + ".npy"),
                        allow_pickle=False,
                    )
                    for m in M
                ],
                1,
            )
            for s in S
        ]
    )


def pick(x, order):
    return np.take_along_axis(x, order[..., None], -1)[..., 0]


original = rows(p / "results/frontier/stable_leaders.csv")
cases = []
cal = []
effects = []
for d in ["airlines", "higgs"]:
    fixed = score(d, "fixed")
    for j, cond in enumerate(["raw", "temperature", "isotonic"]):
        recorded = np.array([[obs[d, s, m, cond] for m in M] for s in S])
        z0 = fixed[..., 2 * j : 2 * j + 2]
        z = np.concatenate((recorded[:, None], z0), axis=1)
        keep, change = measure(z)
        km, cm = measure(z.mean(0, keepdims=True))
        assert np.isfinite(z).all() and z.shape == (3, 1001, 7, 2)
        # Leader preservation refers to the corresponding observed decision rule.
        hit = change.any((0, 2))
        hm = cm.any((0, 2))
        r = next(i for i in original if (i["task"], i["mode"]) == (d, cond))
        assert int(keep.sum()) == int(r["both_leaders_stable"])
        assert int((keep & ~hit).sum()) == int(r["stable_front_unchanged"])
        cases.append(
            dict(
                task=d,
                method=cond,
                eligible=keep.sum(),
                changed=(hit & keep).sum(),
                same_model_changed_at_least_two_seeds=(
                    (change.sum(0) >= 2).any(-1) & keep
                ).sum(),
                avg_eligible=km.sum(),
                avg_changed=(km & hm).sum(),
                both_eligible=(km & keep).sum(),
                avg_changed_given_both=(km & keep & hm).sum(),
            )
        )
        if d == "higgs" and not j:
            assert (
                keep.sum(),
                (hit & keep).sum(),
                km.sum(),
                (km & hm).sum(),
                (keep & km & hm).sum(),
            ) == (599, 349, 932, 108, 76)
            assert (change[0].any(-1) & keep).sum() == 91
            assert (change[1].any(-1) & keep).sum() == 300
            assert (change[2].any(-1) & keep).sum() == 57
            save(
                "higgs_matched.csv",
                [
                    dict(
                        seedwise_changed=int(s),
                        means_changed=int(m),
                        n=int((keep & km & (hit == s) & (hm == m)).sum()),
                    )
                    for s in (False, True)
                    for m in (False, True)
                ],
            )
            assert np.all(keep <= km)
            assert (keep & hit & ~hm).sum() == 273 and (keep & ~hit & hm).sum() == 0
            assert (keep & (change.any(-1).sum(0) >= 2)).sum() == 83
            assert (keep & (change.sum(0) >= 2).any(-1)).sum() == 72
            # With identical observed fronts across seeds, a switch by the same
            # model at multiple seeds also has the same direction.
            f = ~((recorded[:, :, None, :] < recorded[:, None, :, :]).all(-1)).any(1)
            assert np.array_equal(f, np.broadcast_to(f[0], f.shape))
            # Compare three decision rules on their common set of retained leaders.
            ids = (keep & km).nonzero()[0]
            save(
                "higgs_eligible.csv",
                [
                    dict(
                        draw_zero_based=k,
                        seedwise=int(hit[k]),
                        means=int(hm[k]),
                        n_seeds=int(change[:, k, :].any(-1).sum()),
                        same_model_two=int((change[:, k, :].sum(0) >= 2).any()),
                    )
                    for k in ids
                ],
            )
            for i, m in enumerate(M):
                effects.append(
                    dict(
                        model=m,
                        n1=((change[..., i].sum(0) == 1) & keep).sum(),
                        n2=((change[..., i].sum(0) == 2) & keep).sum(),
                        n3=((change[..., i].sum(0) == 3) & keep).sum(),
                    )
                )
        if j:
            z1 = score(d, "refit" if j == 1 else "iso_scipy")[..., :2]
            e0 = np.round(z0[..., 1], 12)
            e1 = np.round(z1[..., 1], 12)
            l1 = np.round(z1[..., 0], 12)
            old = e0.argmin(-1)
            new = e1.argmin(-1)
            switch = old != new
            dll = pick(l1, new) - pick(l1, old)
            pre = pick(e0, new) - pick(e0, old)
            post = pick(e1, old) - pick(e1, new)
            a = np.round(z0[..., 1].mean(0), 12).argmin(-1)
            b = np.round(z1[..., 1].mean(0), 12).argmin(-1)
            cal.append(
                dict(
                    task=d,
                    method=cond,
                    switches=switch.sum(),
                    median_ECE_difference=np.median(post[switch]),
                    over001=(post > 0.001).sum(),
                    both_over001=((pre > 0.001) & (post > 0.001)).sum(),
                    new_worse_LL=(switch & (dll > 0)).sum(),
                    median_abs_LL_difference=np.median(np.abs(dll[switch])),
                    mean_score_switch=(a != b).sum(),
                )
            )
save("six_conditions.csv", cases)
save("switches.csv", cal)
save("changed_models.csv", effects)
for f in ("six_conditions.csv", "switches.csv"):
    print((out / f).read_text())
draw = out / "bins_draws.csv"
if draw.exists():
    vals = rows(draw)
    ks = (5, 10, 15, 20, 30)
    common = [a for a in vals if all(int(a[f"eligible_{k}"]) for k in ks)]
    changed = [
        dict(
            width=k,
            common_eligible=len(common),
            any_change=sum(int(i[f"changes_{k}"]) > 0 for i in common),
            all_seeds=sum(int(i[f"changes_{k}"]) == 3 for i in common),
        )
        for k in ks
    ]
    save("bins_common.csv", changed)
    print((out / "bins_common.csv").read_text())

    assert len(common) == 243 and len(vals) == 1000
    joint = rows(out / "higgs_eligible.csv")
    assert len(joint) == sum(int(v["eligible_15"]) for v in vals)
    for i in joint:
        v = vals[int(i["draw_zero_based"])]
        assert v["eligible_15"] == "1" and i["n_seeds"] == v["changes_15"]

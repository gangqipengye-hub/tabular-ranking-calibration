"""Rebuild the post hoc validation tables from numerical scores (no fitting).

Inputs and statistical units are specified in VALIDATION.md. Both selection
rules see S only. Outcomes are computed on V after model IDs have been locked.
"""

from pathlib import Path
import csv
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / "results/holdout"
OUT = ROOT / "results/validation"
SPEC = json.loads((OLD / "design.json").read_bytes())
NAMES = SPEC["candidates"]
SEEDS = SPEC["seeds"]
CAP = 0.004
assert SEEDS == [42, 102, 202] and NAMES[11] == "TabularResNet/temperature"
GRIDS = {15: 1, 20: 2}
SIZES = [250000, 200000]
SIDES = {"A_to_B": slice(0, 1), "B_to_A": slice(1, 2), "both": slice(0, 2)}
POOLS = {
    "raw": list(range(7)),
    "add_temp_res": list(range(7)) + [11],
    "temp_only": list(range(7, 14)),
    "drop_temp_res": [i for i in range(21) if i != 11],
    "all": list(range(21)),
}


def save(name, rows):
    def fmt(x):
        if isinstance(x, (float, np.floating)):
            assert np.isfinite(x)
            return f"{x:.12f}"
        return x

    with (OUT / (name + ".csv")).open("w", encoding="utf-8", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        for row in rows:
            assert row.keys() == rows[0].keys()
            w.writerow({key: fmt(val) for key, val in row.items()})
    print(name, len(rows), flush=True)


def scores(name, shape):
    x = np.load(name, allow_pickle=False)
    assert x.shape == shape and np.isfinite(x).all() and (x >= 0).all()
    return x


def choose(s, k, cols):
    """Inputs have shape (..., candidates, metrics). The first tied entry wins."""
    sub = s[..., cols, :]
    ok = sub[..., k] <= CAP
    a = np.where(ok, sub[..., 0], np.inf).argmin(-1)
    b = sub[..., 0].argmin(-1)
    return np.where(ok.any(-1), np.asarray(cols)[a], -1), np.asarray(cols)[b]


def outcomes(v, picks, k):
    a, b = picks

    def get(i, j):
        # Masked entries will not enter any average, even if no choice exists.
        return np.take_along_axis(v[..., j], np.maximum(0, i)[..., None], -1)[..., 0]

    return dict(
        valid=a >= 0,
        C=get(a, k) <= CAP,
        L=get(b, k) <= CAP,
        ll_C=get(a, 0),
        ll_L=get(b, 0),
        switched=a != b,
    )


def estimate(values, valid):
    """Ratio and linearized MCSE. Axis zero indexes randomization units."""
    total = np.where(valid, values, 0.0).reshape(len(valid), -1).sum(1)
    n = valid.reshape(len(valid), -1).sum(1)
    assert n.sum() > 0
    mu = total.sum() / n.sum()
    se = (total - mu * n).std(ddof=1) / np.sqrt(len(n)) / n.mean()
    return mu, se


def effect(o):
    return (o["C"].astype(int) - o["L"].astype(int)) * 100


def extra(o):
    return o["ll_C"] - o["ll_L"]


def summary(o, keep=None):
    use = o["valid"] if keep is None else keep
    assert not np.any(use & ~o["valid"])

    def count(x):
        return int(np.count_nonzero(use & x))

    pp, se = estimate(effect(o), use)
    loss, lse = estimate(extra(o), use)
    return dict(
        units=len(use),
        attempts=use.size,
        valid=int(use.sum()),
        excluded=int((~use).sum()),
        passed=count(o["C"]),
        baseline=count(o["L"]),
        gained=count(o["C"] & ~o["L"]),
        lost=count(~o["C"] & o["L"]),
        switched=count(o["switched"]),
        pct=100 * o["C"][use].mean(),
        baseline_pct=100 * o["L"][use].mean(),
        delta_pp=pp,
        mcse_pp=se,
        loss_C=o["ll_C"][use].mean(),
        loss_L=o["ll_L"][use].mean(),
        delta_loss=loss,
        mcse_loss=lse,
    )


def sizes():
    raw = scores(OUT / "nested_scores.npy", (2, 5000, 2, 3, 7, 3))
    x = raw.mean(3).round(12)
    cells = []
    changes = []
    for grid, k in GRIDS.items():
        picks = [choose(s, k, POOLS["raw"]) for s in x]
        # Hold S fixed while scoring on either V. The two sides are disjoint.
        result = {
            (i, j): outcomes(x[j, :, ::-1], picks[i], k)
            for i in range(2)
            for j in range(2)
        }
        common = (picks[0][0] >= 0) & (picks[1][0] >= 0)
        for direction, index in SIDES.items():
            both = common[:, index]
            part = {
                key: {t: val[:, index] for t, val in d.items()}
                for key, d in result.items()
            }
            for (s, v), o in part.items():
                for label, keep in [("own", o["valid"]), ("common", both)]:
                    cells.append(
                        dict(
                            grid=grid,
                            direction=direction,
                            eligible=label,
                            S=SIZES[s],
                            V=SIZES[v],
                            **summary(o, keep),
                        )
                    )
            for a, b in [
                ((0, 1), (0, 0)),
                ((1, 1), (1, 0)),
                ((1, 0), (0, 0)),
                ((1, 1), (0, 1)),
                ((1, 1), (0, 0)),
            ]:
                p, q = part[a], part[b]
                pp, se = estimate(effect(p) - effect(q), both)
                dl, lse = estimate(extra(p) - extra(q), both)
                changes.append(
                    dict(
                        grid=grid,
                        direction=direction,
                        S_new=SIZES[a[0]],
                        V_new=SIZES[a[1]],
                        S_old=SIZES[b[0]],
                        V_old=SIZES[b[1]],
                        valid=int(both.sum()),
                        C_change_pp=100 * (p["C"][both].mean() - q["C"][both].mean()),
                        L_change_pp=100 * (p["L"][both].mean() - q["L"][both].mean()),
                        delta_pp=pp,
                        mcse_pp=se,
                        delta_loss=dl,
                        mcse_loss=lse,
                    )
                )
    save("size_cells", cells)
    save("size_contrasts", changes)


def parents():
    data = scores(OUT / "outer_scores.npy", (200, 50, 2, 3, 7, 3))
    original = np.load(OLD / "higgs_scores.npy", allow_pickle=False)[1, :, :, :, :7, :]
    assert np.max(abs(data[0] - original[:50])) < 1e-12
    x = data.mean(3).round(12)
    rows = []
    groups = []
    for grid, k in GRIDS.items():
        for i, name in enumerate(["A_to_B", "B_to_A"]):
            p = choose(x[:, :, i], k, POOLS["raw"])
            o = outcomes(x[:, :, 1 - i], p, k)
            n = o["valid"].sum(1)
            net = np.where(o["valid"], effect(o), 0).sum(1)
            for j in range(len(data)):
                keep = o["valid"][j]
                rows.append(
                    dict(
                        grid=grid,
                        direction=name,
                        parent=j + 1,
                        valid=n[j],
                        passed=int((keep & o["C"][j]).sum()),
                        baseline=int((keep & o["L"][j]).sum()),
                        total_extra=extra(o)[j, keep].sum(),
                    )
                )
            for start in [0, 1]:
                part = {t: v[start:] for t, v in o.items()}
                sign = net[start:]
                valid = n[start:] > 0
                groups.append(
                    dict(
                        grid=grid,
                        direction=name,
                        first_parent=start + 1,
                        **summary(part),
                        positive=int((sign > 0).sum()),
                        zero=int(((sign == 0) & valid).sum()),
                        negative=int((sign < 0).sum()),
                        undefined=int((~valid).sum()),
                    )
                )
    save("parents", rows)
    save("parent_summary", groups)


def original():
    policies = []
    routes = []
    same = []
    cross = []
    averages = []
    for task in ["higgs", "airlines"]:
        raw = scores(OLD / (task + "_scores.npy"), (2, 1000, 2, 3, 21, 3))[0]
        mean = raw.mean(2).round(12)
        for side, direction in enumerate(["forward", "reverse"]):
            for fit in ["mean", *SEEDS]:
                x = mean if fit == "mean" else raw[:, :, SEEDS.index(fit)].round(12)
                s, v = x[:, side], x[:, 1 - side]
                opts = POOLS if fit == "mean" else {k: POOLS[k] for k in ["raw", "all"]}
                for grid, k in GRIDS.items():
                    key = dict(task=task, direction=direction, grid=grid, fit=fit)
                    chosen = {label: choose(s, k, cols) for label, cols in opts.items()}
                    for label, picks in chosen.items():
                        a, b = picks
                        o = outcomes(v, picks, k)
                        o["valid"]
                        policies.append(dict(**key, pool=label, **summary(o)))
                        full = chosen["all"]
                        same.append(
                            dict(
                                **key,
                                pool=label,
                                all_matched=int(((a >= 0) & (full[0] >= 0)).sum()),
                                same_C=int(((a >= 0) & (a == full[0])).sum()),
                                same_L=int((b == full[1]).sum()),
                                both_rules_identical=int(
                                    ((a >= 0) & (a == full[0]) & (b == full[1])).sum()
                                ),
                            )
                        )
                        if side == 0:
                            for ca, cb in np.unique(np.stack([a, b], axis=1), axis=0):
                                use = (a == ca) & (b == cb)
                                routes.append(
                                    dict(
                                        **key,
                                        pool=label,
                                        choice_C=NAMES[ca] if ca >= 0 else "none",
                                        choice_L=NAMES[cb],
                                        n=int(use.sum()),
                                        passed=int(o["C"][use].sum())
                                        if ca >= 0
                                        else "",
                                        baseline=int(o["L"][use].sum()),
                                        delta_loss=extra(o)[use].mean()
                                        if ca >= 0
                                        else "",
                                    )
                                )
                    if fit == "mean":
                        for rule, g in GRIDS.items():
                            c, l = choose(s, g, POOLS["raw"])
                            o = outcomes(v, (c, l), k)
                            cross.append(
                                dict(
                                    task=task,
                                    direction=direction,
                                    selection_bins=rule,
                                    evaluation_bins=grid,
                                    valid=int(o["valid"].sum()),
                                    passed=int((o["C"] & o["valid"]).sum()),
                                )
                            )
        # Average the three single-fit contrasts within a split. No tripling of the sample size.
        for grid, k in GRIDS.items():
            fits = []
            for r in range(3):
                x = raw[:, :, r].round(12)
                fits.append(outcomes(x[:, 1], choose(x[:, 0], k, POOLS["raw"]), k))
            ok = np.logical_and.reduce([o["valid"] for o in fits])
            pp, se = estimate(np.mean([effect(o) for o in fits], 0), ok)
            dl, lse = estimate(np.mean([extra(o) for o in fits], 0), ok)
            averages.append(
                dict(
                    task=task,
                    grid=grid,
                    matched=ok.sum(),
                    delta_pp=pp,
                    mcse_pp=se,
                    delta_loss=dl,
                    mcse_loss=lse,
                )
            )
    save("policies", policies)
    save("substitutions", routes)
    save("agreement", same)
    save("grid_choices", cross)
    save("seed_effects", averages)


if __name__ == "__main__":
    sizes()
    parents()
    original()

"""Independent replay of tables under results/validation, using explicit loops.

Does not import validation.py. Each row is checked for both decision rules.
Regenerate and compare assignment fingerprints using replay_validation.py.
"""

from pathlib import Path
from collections import defaultdict
import csv
import json
from math import sqrt
import numpy as np

R = Path(__file__).resolve().parents[1] / "results"
OUT = R / "validation"
D = json.loads((R / "holdout/design.json").read_bytes())
names = D["candidates"]


def read(name):
    with (OUT / (name + ".csv")).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def table(name, keys, n):
    a = read(name)
    index = {tuple(r[k] for k in keys.split()): r for r in a}
    assert len(index) == len(a) == n, name
    return index


def verify(row, **values):
    for key, num in values.items():
        val = row[key]
        if num is None:
            assert val == "", (key, row)
        else:
            assert abs(float(val) - num) < 2e-11, (key, val, num, row)


def average(x):
    # Explicit summation of three separate metrics. Candidate precedes metric.
    return (
        ((x[..., 0, :, :] + x[..., 1, :, :] + x[..., 2, :, :]) / 3).round(12).tolist()
    )


def choice(s, k, allowed):
    order = sorted(allowed, key=lambda j: s[j][0])
    return next((j for j in order if s[j][k] <= 0.004), None), order[0]


def check(v, k, pair):
    a, b = pair
    if a is None:
        return [0] * 8
    c, l = v[a][k] <= 0.004, v[b][k] <= 0.004
    return [1, c, l, c and not l, l and not c, a != b, v[a][0], v[b][0]]


def ratio(z, n):
    r = sum(z) / sum(n)
    # Influence residual summed within each simulation unit.
    se = sqrt(
        len(z) / (len(z) - 1) * sum((v - r * w) ** 2 for v, w in zip(z, n))
    ) / sum(n)
    return r, se


def totals(row, obs, attempts):
    n, c, l, g, h, w, a, b = obs.T
    a0, se = ratio(100 * (c - l), n)
    dl, sl = ratio(a - b, n)
    verify(
        row,
        units=len(n),
        attempts=attempts,
        valid=n.sum(),
        excluded=attempts - n.sum(),
        passed=c.sum(),
        baseline=l.sum(),
        gained=g.sum(),
        lost=h.sum(),
        switched=w.sum(),
        pct=c.sum() * 100 / n.sum(),
        baseline_pct=l.sum() * 100 / n.sum(),
        delta_pp=a0,
        mcse_pp=se,
        loss_C=a.sum() / n.sum(),
        loss_L=b.sum() / n.sum(),
        delta_loss=dl,
        mcse_loss=sl,
    )


def pairs():
    vals = table("size_cells", "grid direction eligible S V", 48)
    contrast = table("size_contrasts", "grid direction S_new V_new S_old V_old", 30)
    nested = average(np.load(OUT / "nested_scores.npy", allow_pickle=False))
    N = ["250000", "200000"]
    for k, grid in enumerate(["15", "20"], 1):
        rec = np.zeros((2, 2, 5000, 2, 8))
        for i in range(5000):
            for side in (0, 1):
                for s in (0, 1):
                    pair = choice(nested[s][i][side], k, range(7))
                    for v in (0, 1):
                        rec[s, v, i, side] = check(nested[v][i][1 - side], k, pair)
        common = rec[:, :, :, :, 0].min(axis=(0, 1))
        for direction, sl in [
            ("A_to_B", slice(0, 1)),
            ("B_to_A", slice(1, 2)),
            ("both", slice(0, 2)),
        ]:
            cur = rec[:, :, :, sl, :]
            other = cur * common[None, None, :, sl, None]
            for label, x in [("own", cur), ("common", other)]:
                for i in range(2):
                    for j in range(2):
                        row = vals.pop((grid, direction, label, N[i], N[j]))
                        totals(row, x[i, j].sum(axis=1), x[i, j, :, :, 0].size)
            for i, j, u, v in [
                (0, 1, 0, 0),
                (1, 1, 1, 0),
                (1, 0, 0, 0),
                (1, 1, 0, 1),
                (1, 1, 0, 0),
            ]:
                row = contrast.pop((grid, direction, N[i], N[j], N[u], N[v]))
                n = other[i, j, :, :, 0].sum(1)
                _, c, l, _, _, _, a, b = (other[i, j] - other[u, v]).sum(1).T
                dp, sp = ratio(100 * (c - l), n)
                dl, sloss = ratio(a - b, n)
                verify(
                    row,
                    valid=sum(n),
                    C_change_pp=100 * sum(c) / sum(n),
                    L_change_pp=100 * sum(l) / sum(n),
                    delta_pp=dp,
                    mcse_pp=sp,
                    delta_loss=dl,
                    mcse_loss=sloss,
                )
    assert not vals and not contrast
    print("PASS 48 nested cells, 30 paired differences and permutation-level precision")


def parents():
    rows = table("parents", "grid direction parent", 800)
    sums = table("parent_summary", "grid direction first_parent", 8)
    x = average(np.load(OUT / "outer_scores.npy", allow_pickle=False))
    for k, grid in enumerate(["15", "20"], 1):
        for side, label in enumerate(["A_to_B", "B_to_A"]):
            numbers = []
            for j, p in enumerate(x, 1):
                g = np.array(
                    [check(a[1 - side], k, choice(a[side], k, range(7))) for a in p],
                    dtype=float,
                ).sum(axis=0)
                numbers.append(g)
                verify(
                    rows.pop((grid, label, str(j))),
                    valid=g[0],
                    passed=g[1],
                    baseline=g[2],
                    total_extra=g[6] - g[7],
                )
            for f in [0, 1]:
                a = np.array(numbers[f:])
                row = sums.pop((grid, label, str(f + 1)))
                totals(row, a, len(a) * 50)
                diff = a[:, 1] - a[:, 2]
                verify(
                    row,
                    negative=sum(diff < 0),
                    zero=sum((diff == 0) & (a[:, 0] > 0)),
                    positive=sum(diff > 0),
                    undefined=sum(a[:, 0] == 0),
                )
    assert not rows and not sums
    print(
        "PASS 800 fixed-pool comparisons and 8 aggregates with parent-level precision"
    )


def original():
    fields = "task direction grid fit pool"
    policies = table("policies", fields, 88)
    agreement = table("agreement", fields, 88)
    routes = table("substitutions", fields + " choice_C choice_L", 89)
    cross = table("grid_choices", "task direction selection_bins evaluation_bins", 16)
    seedavg = table("seed_effects", "task grid", 4)
    t = names.index("TabularResNet/temperature")
    candidate_sets = dict(
        raw=[j for j, x in enumerate(names) if x.endswith("/raw")],
        temp_only=[j for j, x in enumerate(names) if x.endswith("/temperature")],
        all=list(range(len(names))),
        drop_temp_res=[j for j in range(len(names)) if j != t],
    )
    candidate_sets["add_temp_res"] = candidate_sets["raw"] + [t]
    for task in ["higgs", "airlines"]:
        raw = np.load(R / "holdout" / f"{task}_scores.npy", allow_pickle=False)[0]
        stored = {}
        for fit, x in [("mean", average(raw))] + [
            (str(seed), raw[:, :, z].round(12).tolist())
            for z, seed in enumerate(D["seeds"])
        ]:
            for side, direction in enumerate(["forward", "reverse"]):
                for k, grid in enumerate(["15", "20"], 1):
                    complete = [
                        choice(pair[side], k, candidate_sets["all"]) for pair in x
                    ]
                    for opt, cols in candidate_sets.items():
                        if fit != "mean" and opt not in ("raw", "all"):
                            continue
                        key = (task, direction, grid, fit, opt)
                        picked = [choice(pair[side], k, cols) for pair in x]
                        obs = np.array(
                            [check(pair[1 - side], k, p) for pair, p in zip(x, picked)],
                            float,
                        )
                        totals(policies.pop(key), obs, len(x))
                        verify(
                            agreement.pop(key),
                            all_matched=sum(
                                a is not None and b is not None
                                for (a, _), (b, _) in zip(picked, complete)
                            ),
                            same_C=sum(
                                a is not None and a == b
                                for (a, _), (b, _) in zip(picked, complete)
                            ),
                            same_L=sum(
                                a == b for (_, a), (_, b) in zip(picked, complete)
                            ),
                            both_rules_identical=sum(
                                p[0] is not None and p == q
                                for p, q in zip(picked, complete)
                            ),
                        )
                        if side == 0:
                            groups = defaultdict(list)
                            for i, p in enumerate(picked):
                                groups[p].append(i)
                            for (a, b), idx in groups.items():
                                row = routes.pop(
                                    key
                                    + (names[a] if a is not None else "none", names[b])
                                )
                                vs = [x[i][1] for i in idx]
                                verify(
                                    row,
                                    n=len(idx),
                                    passed=None
                                    if a is None
                                    else sum(v[a][k] <= 0.004 for v in vs),
                                    baseline=sum(v[b][k] <= 0.004 for v in vs),
                                    delta_loss=None
                                    if a is None
                                    else sum(v[a][0] - v[b][0] for v in vs) / len(idx),
                                )
                            if opt == "raw" and fit != "mean":
                                stored[grid, fit] = obs
                        if opt == "raw" and fit == "mean":
                            for j, ev in enumerate(["15", "20"], 1):
                                verify(
                                    cross.pop((task, direction, grid, ev)),
                                    valid=sum(p[0] is not None for p in picked),
                                    passed=sum(
                                        p[0] is not None
                                        and pair[1 - side][p[0]][j] <= 0.004
                                        for p, pair in zip(picked, x)
                                    ),
                                )
        for grid in ["15", "20"]:
            a = np.array([stored[grid, str(seed)] for seed in D["seeds"]])
            ok = a[:, :, 0].min(0)
            d = a.mean(0) * ok[:, None]
            dp, sp = ratio(100 * (d[:, 1] - d[:, 2]), ok)
            dl, sl = ratio(d[:, 6] - d[:, 7], ok)
            verify(
                seedavg.pop((task, grid)),
                matched=sum(ok),
                delta_pp=dp,
                mcse_pp=sp,
                delta_loss=dl,
                mcse_loss=sl,
            )
    assert not any([policies, agreement, routes, cross, seedavg])
    print(
        "PASS 88 original policy rows, 88 paired agreements, 89 substitutions, 16 grid comparisons, 4 seed averages"
    )


if __name__ == "__main__":
    pairs()
    parents()
    original()

"""Independent replay of published pool summaries from per-fit scores.

No imports from pool_study.py. Sort loss once, then scan eligibility. Use
integer pass counts and an explicit variance of the paired partition sums.
"""

from pathlib import Path
from collections import defaultdict
import csv
import math
import numpy as np

BASE = Path(__file__).resolve().parents[1] / "results"
HERE = BASE / "pools"
MODELS = "XGBoost LightGBM CatBoost TabularMLP TabularResNet PLRResNet GPR-Net".split()
N = 5000
D = 2 * N
LARGE, SMALL = 250000, 200000
VERIFIED = 0


def read(file):
    with file.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def indexed(name, fields):
    rows = read(HERE / (name + ".csv"))
    keys = {tuple(r[f] for f in fields.split()): r for r in rows}
    assert len(keys) == len(rows)
    return keys


def test(row, **expected):
    global VERIFIED
    for k, x in expected.items():
        if isinstance(x, (int, np.integer)):
            assert int(row[k]) == int(x), (k, x, row)
        elif isinstance(x, str):
            assert row[k] == x, (k, x, row)
        else:
            assert math.isclose(float(row[k]), x, rel_tol=0, abs_tol=1.1e-12), (
                k,
                x,
                row,
            )
        VERIFIED += 1


def check_estimate(row, ok, values, unit, sekey):
    good = np.where(ok, values.astype(float), 0.0)
    point = good.sum() / ok.sum()
    summands = (good - ok * point).reshape(N, 2).sum(axis=1)
    se = math.sqrt(N / (N - 1) * np.sum(summands * summands)) / ok.sum()
    test(row, **{unit: point, sekey: se})


def designs(task):
    path = (
        BASE / "validation/nested_scores.npy"
        if task == "higgs"
        else HERE / "airlines_eval.npy"
    )
    x = np.load(path, allow_pickle=False)
    assert x.shape == (2, N, 2, 3, 7, 3)
    a = np.load(HERE / (task + "_select.npy"), allow_pickle=False)
    assert a.shape == (N, 3, 7, 3)
    # Flatten in the order of the evaluation halves. Test-pool S is the other half.
    evalu = np.round(x.reshape(2, D, 3, 7, 3).sum(axis=2) / 3, 12)
    cal = np.repeat(np.round(a.sum(axis=1) / 3, 12), 2, axis=0)
    full = []
    raw = read(BASE / "holdout/raw_partition_scores.csv")
    for model in MODELS:
        items = [
            r
            for r in raw
            if r["task"] == task
            and r["side"] == "selection"
            and r["classifier"] == model
        ]
        assert {r["seed"] for r in items} == {"42", "102", "202"}
        full.append(
            [
                round(math.fsum(float(r[k]) for r in items) / 3, 12)
                for k in ("loss", "ece15", "ece20")
            ]
        )
    inputs = [
        evalu[0, np.arange(D) ^ 1],
        evalu[1, np.arange(D) ^ 1],
        cal,
        np.tile(full, (D, 1, 1)),
    ]
    return inputs, evalu


def inspect(task, grid, inputs, ev, tables):
    cells, changes, subs, sources, limits = tables
    col = 1 if grid == 15 else 2
    order = [np.argsort(x[:, :, 0], axis=1, kind="stable") for x in inputs]
    idx = np.arange(D)
    fits = [x[idx[:, None], r, col] for x, r in zip(inputs, order)]
    fixed = (np.minimum.reduce(fits[0], axis=1) <= 0.0038) & (
        np.minimum.reduce(fits[1], axis=1) <= 0.0038
    )
    signs = defaultdict(list)
    for h in range(380, 421):
        key = (task, str(grid), f"{h / 100000:.5f}")
        cap = float(key[-1])
        valid = []
        stats = []
        for rank, vals in zip(order, fits):
            allowed = vals <= cap
            feasible = allowed.sum(axis=1) > 0
            valid.append(feasible)
            # First allowed classifier after stable sort. Ignore the arbitrary
            # index from all-false rows using the explicit feasibility mask.
            pos = np.argmax(allowed, axis=1)
            chosen = rank[idx, pos]
            base = rank[:, 0]
            C = ev[:, idx, chosen, col] <= cap
            L = ev[:, idx, base, col] <= cap
            lc = ev[:, idx, chosen, 0]
            ll = ev[:, idx, base, 0]
            stats.append(
                (chosen, base, C, L, lc, ll, C.astype(int) - L.astype(int), lc - ll)
            )
        common = valid[0] & valid[1]
        cross = valid[1] & valid[2]
        policies = [
            (0, "own", valid[0]),
            (0, "common", common),
            (0, "window", fixed),
            (1, "own", valid[1]),
            (1, "common", common),
            (1, "window", fixed),
            (1, "cross", cross),
            (2, "own", valid[2]),
            (2, "cross", cross),
            (3, "own", valid[3]),
        ]
        for j, denom, ok in policies:
            assert not (ok & ~valid[j]).any()
            source = "test" if j < 2 else "cal"
            size = LARGE if j in (0, 3) else SMALL
            at = (*key, source, str(size), denom)
            chosen, base, C, L, lc, ll, gap, cost = stats[j]
            used = int(ok.sum())
            main = dict(
                valid=used,
                units=N,
                attempted=D,
                no_choice=int((~valid[j]).sum()),
                switched=np.sum((chosen != base) & ok),
            )
            for v, n in enumerate((LARGE, SMALL)):
                d = cells.pop((*at, str(n)))
                pc = (ok & C[v]).sum()
                pl = (ok & L[v]).sum()
                test(
                    d,
                    **main,
                    pass_C=pc,
                    pass_L=pl,
                    gained=np.sum(ok & (gap[v] == 1)),
                    lost=np.sum(ok & (gap[v] == -1)),
                    rate_C=100 * pc / used,
                    rate_L=100 * pl / used,
                    loss_C=np.mean(lc[v, ok]),
                    loss_L=np.mean(ll[v, ok]),
                )
                check_estimate(d, ok, gap[v] * 100, "delta_pp", "mcse_pp")
                check_estimate(d, ok, cost[v], "delta_loss", "mcse_loss")

            def detail(mask):
                nf, ns = [int(k[mask].sum()) for k in gap]
                return dict(
                    net250=nf,
                    net200=ns,
                    change=ns - nf,
                    C_down=(mask & C[0] & ~C[1]).sum(),
                    C_up=(mask & ~C[0] & C[1]).sum(),
                    L_down=(mask & L[0] & ~L[1]).sum(),
                    L_up=(mask & ~L[0] & L[1]).sum(),
                )

            flow = detail(ok)
            d = changes.pop(at)
            test(d, **main, **flow)
            check_estimate(d, ok, (gap[1] - gap[0]) * 100, "delta_pp", "mcse_pp")
            check_estimate(d, ok, cost[1] - cost[0], "delta_loss", "mcse_loss")
            signs[task, str(grid), source, str(size), denom].append(
                (key[-1], flow["net250"], flow["net200"])
            )
            if h == 400:
                for i in np.unique(chosen[ok]):
                    for b in np.unique(base[ok & (chosen == i)]):
                        st = ok & (chosen == i) & (base == b)
                        entry = subs.pop((*at, MODELS[i], MODELS[b]))
                        test(
                            entry,
                            **main,
                            **detail(st),
                            n=st.sum(),
                            C250=C[0, st].sum(),
                            C200=C[1, st].sum(),
                            L250=L[0, st].sum(),
                            L200=L[1, st].sum(),
                            delta_loss250=cost[0, st].mean(),
                            delta_loss200=cost[1, st].mean(),
                        )
        for n, v in zip(("250000", "200000", "200000_minus_250000"), (0, 1, 2)):
            src = sources.pop((*key, n))
            test(src, S=SMALL, valid=cross.sum())
            for col0, m, point, se in [
                (-2, 100, "delta_pp", "mcse_pp"),
                (-1, 1, "delta_loss", "mcse_loss"),
            ]:
                parts = stats[2][col0] - stats[1][col0]
                diff = parts[v] if v < 2 else (parts[1] - parts[0])
                check_estimate(src, cross, m * diff, point, se)
    for key, r in signs.items():
        np1 = [c for c, a, b in r if a < 0 < b]
        pn1 = [c for c, a, b in r if a > 0 > b]
        test(
            limits.pop(key),
            limits=41,
            negative_to_positive=len(np1),
            positive_to_negative=len(pn1),
            zero_at_either_size=sum(a * b == 0 for _, a, b in r),
            same_nonzero_sign=sum(a * b > 0 for _, a, b in r),
            negative_to_positive_limits=" ".join(np1),
            positive_to_negative_limits=" ".join(pn1),
        )


def main():
    key = "task grid cap source S eligible"
    tables = (
        indexed("cells", key + " V"),
        indexed("changes", key),
        indexed("substitutions", key + " C L"),
        indexed("sources", "task grid cap V"),
        indexed("limits", "task grid source S eligible"),
    )
    print("Rows under review:", *[len(x) for x in tables], flush=True)
    assert tuple(len(tables[i]) for i in [0, 1, 3, 4]) == (3280, 1640, 492, 40)
    for row in read(BASE / "validation/size_cells.csv"):
        if row["direction"] != "both":
            continue
        point = tables[0][
            "higgs", row["grid"], "0.00400", "test", row["S"], row["eligible"], row["V"]
        ]
        for k, t in [
            ("valid", "valid"),
            ("passed", "pass_C"),
            ("baseline", "pass_L"),
            ("delta_pp", "delta_pp"),
            ("delta_loss", "delta_loss"),
            ("mcse_pp", "mcse_pp"),
        ]:
            test(point, **{t: float(row[k])})
    for task in ["higgs", "airlines"]:
        inputs, ev = designs(task)
        for grid in (15, 20):
            inspect(task, grid, inputs, ev, tables)
            print(
                "PASS",
                task,
                grid,
                "bins, all 41 limits and all denominators",
                flush=True,
            )
    assert not any(tables)
    print(
        "PASS",
        VERIFIED,
        "fields including the original HIGGS comparisons and permutation-level Monte Carlo errors.",
    )


if __name__ == "__main__":
    main()

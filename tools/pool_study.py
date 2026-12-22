"""Summarize post hoc size contrasts using fixed outputs and paired test rows.

See POOL_PROTOCOL.md. No model fitting or sampling. Only NumPy is required.
"""

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/pools"
PLAN = "ae409ff2573f9be6a7d227154e3f625ec4d17c6872c199cfb5150490d8fb3aa0"
SPEC = json.loads((ROOT / "results/holdout/design.json").read_bytes())
MODELS = [r.split("/")[0] for r in SPEC["candidates"][:7]]
DRAWS = 5000
FULL, LOW = 250000, 200000
LIMITS = range(380, 421)


def write(name, table):
    def fmt(x):
        if isinstance(x, (float, np.floating)):
            assert np.isfinite(x)
            return f"{x:.12f}"
        return x

    with (OUT / (name + ".csv")).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]), lineterminator="\n")
        writer.writeheader()
        for row in table:
            assert row.keys() == table[0].keys()
            writer.writerow({k: fmt(v) for k, v in row.items()})
    print(name, len(table), flush=True)


def read_task(task):
    test = np.load(
        ROOT / "results/validation/nested_scores.npy"
        if task == "higgs"
        else OUT / "airlines_eval.npy",
        allow_pickle=False,
    )
    subset = np.load(OUT / f"{task}_select.npy", allow_pickle=False)
    assert test.shape == (2, DRAWS, 2, 3, 7, 3) and subset.shape == (DRAWS, 3, 7, 3)
    assert np.isfinite(test).all() and np.isfinite(subset).all()
    # Independently verified full scores from the original calibration partition.
    with (ROOT / "results/holdout/raw_partition_scores.csv").open(
        encoding="utf-8"
    ) as f:
        full = {
            (int(r["seed"]), r["classifier"]): [
                float(r[k]) for k in ["loss", "ece15", "ece20"]
            ]
            for r in csv.DictReader(f)
            if r["task"] == task and r["side"] == "selection"
        }
    assert len(full) == 21
    full = np.array([[full[s, m] for m in MODELS] for s in SPEC["seeds"]])
    v = test.mean(3).round(12)
    s = {("test", FULL): v[0, :, ::-1], ("test", LOW): v[1, :, ::-1]}
    for n, val in [
        (LOW, subset.mean(1).round(12)[:, None]),
        (FULL, full.mean(0).round(12)),
    ]:
        s["cal", n] = np.broadcast_to(val, v[0].shape)
    return s, v


def pick(x, k, c):
    eligible = x[..., k] <= c
    a = np.argmin(np.where(eligible, x[..., 0], np.inf), axis=-1)
    b = np.argmin(x[..., 0], axis=-1)
    return np.where(eligible.any(axis=-1), a, -1), b


def score(picks, v, k, c):
    a, b = picks

    def at(i, ix):
        return np.take_along_axis(
            v[..., ix], np.broadcast_to(i.clip(min=0), v.shape[:-2])[..., None], -1
        )[..., 0]

    C = at(a, k) <= c
    L = at(b, k) <= c
    return dict(
        C=C, L=L, LC=at(a, 0), LL=at(b, 0), diff=C.astype(np.int8) - L.astype(np.int8)
    )


def ratio(x, valid):
    """First axis is the permutation. Two directions stay in the same unit."""
    n = valid.sum(1)
    sums = np.where(valid, x, 0.0).sum(1)
    assert n.sum() > 0
    mean = sums.sum() / n.sum()
    return float(mean), float(
        (sums - mean * n).std(ddof=1) / np.sqrt(len(n)) / n.mean()
    )


def stats(o, idx, valid):
    C, L = o["C"][idx], o["L"][idx]
    pp, se = ratio(o["diff"][idx].astype(float) * 100, valid)
    dl, le = ratio(o["LC"][idx] - o["LL"][idx], valid)
    return dict(
        pass_C=int(C[valid].sum()),
        pass_L=int(L[valid].sum()),
        gained=int((C & ~L & valid).sum()),
        lost=int((~C & L & valid).sum()),
        rate_C=100 * C[valid].mean(),
        rate_L=100 * L[valid].mean(),
        delta_pp=pp,
        mcse_pp=se,
        loss_C=o["LC"][idx][valid].mean(),
        loss_L=o["LL"][idx][valid].mean(),
        delta_loss=dl,
        mcse_loss=le,
    )


def flow(o, mask):
    res = {}
    for key in ("C", "L"):
        big, small = o[key]
        res[key + "_down"] = int((mask & big & ~small).sum())
        res[key + "_up"] = int((mask & ~big & small).sum())
    a, b = (int(d[mask].sum()) for d in o["diff"])
    net = b - a
    assert net == res["C_up"] - res["C_down"] - res["L_up"] + res["L_down"]
    return dict(net250=a, net200=b, change=net, **res)


def programs(sel, fixed):
    valid = {i: x[0] >= 0 for i, x in sel.items()}
    for (source, n), mask in valid.items():
        yield source, n, "own", mask
        if source == "test":
            yield source, n, "common", valid["test", FULL] & valid["test", LOW]
            yield source, n, "window", fixed
        if n == LOW:
            yield source, n, "cross", valid["test", LOW] & valid["cal", LOW]


def main():
    assert hashlib.sha256((ROOT / "POOL_PROTOCOL.md").read_bytes()).hexdigest() == PLAN
    summary, changes, substitutions, sources = [], [], [], []
    groups = defaultdict(list)
    for task in ("higgs", "airlines"):
        seldata, v = read_task(task)
        for grid, k in ((15, 1), (20, 2)):
            # Additional check after inspecting the original signs. Fix the same
            # eligible set over every cap and both test-side selection sizes.
            fixed = np.logical_and.reduce(
                [
                    (seldata["test", n][..., k] <= min(LIMITS) / 100000).any(-1)
                    for n in (FULL, LOW)
                ]
            )
            for h in LIMITS:
                c = h / 100000
                key = {"task": task, "grid": grid, "cap": f"{c:.5f}"}
                picks = {j: pick(x, k, c) for j, x in seldata.items()}
                scores = {j: score(p, v, k, c) for j, p in picks.items()}
                for source, n, match, mask in programs(picks, fixed):
                    a, b = picks[source, n]
                    o = scores[source, n]
                    assert not np.any(mask & (a < 0))
                    if source == "cal":
                        assert (a[:, 0] == a[:, 1]).all() and (b[:, 0] == b[:, 1]).all()
                    base = dict(
                        **key,
                        source=source,
                        S=n,
                        eligible=match,
                        units=DRAWS,
                        attempted=mask.size,
                        valid=int(mask.sum()),
                        no_choice=int((a < 0).sum()),
                        switched=int((mask & (a != b)).sum()),
                    )
                    if not np.any(mask):
                        raise ValueError(
                            f"No common comparison at {key} for {source}, {n}, {match}"
                        )
                    for j, sz in enumerate([FULL, LOW]):
                        summary.append(dict(**base, V=sz, **stats(o, j, mask)))
                    f = flow(o, mask)
                    pp, se = ratio((o["diff"][1] - o["diff"][0]) * 100.0, mask)
                    dl, le = ratio(
                        (o["LC"][1] - o["LL"][1]) - (o["LC"][0] - o["LL"][0]), mask
                    )
                    changes.append(
                        dict(
                            **base,
                            **f,
                            delta_pp=pp,
                            mcse_pp=se,
                            delta_loss=dl,
                            mcse_loss=le,
                        )
                    )
                    groups[task, grid, source, n, match].append(
                        (h, f["net250"], f["net200"])
                    )
                    if h == 400:
                        # Include identical choices. All units enter the unconditional net.
                        for pair in np.unique((a * 7 + b)[mask]):
                            ca, cb = divmod(int(pair), 7)
                            use = mask & (a == ca) & (b == cb)
                            details = flow(o, use)
                            passed = [
                                int(t[use].sum())
                                for code in ("C", "L")
                                for t in o[code]
                            ]
                            loss = [
                                (o["LC"][t] - o["LL"][t])[use].mean() for t in (0, 1)
                            ]
                            substitutions.append(
                                dict(
                                    **base,
                                    C=MODELS[ca],
                                    L=MODELS[cb],
                                    n=int(use.sum()),
                                    C250=passed[0],
                                    C200=passed[1],
                                    L250=passed[2],
                                    L200=passed[3],
                                    **details,
                                    delta_loss250=loss[0],
                                    delta_loss200=loss[1],
                                )
                            )
                # Same S size and evaluation rows, different sources for selection.
                shared = (picks["test", LOW][0] >= 0) & (picks["cal", LOW][0] >= 0)
                left, right = scores["test", LOW], scores["cal", LOW]
                vdiff = right["diff"] - left["diff"]
                ldiff = (right["LC"] - right["LL"]) - (left["LC"] - left["LL"])
                for j, name in enumerate(("250000", "200000", "200000_minus_250000")):

                    def part(x):
                        return x[j] if j < 2 else x[1] - x[0]

                    contrast, se = ratio(part(vdiff) * 100.0, shared)
                    dl, le = ratio(part(ldiff), shared)
                    sources.append(
                        dict(
                            **key,
                            S=LOW,
                            V=name,
                            valid=int(shared.sum()),
                            delta_pp=contrast,
                            mcse_pp=se,
                            delta_loss=dl,
                            mcse_loss=le,
                        )
                    )
    scan = []
    for (task, k, source, n, match), values in groups.items():
        assert len(values) == 41

        def limits(test):
            hits = [f"{h / 1e5:.5f}" for h, a, b in values if test(a, b)]
            return len(hits), " ".join(hits)

        forward, fn = limits(lambda a, b: a < 0 < b)
        reverse, rn = limits(lambda a, b: b < 0 < a)
        equal, _ = limits(lambda a, b: a == 0 or b == 0)
        scan.append(
            dict(
                task=task,
                grid=k,
                source=source,
                S=n,
                eligible=match,
                limits=len(values),
                negative_to_positive=forward,
                positive_to_negative=reverse,
                zero_at_either_size=equal,
                same_nonzero_sign=len(values) - forward - reverse - equal,
                negative_to_positive_limits=fn,
                positive_to_negative_limits=rn,
            )
        )
    write("cells", summary)
    write("changes", changes)
    write("substitutions", substitutions)
    write("sources", sources)
    write("limits", scan)


if __name__ == "__main__":
    main()

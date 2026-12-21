"""Independent sort-first check of all repeated selection and evaluation decisions."""

from pathlib import Path
import csv
import json
import hashlib
import numpy as np
from collections import Counter

top = Path(__file__).resolve().parents[1]
out = top / "results/holdout"
design = json.loads((out / "design.json").read_bytes())
assert (
    hashlib.sha256((top / "HOLDOUT_PROTOCOL.md").read_bytes()).hexdigest()
    == design["protocol_sha256"]
    == "5610b50982e108bf315047c59a36693ccf2c5a13d506ab31ae999a1b498f9ea8"
)
assert design["candidates"] == [
    f"{m}/{p}"
    for p in ["raw", "temperature", "isotonic"]
    for m in "XGBoost LightGBM CatBoost TabularMLP TabularResNet PLRResNet GPR-Net".split()
]


def csvread(name):
    with (out / (name + ".csv")).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def getkey(d):
    return (
        d["task"],
        d["design"],
        int(d.get("bins", 0)),
        int(d.get("candidates", 0)),
        round(1e5 * float(d.get("cap", "0.004"))),
    )


def index(name):
    rows = csvread(name)
    f = {getkey(d): d for d in rows}
    assert len(f) == len(rows)
    return f


def ck(d, **spec):
    for k, v in spec.items():
        if (
            d[k] == ""
            if v is None
            else (
                str(v) == d[k] if isinstance(v, str) else abs(float(d[k]) - v) < 6e-13
            )
        ):
            continue
        raise AssertionError((getkey(d), k, d[k], v))


def mean(v):
    return np.average(v) if len(v) else None


names = np.asarray(design["candidates"] + ["none"])
rows = {(getkey(x), int(x["split"]) - 1): x for x in csvread("selections")}
pol = index("policies")
per = index("per_fit_checks")
caps = index("limits")
first = index("first_split")
pairs = index("grid_comparisons")
expand = index("candidate_sets")
counts = {(getkey(d), d["chosen"]): d for d in csvread("choice_counts")}
assert (
    len(rows) == 24000
    and len(caps) == 328
    and len(pol) == len(per) == 24
    and len(counts) == 51
)


def checkpair(r, f, b, grids):
    m = np.where((f >= 0) & (b >= 0))[0]
    x, y = f[m], b[m]
    a, c = E[m, x], E[m, y]
    dx = a[:, 0] - c[:, 0]
    ck(
        r,
        paired=len(m),
        changed=sum(x != y),
        classifier_changes=sum(x % 7 != y % 7),
        first_loss=mean(a[:, 0]),
        second_loss=mean(c[:, 0]),
        delta_loss=mean(dx),
        delta_loss_on_changes=mean(dx[x != y]),
    )
    for k in grids:
        u, v = a[:, k], c[:, k]
        p, q = u <= cap, v <= cap
        ok = p & q
        pre = ("grid%d_" % (10 + k * 5)) if len(grids) > 1 else "eval_"
        val = dict(
            both_pass=sum(ok),
            first_only=sum(p) - sum(ok),
            second_only=sum(q) - sum(ok),
            neither=len(m) + sum(ok) - sum(p) - sum(q),
            first_ece=mean(u),
            second_ece=mean(v),
            pass_diff=mean(p) - mean(q),
        )
        ck(r, **{pre + k: v for k, v in val.items()})


i = np.arange(1000)
tot = 0
for task in ["airlines", "higgs"]:
    all_scores = np.load(out / (task + "_scores.npy"), allow_pickle=False)
    assert all_scores.shape == (2, 1000, 2, 3, 21, 3)
    assert np.ptp(all_scores[0, ..., 0].mean(axis=1), axis=0).max() < 1e-12
    for role, z, r in [("halves", 0, 0), ("A_to_B", 1, 0), ("B_to_A", 1, 1)]:
        s, e = all_scores[z, :, r], all_scores[z, :, 1 - r]
        S, E = [np.round((x[:, 0] + x[:, 1] + x[:, 2]) / 3, 12) for x in (s, e)]
        library = {}
        for n in [7, 21]:
            ranking = np.argsort(S[:, :n, 0], axis=1, kind="stable")
            base = ranking[:, 0]
            unrestricted = E[i, base]
            for g in [15, 20]:
                j = (g - 10) // 5
                ordered = np.take_along_axis(S[:, :n, j], ranking, axis=1)
                for h in [400] if z else range(380, 421):
                    cap = h / 1e5
                    key = task, role, g, n, h
                    have = ordered <= cap
                    a = np.argmax(have, axis=1)
                    w = ranking[i, a]
                    w[~have.any(axis=1)] = -1
                    library[g, n, h] = w
                    idx = np.flatnonzero(w != -1)
                    t, b = w[idx], base[idx]
                    x, y = E[idx, t], E[idx, b]
                    P, Q = x[:, j] <= cap, y[:, j] <= cap
                    Phat = unrestricted[:, j] <= cap
                    C, D = t != b, t % 7 != b % 7
                    N = len(idx)
                    loss = x[:, 0] - y[:, 0]
                    sel = S[idx, t, 0] - S[idx, b, 0]
                    d = pol.pop(key) if h == 400 else caps.pop(key)
                    if h == 400 and z == 0:
                        assert caps.pop(key) == d
                    ck(
                        d,
                        rows_per_side=250000 - 50000 * z,
                        attempts=1000,
                        selected=N,
                        none=1000 - N,
                        passed=sum(P),
                        failed=N - sum(P),
                        pass_given_selected=mean(P),
                        pass_per_attempt=sum(P) / 1000,
                        selection_loss=mean(S[idx, t, 0]),
                        evaluation_loss=mean(x[:, 0]),
                        selection_ece=mean(S[idx, t, j]),
                        evaluation_ece=mean(x[:, j]),
                        loss_only_pass_all=sum(Phat),
                        loss_only_loss_all=mean(unrestricted[:, 0]),
                        loss_only_ece_all=mean(unrestricted[:, j]),
                        loss_only_pass_matched=sum(Q),
                        loss_only_loss_matched=mean(y[:, 0]),
                        loss_only_ece_matched=mean(y[:, j]),
                        changed=sum(C),
                        classifier_changes=sum(D),
                        map_only=sum(C) - sum(D),
                        rescued=sum(P & ~Q),
                        lost=sum(Q & ~P),
                        both_pass=sum(Q & P),
                        both_fail=sum(~P & ~Q),
                        delta_pass=mean(P) - mean(Q),
                        delta_loss=mean(loss),
                        delta_loss_on_changes=mean(loss[C]),
                        selection_delta_loss=mean(sel),
                        selection_delta_loss_on_changes=mean(sel[C]),
                    )
                    tot += len(i)
                    if h != 400:
                        continue
                    individual = e[idx, :, t, j].round(12) <= cap
                    ck(
                        per.pop(key),
                        selected=N,
                        passed_mean=sum(P),
                        all_three=sum(individual.all(axis=1)),
                        **{
                            f"seed{sd}": sum(individual[:, k])
                            for k, sd in enumerate([42, 102, 202])
                        },
                    )
                    for number, amount in Counter(w).items():
                        sub = np.where(w == number)[0]
                        ok = number != -1
                        ck(
                            counts.pop((key, names[number])),
                            count=amount,
                            loss=mean(E[sub, number, 0]) if ok else None,
                            ece=mean(E[sub, number, j]) if ok else None,
                            passed=sum(E[sub, number, j] <= cap) if ok else None,
                        )
                    for z0 in range(1000):
                        rec = rows.pop((key, z0))
                        if z == 0 and z0 == 0:
                            assert first.pop(key) == rec
                        chosen = w[z0]
                        cmp = base[z0]
                        ck(
                            rec,
                            chosen=names[chosen],
                            loss_only=names[cmp],
                            pass_eval=int(E[z0, chosen, j] <= cap)
                            if chosen != -1
                            else None,
                            pass_loss_only=int(Phat[z0]),
                        )
                        for p, source, ix in [
                            ("s", S, chosen),
                            ("e", E, chosen),
                            ("s_base", S, cmp),
                            ("e_base", E, cmp),
                        ]:
                            for k, metric in enumerate(["loss", "ece15", "ece20"]):
                                ck(
                                    rec,
                                    **{
                                        p + "_" + metric: source[z0, ix, k]
                                        if ix != -1
                                        else None
                                    },
                                )
        for h in [400] if z else range(380, 421):
            cap = h / 1e5
            for n in [7, 21]:
                checkpair(
                    pairs.pop((task, role, 0, n, h)),
                    library[20, n, h],
                    library[15, n, h],
                    [1, 2],
                )
            for g in [15, 20]:
                checkpair(
                    expand.pop((task, role, g, 0, h)),
                    library[g, 21, h],
                    library[g, 7, h],
                    [(g - 10) // 5],
                )
        print(
            "PASS",
            task,
            role,
            "independent sort-first selection, loss-only comparator, rates, cross-scoring and complete split identities.",
            flush=True,
        )
assert not any([pol, per, caps, rows, first, pairs, expand, counts])
assert tot == 344000
print(
    "PASS 344,000 decisions, 24,000 complete split records, all eight CSV files, all cap and matched comparisons."
)

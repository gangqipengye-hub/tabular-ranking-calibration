"""What changes when the ECE grid, candidate set or calibration fit changes?

From the archive root run python -B tools/decision_costs.py. Requires only
NumPy and the released score arrays. All draws are aligned within a task.
0 is the observed sample. Draws 1..1000 reuse the same three trained fits.
"""
from pathlib import Path
import csv

import numpy as np

from choice_stability import (CAP, MAPS, MODELS, N, SEEDS, ROOT, choice, front,
                              kept, name, read, read_scores)

OUT = ROOT / "results/selection_costs"
OBSERVED = {(r["dataset"], int(r["seed"]), r["model"], r["mode"]):
            [float(r["logloss"]), float(r["ece15"])]
            for r in read("evidence/BINARY_V1/scores.csv")}
RES = MODELS.index("TabularResNet")
TEMP = RES + N
DRAWS = np.arange(1, 1001)


def save(file, rows):
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT / (file+".csv")).open("w", newline="", encoding="utf8") as fp:
        w = csv.DictWriter(fp, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(file, len(rows), "records")


def scores(task, bins, refit):
    """Axes: draw, seed, candidate, (log loss, binned ECE)."""
    maps = list(read_scores(task, OBSERVED))
    assert tuple(k for k, _ in maps) == MAPS
    a = np.concatenate([v for _, v in maps], axis=2).transpose(1, 0, 2, 3)
    if refit:
        for j, seed in enumerate(SEEDS):
            for i, model in enumerate(MODELS):
                folder = ROOT / f"results/{task}/{seed}"
                for block, suffix in [(1, "refit"), (2, "iso_scipy")]:
                    file = folder / f"{model}_{suffix}.npy"
                    a[1:, j, i+block*N] = np.load(file, allow_pickle=False)[:, :2]
    if bins == 20:
        assert task == "higgs"
        key = "higgs_refit_ece20" if refit else "higgs_ece20"
        a[..., 1] = np.load(ROOT / f"results/choices/{key}.npy", allow_pickle=False)
    else:
        assert bins == 15
    assert a.shape == (1001, 3, 21, 2) and np.isfinite(a).all()
    return a


def percentiles(values, label):
    return {label+"_"+q: np.round(x, 12) for q, x in
            zip(("p25","median","p75"), np.percentile(values, (25, 50, 75)))}


def raw_costs(bins, scores, outputs):
    """Cost relative to the original choice on the very same resampled rows."""
    fit = scores[:, :, :N]
    avg = fit.mean(1).round(12)
    f = front(avg)
    move = np.any(f[1:] != f[0], axis=-1)
    chosen = choice(avg, CAP)
    original = chosen[0]
    assert original == RES and (chosen >= 0).all()
    # A switch occurs exactly when the loss leader misses the limit here.
    assert np.all(avg[..., 0].argmin(1) == original)
    switch = chosen[1:] != original
    assert np.array_equal(switch, avg[1:, original, 1] > CAP)
    assert np.all(f[np.arange(len(f)), chosen])
    screened = (kept(fit.round(12)) & kept(avg))[1:]
    base = avg[1:, original]
    after = avg[DRAWS, chosen[1:]]
    loss = after[:, 0] - base[:, 0]
    drop = base[:, 1] - after[:, 1]
    assert (loss[switch] > 0).all() and (drop[switch] > 0).all()
    check = [r for r in read("results/choices/draws.csv") if int(r["bins"]) == bins]
    assert [name(i) for i in chosen] == [r["raw_choice"] for r in check]
    for i in np.flatnonzero(switch):
        outputs["switches"].append(dict(
            bins=bins, draw=i+1, choice=name(chosen[i+1]), front_changed=int(move[i]),
            leaders_retained=int(screened[i]), base_loss=base[i, 0], base_ece=base[i, 1],
            selected_loss=after[i, 0], selected_ece=after[i, 1],
            loss_increase=np.round(loss[i],12), ece_decrease=np.round(drop[i],12)))
    for screen, ok in [("all", np.ones(1000, dtype=bool)), ("leaders_retained", screened)]:
        for event, mask in [("all", ok), ("unchanged", ok & ~move), ("changed", ok & move)]:
            idx = mask & switch
            assert idx.any()
            outputs["frontier_costs"].append(dict(
                bins=bins, screen=screen, frontier=event, draws=mask.sum(),
                kept=(mask & ~switch).sum(), switched=idx.sum(),
                **{m: (chosen[1:][idx] == MODELS.index(m)).sum()
                   for m in ("PLRResNet", "TabularMLP", "GPR-Net")},
                **percentiles(loss[idx], "loss_increase"),
                **percentiles(drop[idx], "ece_decrease")))
    return chosen


def shift(bins, a, outputs):
    for i in (RES, TEMP):
        e = a[:, :, i, 1].mean(1)
        slack = CAP-e[0]
        diff = e[1:].mean()-e[0]
        outputs["ece_shift"].append(dict(
            bins=bins, candidate=name(i), original=round(e[0],12),
            bootstrap_mean=round(e[1:].mean(),12), mean_shift=round(diff,12),
            initial_slack=round(slack,12), shift_over_slack=round(diff/slack,9),
            maximum=round(e[1:].max(),12), violations=(e[1:].round(12)>CAP).sum()))


def compare(task, bins, refit, a, size, outputs):
    """Distinguish a change in calibration alone from replacing the classifier."""
    v = a[:, :, :size]
    x = v.mean(1).round(12)
    seed = choice(v.round(12), CAP)
    w = choice(x, CAP)
    assert (w >= 0).all() and (seed >= 0).all()
    ch = w[1:] != w[0]
    diff = w[1:] % N != w[0] % N
    seed_diff = seed[1:] != seed[0]
    cal = "refit" if refit else "fixed"
    key = dict(task=task, bins=bins, calibration=cal, candidates=size)
    loss_leader = x[..., 0].argmin(-1)
    lead = x[np.arange(len(w)), loss_leader]
    outputs["policies"].append(dict(
        **key, original=name(w[0]), same_pipeline=(~ch).sum(),
        changed_map_only=(ch & ~diff).sum(), changed_classifier=diff.sum(),
        changes_at_any_seed=seed_diff.any(1).sum(),
        **{"changed_"+str(s): v.sum() for s,v in zip(SEEDS,seed_diff.T)},
        unconstrained_winner_ineligible=(lead[1:,1]>CAP).sum(),
        raw_loss_minus_temp_on_original=round(x[0,w[0]%N,0]-x[0,w[0]%N+N,0],12)
        if size > N else ""))
    for i in DRAWS:
        outputs["choices"].append(dict(
            **key, draw=i, chosen=name(w[i]), loss=x[i,w[i],0], ece=x[i,w[i],1],
            unconstrained=name(loss_leader[i]), unconstrained_ece=lead[i,1],
            **{"choice_"+str(s): name(k) for s,k in zip(SEEDS,seed[i])}))
    if task == "higgs" and bins == 20 and refit:
        for d in np.flatnonzero(ch)+1:
            for rank,j in enumerate(x[d,:,0].argsort(), 1):
                outputs["refit_exceptions"].append(dict(
                    draw=d, rank_loss=rank, candidate=name(j), loss=x[d,j,0],
                    mean_ece=x[d,j,1], eligible=int(x[d,j,1]<=CAP), selected=int(w[d]==j)))
    return x, w

def selection_intervals(z):
    """Each candidate wins on [its ECE, best ECE at strictly lower loss)."""
    # In each row sorted by increasing loss, a new running minimum of ECE
    # starts an interval. Sorting back restores the original candidate order.
    assert (np.diff(np.sort(z[...,0],axis=1),axis=1)>0).all()
    order = z[...,0].argsort(axis=1)
    lo = z[...,1]
    e = np.take_along_axis(lo, order, axis=1)
    right = np.full_like(e, np.inf)
    right[:,1:] = np.minimum.accumulate(e[:,:-1],axis=1)
    hi = np.take_along_axis(right, order.argsort(axis=1), axis=1)
    assert np.array_equal(lo < hi, front(z))
    return lo, hi


def verify_intervals(groups, outputs):
    records = outputs["intervals"]
    for (g, k, size), z in groups.items():
        lo, hi = selection_intervals(z)
        for j in range(380,421):
            cap = j/100000
            cover = (lo<=cap) & (cap<hi)
            direct = choice(z,cap)
            assert np.array_equal(cover.sum(axis=1),direct>=0)
            assert np.array_equal(np.where(cover.any(axis=1),cover.argmax(axis=1),-1),direct)
        for d, i in zip(*np.where(lo<hi)):
            records.append(dict(bins=g, calibration=k, candidates=size, draw=d,
                                candidate=name(i), loss=z[d,i,0], lower_inclusive=lo[d,i],
                                upper_exclusive=hi[d,i], chosen_at_004=int(lo[d,i]<=CAP<hi[d,i])))

def grid_pair(choices, outputs):
    a,b = choices
    assert a[0] == b[0] == RES
    for i in DRAWS:
        outputs["paired_choices"].append(dict(
            draw=i, choice15=name(a[i]), choice20=name(b[i]), changed15=int(a[i]!=a[0]),
            changed20=int(b[i]!=b[0]), different_choices=int(a[i]!=b[i])))
    for x in (0,1):
        for y in (0,1):
            idx = ((a[1:] != a[0]) == x) & ((b[1:] != b[0]) == y)
            outputs["bin_agreement"].append(dict(changed15=x,changed20=y,draws=idx.sum(),
                different_choices=(idx & (a[1:]!=b[1:])).sum(),
                identical_choices=(idx & (a[1:]==b[1:])).sum()))


def limits(groups, outputs):
    """Count an empty feasible set separately, never as a classifier switch."""
    for j in range(380,421):
        cap = j / 100000
        for k, size in (("fixed",N), ("fixed",3*N), ("refit",3*N)):
            vals = {}
            for g in (15,20):
                z = groups[g,k,size]
                w = choice(z, cap)
                vals[g] = w
                assert w[0] == (RES if size == N else TEMP)
            a,b = vals[15][1:],vals[20][1:]
            valid = (a>=0) & (b>=0)
            for g in (15,20):
                u=vals[g]
                ok = u[1:]>=0
                switch = ok & (u[1:]!=u[0])
                family = ok & (u[1:]%N != u[0]%N)
                outputs["limits"].append(dict(
                    cap=f"{cap:.5f}", bins=g, candidates=size, calibration=k,
                    original=name(u[0]), other_pipeline=switch.sum(),
                    other_classifier=family.sum(), infeasible=(~ok).sum(),
                    paired_feasible=valid.sum(), paired_different=(valid & (a!=b)).sum()))


def main():
    keys = ("paired_choices","bin_agreement","switches","frontier_costs","ece_shift",
            "policies","choices","refit_exceptions","limits","intervals")
    out = {k: [] for k in keys}
    groups = {}
    raw = []
    for task, g in (("higgs",15),("higgs",20),("airlines",15)):
        fixed = scores(task,g,False)
        again = scores(task,g,True)
        assert np.array_equal(fixed[0],again[0])
        assert np.array_equal(fixed[:,:,:N],again[:,:,:N])
        if task == "higgs":
            shift(g,fixed,out)
            raw.append(raw_costs(g,fixed,out))
        for refit, a, size in ((False,fixed,N),(False,fixed,3*N),(True,again,3*N)):
            z, w = compare(task,g,refit,a,size,out)
            if task=="higgs":
                groups[g,"refit" if refit else "fixed",size]=z
                if size==N:
                    assert np.array_equal(w,raw[-1])
                if not refit and size==3*N:
                    assert np.all(w == TEMP)
    grid_pair(raw,out)
    limits(groups,out)
    verify_intervals(groups,out)
    assert sum(x["different_choices"] for x in out["bin_agreement"])==265
    for key, rows in out.items():
        save(key,rows)


if __name__ == "__main__":
    main()

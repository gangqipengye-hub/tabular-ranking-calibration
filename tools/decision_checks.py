"""Post hoc decision checks from shared test draws and fixed calibration maps.

Run python -B tools/decision_checks.py after selection_geometry.py. Requires
only NumPy and the published scores and tables. Row 0 denotes the observation.
Both metrics are minimized. We round to 12 decimal places *after* averaging
when the unit of comparison is the mean over the three training seeds.
"""

import csv
from collections import defaultdict
from fractions import Fraction
from itertools import combinations

import numpy as np

from selection_geometry import MODELS, ROOT, SEEDS, read_scores

OUT = ROOT / "results/decisions"
MLP = MODELS.index("TabularMLP")
RES = MODELS.index("TabularResNet")
CAP = 0.004  # Illustrative only, chosen after inspecting the 20-bin example.


def read(path):
    with (ROOT / path).open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


def save(name, rows):
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT / (name + ".csv")).open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(name, len(rows), "rows")


def names(labels, mask):
    return "|".join(labels[i] for i in np.flatnonzero(mask))


def frontier(v):
    """Check direct dominance against prefix minima in increasing loss order."""
    assert np.isfinite(v).all() and (np.diff(np.sort(v, axis=-2), axis=-2) > 0).all()
    front = ~(v[..., None, :, :] < v[..., :, None, :]).all(-1).any(-1)
    order = v[..., 0].argsort(-1)
    e = np.take_along_axis(v[..., 1], order, -1)
    assert np.array_equal(np.take_along_axis(front, order, -1), np.minimum.accumulate(e, -1) == e)
    return front


def retain(v):
    # v[fit, draw, candidate, metric]. Require both leaders in every fit.
    best = v.argmin(axis=-2)
    return (best[:, 1:] == best[:, :1]).all(axis=(0, 2))


def support(v):
    """Intersect (E_i - E_j) * lambda <= L_j - L_i for each candidate i.

    The interval is restricted to lambda > 0. Ties for the minimum count.
    A lower endpoint above the upper endpoint indicates infeasibility.
    """
    loss, ece = v[..., 0], v[..., 1]
    dl = loss[..., None, :] - loss[..., :, None]
    de = ece[..., :, None] - ece[..., None, :]
    ratio = np.divide(dl, de, out=np.zeros_like(dl), where=de != 0)
    lo = np.maximum(0, np.where(de < 0, ratio, -np.inf).max(-1))
    hi = np.where(de > 0, ratio, np.inf).min(-1)
    feasible = (hi > 0) & (hi >= lo) & ~((de == 0) & (dl < 0)).any(-1)
    return feasible, lo, hi


def envelope(v):
    """Independent check using exact intersections on the 12-decimal grid."""
    lines = np.rint(v * 10**12).astype(np.int64).tolist()
    points = {Fraction(0)}
    for (a, b), (c, d) in combinations(lines, 2):
        if b != d:
            w = Fraction(c - a, b - d)
            if w > 0:
                points.add(w)
    cuts = sorted(points)
    # Test the breakpoints, each open interval and the final ray.
    weights = cuts[1:] + [(u + w) / 2 for u, w in zip(cuts, cuts[1:])] + [cuts[-1] + 1]
    found = set()
    for w in weights:
        values = [a * w.denominator + b * w.numerator for a, b in lines]
        best = min(values)
        found.update(i for i, value in enumerate(values) if value == best)
    return [i in found for i in range(len(lines))]


def seed_screens(raw, common):
    ref = {
        r["seeds"]: r
        for r in read("results/robustness/seed_subsets.csv")
        if int(r["width_bins"]) == 15
    }
    f = frontier(raw)
    changes = (f[:, 1:] != f[:, :1]).any(-1)
    table = []
    for i, seed in enumerate(SEEDS):
        own = retain(raw[i : i + 1])
        assert (own | ~common).all()
        assert own.sum() == int(ref[str(seed)]["eligible"])
        assert changes[i, own].sum() == int(ref[str(seed)]["any_change"])
        table.append(
            dict(
                seed=seed,
                own_eligible=own.sum(),
                own_changed=changes[i, own].sum(),
                common_eligible=common.sum(),
                common_changed=changes[i, common].sum(),
            )
        )
    save("higgs_seed_screens", table)


def raw_entries(full):
    """Use the same draw screen for seedwise and mean raw HIGGS comparisons."""
    n = len(MODELS)
    common = retain(full[:, :, :n].round(12))
    seed_screens(full[:, :, :n].round(12), common)
    draws = np.flatnonzero(common) + 1
    summary, details = [], []
    for rule, z in (("seedwise", full), ("mean", full.mean(0, keepdims=True))):
        z = z.round(12)
        raw = z[:, :, :n]
        f = frontier(raw)
        expanded = frontier(z)
        assert not f[:, 0, MLP].any()
        changed = (f[:, draws] != f[:, :1]).any(axis=(0, 2))
        entry = f[:, draws, MLP]
        ok, lo, hi = support(raw[:, draws])
        linear = ok[..., MLP] & entry
        temp_better = (z[:, draws, n : 2 * n] < raw[:, draws, MLP : MLP + 1]).all(-1)
        for i, j in zip(*np.nonzero(entry)):
            assert np.array_equal(ok[i, j], envelope(raw[i, draws[j]]))
            details.append(
                dict(
                    rule=rule,
                    draw=draws[j],
                    seed=SEEDS[i] if rule == "seedwise" else "",
                    linear_supported=int(linear[i, j]),
                    min_lambda=lo[i, j, MLP],
                    max_lambda=hi[i, j, MLP],
                    dominant_temperature_candidates=names(MODELS, temp_better[i, j]),
                )
            )
        # A new candidate set requires its own leader screen.
        screen = retain(z)
        diff = (expanded[:, 1:] != expanded[:, :1]).any(axis=(0, 2))
        summary.append(
            dict(
                rule=rule,
                common_raw_draws=len(draws),
                raw_front_changed=changed.sum(),
                raw_MLP_entry_draws=entry.any(0).sum(),
                raw_MLP_entry_cases=entry.sum(),
                raw_MLP_entry_supported_draws=linear.any(0).sum(),
                raw_MLP_entry_supported_cases=linear.sum(),
                raw_MLP_entry_also_on_21_front=(entry & expanded[:, draws, MLP]).any(0).sum(),
                raw_MLP_entry_dominated_by_temperature_candidate_cases=temp_better.any(-1)[
                    entry
                ].sum(),
                raw_MLP_entry_dominated_by_temperature_TabularResNet_cases=temp_better[..., RES][
                    entry
                ].sum(),
                retained_expanded_leaders=screen.sum(),
                changed_expanded_front=diff[screen].sum(),
            )
        )
    save("raw15_entry_diagnostics", details)
    save("raw15_summary", summary)


def twenty_bins():
    # The four columns cover the complete reported mean frontier for each row.
    # Dominated candidates cannot minimize loss under a feasible upper ECE cap.
    labels = ["TabularResNet", "PLRResNet", "TabularMLP", "GPR-Net"]
    rows = []
    for r in read("results/robustness/mean_only_20.csv"):
        draw = int(r["draw"])
        v = np.round([[float(r["mean_" + k + "_" + m]) for k in ("LL", "ECE")] for m in labels], 12)
        assert set(names(labels, frontier(v)).split("|")) == set(r["mean_front"].split("|"))
        ok, _, _ = support(v)
        assert np.array_equal(ok, envelope(v))
        _, plr, mlp, gpr = v
        if draw:
            assert plr[1] > mlp[1] > gpr[1]
        feasible = np.flatnonzero(v[:, 1] <= CAP)
        choice = labels[feasible[v[feasible, 0].argmin()]] if len(feasible) else "None"
        rows.append(
            dict(
                draw=draw,
                MLP_support_lower_bound_vs_PLR=(mlp[0] - plr[0]) / (plr[1] - mlp[1])
                if draw
                else "",
                MLP_support_upper_bound_vs_GPR=(gpr[0] - mlp[0]) / (mlp[1] - gpr[1])
                if draw
                else "",
                MLP_supported=int(ok[2]),
                MLP_minus_PLR_LL=mlp[0] - plr[0],
                PLR_minus_MLP_ECE=plr[1] - mlp[1],
                post_hoc_min_loss_under_ECE_cap_004=choice,
            )
        )
    save("mean_only20_linear_bounds", rows)


def pipelines(task, full, labels, summary, draws):
    """Remove calibration labels only AFTER constructing the joint frontier."""
    for seed, v in [*zip(SEEDS, full), ("mean", full.mean(0))]:
        v = v.round(12)
        best = v.argmin(1)
        ids = np.flatnonzero(retain(v[None])) + 1
        f = frontier(v)
        base = f.reshape(len(v), -1, len(MODELS)).any(1)
        changed = (f != f[0]).any(1)
        switch = (base != base[0]).any(1)
        assert not (switch & ~changed).any()
        summary.append(
            dict(
                task=task,
                seed=seed,
                loss=labels[best[0, 0]],
                ece=labels[best[0, 1]],
                f0=names(labels, f[0]),
                eligible=len(ids),
                changed=changed[ids].sum(),
                changed_classifier_set=switch[ids].sum(),
                calibration_only=(changed & ~switch)[ids].sum(),
                base0=names(MODELS, base[0]),
            )
        )
        if seed == "mean":
            for i in ids:
                draws.append(
                    dict(
                        task=task,
                        draw=i,
                        pipeline_change=int(changed[i]),
                        classifier_change=int(switch[i]),
                        entering=names(labels, f[i] & ~f[0]),
                        leaving=names(labels, f[0] & ~f[i]),
                        classifiers_entering=names(MODELS, base[i] & ~base[0]),
                        classifiers_leaving=names(MODELS, base[0] & ~base[i]),
                    )
                )


def midranks(values):
    """Ranks starting at one with the average rank for tied scores."""
    _, index, count = np.unique(values, return_inverse=True, return_counts=True)
    return (count.cumsum() - (count - 1) / 2)[index]


def pair_counts():
    fields = "dataset variant loss_pref ece_pref both_undominated_seeds obs_ece_min both_kept kept_on_front".split()
    cases = [
        {k: r[k] for k in fields}
        for r in read("results/selection/direction.csv")
        if not r["variant"].endswith("_refit")
    ]
    save("figure3a_cases", cases)
    groups = defaultdict(list)
    table = []
    for task in ["pooled", "airlines", "higgs"]:
        rows = [r for r in cases if task == "pooled" or r["dataset"] == task]
        groups.clear()
        for r in rows:
            groups[tuple(sorted((r["loss_pref"], r["ece_pref"])))].append(r)
        units = []
        for (a, b), group in sorted(groups.items()):
            units.append(
                dict(
                    model_a=a,
                    model_b=b,
                    cases=len(group),
                    frontier_cases=sum(
                        int(r["both_undominated_seeds"]) == len(SEEDS) for r in group
                    ),
                    members=" | ".join("/".join(r[k] for k in fields[:4]) for r in group),
                )
            )
        if task == "pooled":
            save("pair_units", units)
        x = midranks([float(r["obs_ece_min"]) for r in rows])
        y = midranks([int(r["both_kept"]) for r in rows])
        table.append(
            dict(
                dataset=task,
                cases=len(rows),
                unordered_pairs=len(groups),
                frontier_cases=sum(u["frontier_cases"] for u in units),
                frontier_pairs=sum(u["frontier_cases"] > 0 for u in units),
                spearman_ece_gap_vs_both_kept=round(float(np.corrcoef(x, y)[0, 1]), 12),
            )
        )
    save("pair_correlations", table)


def main():
    obs = {
        (r["dataset"], int(r["seed"]), r["model"], r["mode"]): [
            float(r[k]) for k in ("logloss", "ece15")
        ]
        for r in read("evidence/BINARY_V1/scores.csv")
    }
    summary, draws = [], []
    for task in ("airlines", "higgs"):
        maps = list(read_scores(task, obs))
        assert [m for m, _ in maps] == ["raw", "temperature", "isotonic"]
        labels = [model + "-" + mode for mode, _ in maps for model in MODELS]
        full = np.concatenate([v for _, v in maps], axis=2)
        pipelines(task, full, labels, summary, draws)
        if task == "higgs":
            raw_entries(full)
    save("pipelines_review", summary)
    save("pipelines_draws", draws)
    twenty_bins()
    pair_counts()


if __name__ == "__main__":
    main()

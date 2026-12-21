"""Summarize selection on S and evaluation on disjoint E, using archived scores.

Run python -B tools/holdout.py in the release root. No original rows needed.
All fields for loss, ECE and fractions use original units. Positive delta_loss
means the first policy has higher loss. Changes always compare within a split.
"""

from pathlib import Path
import hashlib
import csv
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "holdout"
CAP = 0.004
M = 1000
IDS = np.arange(M)
LABELS = [
    m + "/" + p
    for p in ("raw", "temperature", "isotonic")
    for m in (
        "XGBoost",
        "LightGBM",
        "CatBoost",
        "TabularMLP",
        "TabularResNet",
        "PLRResNet",
        "GPR-Net",
    )
]
GRIDS = {15: 1, 20: 2}
ROLES = (
    ("halves", 0, 0, 1, 250000),
    ("A_to_B", 1, 0, 1, 200000),
    ("B_to_A", 1, 1, 0, 200000),
)


def save(filename, rows):
    assert rows
    with (OUT / (filename + ".csv")).open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(filename, len(rows), flush=True)


def name(i):
    return LABELS[i] if i >= 0 else "none"


def fmt(x):
    return f"{x:.12f}"


def avg(values):
    return fmt(values.mean()) if values.size else ""


def rate(num, den):
    return fmt(num / den) if den else ""


def select(s, n, g, cap):
    # This function has no access to the evaluation arrays.
    loss = s[:, :n, 0]
    eligible = s[:, :n, GRIDS[g]] <= cap
    base = loss.argmin(axis=1)
    chosen = np.where(
        eligible.any(1), np.where(eligible, loss, np.inf).argmin(axis=1), -1
    )
    assert np.array_equal(chosen == base, eligible[IDS, base])
    return chosen, base


def pair(e, first, second, grid, cap):
    """Evaluation-only contrasts. Empty decisions excluded from pair denominators."""
    both = (first >= 0) & (second >= 0)
    idx = IDS[both]
    a = e[idx, first[both]]
    b = e[idx, second[both]]
    change = first[both] != second[both]
    loss = a[:, 0] - b[:, 0]
    r = dict(
        paired=len(idx),
        changed=int(change.sum()),
        classifier_changes=int(np.sum(first[both] % 7 != second[both] % 7)),
        first_loss=avg(a[:, 0]),
        second_loss=avg(b[:, 0]),
        delta_loss=avg(loss),
        delta_loss_on_changes=avg(loss[change]),
    )
    for k in grid:
        x, y = a[:, GRIDS[k]], b[:, GRIDS[k]]
        px, py = x <= cap, y <= cap
        r.update(
            {
                (f"grid{k}_" if len(grid) > 1 else "eval_") + key: v
                for key, v in dict(
                    both_pass=int((px & py).sum()),
                    first_only=int((px & ~py).sum()),
                    second_only=int((~px & py).sum()),
                    neither=int((~px & ~py).sum()),
                    first_ece=avg(x),
                    second_ece=avg(y),
                    pass_diff=rate(int(px.sum()) - int(py.sum()), len(idx)),
                ).items()
            }
        )
    return r


def report(s, e, n, g, c, w, b, meta, store=None):
    ok = w >= 0
    rows = IDS[ok]
    i = w[ok]
    L = len(i)
    k = GRIDS[g]
    s0, e0 = s[IDS, b], e[IDS, b]
    sw, ew = s[rows, i], e[rows, i]
    base_ok = e0[rows, k] <= c
    passes = ew[:, k] <= c
    changed = i != b[ok]
    new_model = i % 7 != b[ok] % 7
    rescued = passes & ~base_ok
    lost = (~passes) & base_ok
    assert (sw[:, k] <= c).all() and (sw[:, 0] >= s0[ok, 0]).all()
    assert np.all(~(rescued | lost) | changed)
    assert np.all(s0[~ok, k] > c)
    gain = ew[:, 0] - e0[rows, 0]
    count = int(passes.sum())
    assert count == base_ok.sum() + rescued.sum() - lost.sum()
    result = dict(
        **meta,
        bins=g,
        candidates=n,
        cap=f"{c:.5f}",
        attempts=M,
        selected=L,
        none=M - L,
        passed=count,
        failed=L - count,
        pass_given_selected=rate(count, L),
        pass_per_attempt=rate(count, M),
        selection_loss=avg(sw[:, 0]),
        evaluation_loss=avg(ew[:, 0]),
        selection_ece=avg(sw[:, k]),
        evaluation_ece=avg(ew[:, k]),
        loss_only_pass_all=int((e0[:, k] <= c).sum()),
        loss_only_loss_all=avg(e0[:, 0]),
        loss_only_ece_all=avg(e0[:, k]),
        loss_only_pass_matched=int(base_ok.sum()),
        loss_only_loss_matched=avg(e0[rows, 0]),
        loss_only_ece_matched=avg(e0[rows, k]),
        changed=int(changed.sum()),
        classifier_changes=int(new_model.sum()),
        map_only=int((changed & ~new_model).sum()),
        rescued=int(rescued.sum()),
        lost=int(lost.sum()),
        both_pass=int((passes & base_ok).sum()),
        both_fail=int((~passes & ~base_ok).sum()),
        delta_pass=rate(int(rescued.sum() - lost.sum()), L),
        delta_loss=avg(gain),
        delta_loss_on_changes=avg(gain[changed]),
        selection_delta_loss=avg(sw[:, 0] - s0[rows, 0]),
        selection_delta_loss_on_changes=avg((sw[:, 0] - s0[rows, 0])[changed]),
    )
    if store is not None:
        for j in IDS:
            f, z = w[j], b[j]
            present = f >= 0
            row = dict(
                **meta,
                bins=g,
                candidates=n,
                split=j + 1,
                chosen=name(f),
                loss_only=name(z),
                pass_eval=int(e[j, f, k] <= c) if present else "",
                pass_loss_only=int(e[j, z, k] <= c),
            )
            for label, arr, ix in [
                ("s", s, f),
                ("e", e, f),
                ("s_base", s, z),
                ("e_base", e, z),
            ]:
                for col, t in enumerate(["loss", "ece15", "ece20"]):
                    row[label + "_" + t] = fmt(arr[j, ix, col]) if ix >= 0 else ""
            store["selections"].append(row)
            if j == 0 and meta["design"] == "halves":
                store["first_split"].append(row)
        for ix in sorted(set(w.tolist())):
            group = IDS[w == ix]
            store["choice_counts"].append(
                dict(
                    **meta,
                    bins=g,
                    candidates=n,
                    chosen=name(ix),
                    count=len(group),
                    loss=avg(e[group, ix, 0]) if ix >= 0 else "",
                    ece=avg(e[group, ix, k]) if ix >= 0 else "",
                    passed=int((e[group, ix, k] <= c).sum()) if ix >= 0 else "",
                )
            )
    return result


def main():
    meta = json.loads((OUT / "design.json").read_bytes())
    assert meta["candidates"] == LABELS
    assert meta["seeds"] == [42, 102, 202]
    assert meta["metrics"] == ["logloss", "ece15", "ece20"]
    assert (
        hashlib.sha256((ROOT / "HOLDOUT_PROTOCOL.md").read_bytes()).hexdigest()
        == meta["protocol_sha256"]
    )
    store = {
        k: []
        for k in [
            "policies",
            "selections",
            "choice_counts",
            "first_split",
            "limits",
            "grid_comparisons",
            "candidate_sets",
            "per_fit_checks",
        ]
    }
    for task in ("airlines", "higgs"):
        full = np.load(OUT / (task + "_scores.npy"), allow_pickle=False)
        assert full.shape == (2, M, 2, 3, 21, 3) and np.isfinite(full).all()
        assert np.all(full >= 0) and full[..., 1:].max() <= 1
        for label, design, role, other, m in ROLES:
            meta_row = dict(task=task, design=label, rows_per_side=m)
            s = full[design, :, role].mean(1).round(12)
            e = full[design, :, other].mean(1).round(12)
            fit = full[design, :, other].round(12)
            for h in range(380, 421) if not design else [400]:
                c = h / 100000
                picks = {}
                for n in [7, 21]:
                    for g in GRIDS:
                        w, b = select(s, n, g, c)
                        picks[n, g] = w
                        stats = report(
                            s, e, n, g, c, w, b, meta_row, store if h == 400 else None
                        )
                        if not design:
                            store["limits"].append(stats)
                        if h != 400:
                            continue
                        store["policies"].append(stats)
                        # Evaluate each training seed for the same selected combination.
                        ok = IDS[w >= 0]
                        p = fit[ok, :, w[ok], GRIDS[g]] <= c
                        assert p.shape == (len(ok), 3)
                        store["per_fit_checks"].append(
                            dict(
                                **meta_row,
                                bins=g,
                                candidates=n,
                                selected=len(ok),
                                passed_mean=stats["passed"],
                                all_three=int(p.all(1).sum()),
                                seed42=int(p[:, 0].sum()),
                                seed102=int(p[:, 1].sum()),
                                seed202=int(p[:, 2].sum()),
                            )
                        )
                    store["grid_comparisons"].append(
                        dict(
                            **meta_row,
                            candidates=n,
                            cap=f"{c:.5f}",
                            **pair(e, picks[n, 20], picks[n, 15], (15, 20), c),
                        )
                    )
                for g in GRIDS:
                    store["candidate_sets"].append(
                        dict(
                            **meta_row,
                            bins=g,
                            cap=f"{c:.5f}",
                            **pair(e, picks[21, g], picks[7, g], (g,), c),
                        )
                    )
    assert len(store["policies"]) == 24
    assert len(store["selections"]) == 24000
    assert len(store["limits"]) == 328
    assert len(store["first_split"]) == 8
    assert len(store["grid_comparisons"]) == len(store["candidate_sets"]) == 172
    for filename, rows in store.items():
        save(filename, rows)
    print(
        "PASS conditional and all-attempt denominators, loss-only comparisons, cross-scoring and paired decisions."
    )


if __name__ == "__main__":
    main()

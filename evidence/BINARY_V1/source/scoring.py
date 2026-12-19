"""Post-hoc audit on aligned, fixed binary fits. No GPU or external I/O.

score() takes one model's raw logits. The calibration rows must be disjoint
from both the stopping rows and the test rows. compare() takes multiple
score() probability dictionaries on exactly the same, identically ordered
test IDs. The runner is responsible for validating row identity.
"""
from itertools import combinations
from operator import index

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit
from sklearn.isotonic import IsotonicRegression


PRIMARY = ("XGBoost", "LightGBM", "CatBoost", "TabularMLP", "TabularResNet",
           "PLRResNet", "GPR-Net")
PRIOR = "OOF-XGBoost-Ens"
HYBRID = "GPR-Net"
MODES = ("raw", "temperature", "isotonic")
METRICS = ("auc", "logloss", "brier", "ece15", "ece15_equal_mass",
           "ece15_equal_mass_keep_ties")
EDGES = np.linspace(0.0, 1.0, 16)[1:-1]
LOG_EPS = 1e-15
RANK_DIGITS = 12
TEMP_BOUNDS = (-3., 3.)  # log T, as in the retained closure script
GAP_FILTERS = (0., 1e-5, 1e-4, 1e-3)


def _vector(x, key, n=None):
    a = np.asarray(x, dtype=np.float64)
    if a.ndim != 1 or not len(a) or (n is not None and len(a) != n):
        raise ValueError(f"{key} requires a nonempty vector of length {n}, got {a.shape}")
    if not np.isfinite(a).all():
        raise ValueError(f"Non-finite {key}")
    return a


def _labels(y, key):
    a = _vector(y, key)
    if not ((a == 0.) | (a == 1.)).all() or a.min() == a.max():
        raise ValueError(f"{key} must contain both 0 and 1 only")
    return a


def _sorted_stats(y, p):
    """One stable positive-probability sort for AUC, AP and adaptive bins."""
    n = len(p)
    order = np.argsort(p, kind="stable")
    ys, ps = y[order], p[order]
    # Counts at the rightmost member of each tied group (ascending score).
    end = np.r_[np.flatnonzero(ps[:-1] != ps[1:]) + 1, n]
    cum_pos = np.cumsum(ys)[end - 1]
    n_pos = cum_pos[-1]
    pos = np.diff(cum_pos, prepend=0.)
    neg = np.diff(end, prepend=0) - pos
    lower_neg = end - cum_pos - neg
    auc = np.sum(pos * (lower_neg + 0.5 * neg)) / (n_pos * (n - n_pos))
    ap = np.sum(pos * ((n_pos - cum_pos + pos) / (n - end + pos + neg))) / n_pos

    # Match np.array_split into 15 ranks; smaller groups differ by one row.
    count = min(15, n)
    cuts = np.arange(1, count)
    targets = cuts * (n // count) + np.minimum(cuts, n % count)
    # Supplementary analysis for extensive probability ties under isotonic.
    # Use the nearest tie boundary, lower on an exact tie, merge duplicates.
    boundaries = np.r_[0, end]
    upper = np.searchsorted(boundaries, targets)
    left, right = boundaries[upper - 1], boundaries[upper]
    snapped = np.unique(np.where(targets - left <= right - targets, left, right))
    snapped = snapped[(snapped != 0) & (snapped != n)]
    residual = ps - ys

    def equal_mass(cut):
        return float(np.abs(np.add.reduceat(residual, np.r_[0, cut])).sum() / n)

    return {
        "auc": float(auc), "ap": float(ap), "distinct_probabilities": int(len(end)),
        "ece15_equal_mass": equal_mass(targets),
        "ece15_equal_mass_keep_ties": equal_mass(snapped),
        "equal_mass_bins": int(count), "keep_ties_bins": int(1 + len(snapped)),
    }


def _metrics(y, p):
    out = _sorted_stats(y, p)
    ids = np.searchsorted(EDGES, p, side="right")
    n = len(y)
    residual = p - y
    errors = np.bincount(ids, weights=residual, minlength=15)
    sizes = np.bincount(ids, minlength=15)
    observed = np.bincount(ids, weights=y, minlength=15)
    positive = p >= 0.5
    true_positive = int(y[positive].sum())
    ll_p = np.clip(p, LOG_EPS, 1 - LOG_EPS)
    out.update({
        "n": n, "observed_count": int(y.sum()), "predicted_count": float(p.sum()),
        "signed_count": float(residual.sum()),
        "over_count": float(errors[errors > 0].sum()),
        "under_count": float(errors[errors < 0].sum()),
        "accuracy": float(np.mean(positive == y)),
        "f1": float(2 * true_positive / (positive.sum() + y.sum())),
        "logloss": float(-np.mean(np.where(y == 1, np.log(ll_p), np.log1p(-ll_p)))),
        "logloss_clipped_rows": int((ll_p != p).sum()),
        "brier": float(np.mean(residual ** 2)),
        "ece15": float(np.abs(errors).sum() / n),
        "bin_counts": sizes.tolist(), "bin_observed": observed.astype(int).tolist(),
        "bin_predicted": (errors + observed).tolist(), "bin_errors": errors.tolist(),
    })
    return out


def score(y_cal, z_cal, y_test, z_test):
    """Return float64 test probabilities by mode and JSON-ready fit/score data."""
    yc = _labels(y_cal, "y_cal")
    zc = _vector(z_cal, "z_cal", len(yc))

    def objective(log_temperature):
        return np.logaddexp(0., (1. - 2. * yc) * zc / np.exp(log_temperature)).mean()

    result = minimize_scalar(objective, bounds=TEMP_BOUNDS, method="bounded",
                             options={"xatol": 1e-8})
    if not result.success or not np.isfinite(result.fun):
        raise ValueError("Temperature optimization failed")
    # Always retain the identity if all logits are zero or the optimum is flat.
    log_t = min([0., *TEMP_BOUNDS, float(result.x)], key=objective)
    temperature = float(np.exp(log_t))
    iso = IsotonicRegression(increasing=True, out_of_bounds="clip").fit(expit(zc), yc)

    yt = _labels(y_test, "y_test")
    zt = _vector(z_test, "z_test", len(yt))
    raw = expit(zt)
    probs = {"raw": raw, "temperature": expit(zt / temperature),
             "isotonic": np.clip(iso.predict(raw), 0., 1.)}
    if not all(np.isfinite(p).all() for p in probs.values()):
        raise ValueError("Nonfinite test probabilities")
    info = {
        "n_calibration": len(yc), "n_test": len(yt),
        "temperature": temperature, "temperature_log_bounds": list(TEMP_BOUNDS),
        "temperature_at_bound": bool(log_t in TEMP_BOUNDS),
        "temperature_calibration_nll": float(objective(log_t)),
        "raw_calibration_nll": float(objective(0.)),
        "isotonic": {"input": "sigmoid(logit)", "out_of_bounds": "clip",
                     "x": iso.X_thresholds_.tolist(), "y": iso.y_thresholds_.tolist()},
        "metrics": {mode: _metrics(yt, p) for mode, p in probs.items()},
    }
    return probs, info


def _rank(scores):
    """Minimize the supplied oriented scores. Return all ties as groups."""
    groups = {}
    for m, v in scores.items():
        groups.setdefault(round(v, RANK_DIGITS), []).append(m)
    return [groups[v] for v in sorted(groups)]


def _pref(scores, a, b):
    va, vb = round(scores[a], RANK_DIGITS), round(scores[b], RANK_DIGITS)
    return (va < vb) - (va > vb)


def _disagree(lhs, rhs, cutoff=None):
    """Compare two oriented metrics; the smaller score is always preferred."""
    pairs = list(combinations(lhs, 2))
    tied, reversed_pairs = [], []
    retained = 0
    for a, b in pairs:
        if cutoff is not None and abs(rhs[a] - rhs[b]) <= cutoff:
            continue
        x, y = _pref(lhs, a, b), _pref(rhs, a, b)
        if x * y == 0:
            tied.append([a, b])
        else:
            retained += 1
            if x != y:
                reversed_pairs.append([a, b] if x > 0 else [b, a])
    return {"reversals": len(reversed_pairs), "comparable": retained, "pairs": len(pairs),
            "reversed_pairs": reversed_pairs, "tied_pairs": tied}


def _sensitivity(losses, ece):
    out = {}
    for name, exclude in [("all", None), ("without_gpr", HYBRID)]:
        pool = {m: v for m, v in losses.items() if m != exclude}
        out[name] = [{"epsilon": eps, **_disagree(pool, ece, eps)} for eps in GAP_FILTERS]
    return out


def _boundary_checks(metrics, losses):
    rows = []
    for base in ((3, 6, 9, 12), (5, 10)):
        grids = [list(base)]
        for i in range(len(base)):
            for shift in (-1, 1):
                grid = list(base)
                grid[i] += shift
                grids.append(grid)
        for cuts in grids:
            ece = {m: float(np.abs(np.add.reduceat(metrics[m]["bin_errors"], [0] + cuts)).sum()
                            / metrics[m]["n"]) for m in losses}
            rows.append({"cut_numerators_over_15": cuts, "equal_width": cuts == list(base),
                         "ece": ece, "ranking": _rank(ece), **_disagree(losses, ece)})
    return rows


def _audit_mode(metrics, primary):
    values = {key: {m: (-1 if key == "auc" else 1) * metrics[m][key] for m in primary}
              for key in METRICS}
    rankings = {k: _rank(v) for k, v in values.items()}
    pairwise = []
    for a, b in combinations(primary, 2):
        signs = {key: _pref(values[key], a, b) for key in METRICS}
        pairwise.append({"a": a, "b": b, "preference": signs,
                         "delta_a_minus_b": {k: metrics[a][k] - metrics[b][k] for k in METRICS},
                         "logloss_ece15_reversal": signs["logloss"] * signs["ece15"] == -1})
    matrix, comparable = {}, {}
    for k in METRICS:
        counts = {j: _disagree(values[k], values[j]) for j in METRICS}
        matrix[k] = {j: x["reversals"] for j, x in counts.items()}
        comparable[k] = {j: x["comparable"] for j, x in counts.items()}
    losses = values["logloss"]
    return {"metrics": metrics, "rankings": rankings, "n_pairs": len(pairwise),
            "reversal_matrix": matrix, "comparable_matrix": comparable, "pairwise": pairwise,
            "logloss_vs_ece15": _disagree(losses, values["ece15"]),
            "gap_sensitivity": _sensitivity(losses, values["ece15"]),
            "boundaries": _boundary_checks(metrics, losses)}


def _control_differences(modes, present):
    """Control contrasts never alter the seven-model comparison pool."""
    pairs = ((PRIOR, "XGBoost"), (HYBRID, PRIOR), ("UnitGate", HYBRID), ("UnitGate", PRIOR))
    out = []
    for a, b in pairs:
        if a in present and b in present:
            delta = {}
            for mode in MODES:
                met = modes[mode]["metrics"]
                delta[mode] = {k: met[a][k] - met[b][k] for k in METRICS}
            out.append({"a": a, "b": b, "delta_a_minus_b": delta})
    return out


def _bootstrap(y, by_model, modes, primary, n_boot, seed):
    """Exact ordinary paired row bootstrap with fixed bin membership.

    Number of bins is only 15. Reuse the sample's multiplicities for every
    fitted model, calibrator and coarsening, without a replicates-by-rows
    matrix. No model fitting, bin membership changes or GPU here.
    """
    out = {
        "n_boot": n_boot, "seed": seed, "n_test": len(y), "intervals": [],
        "method": "paired ordinary test-row bootstrap, pointwise percentile 95% CIs",
        "scope": ("Conditional on fixed fits, calibrators and cuts. Does not account for "
                  "retraining, calibration-set variability, row clustering or multiplicity."),
        "difference": "ECE(a) - ECE(b), negative favors a",
    }
    if not n_boot:
        out["status"] = "not_requested"
        return out
    pairs = list(combinations(primary, 2))
    for a, b in ((HYBRID, PRIOR), (PRIOR, "XGBoost"), ("UnitGate", HYBRID), ("UnitGate", PRIOR)):
        if a in by_model and b in by_model:
            pairs.append((a, b))
    # Include the original boundary question separately from all fixed 15-bin pairs.
    focus = (HYBRID, "TabularMLP")
    extra = {"5_equal": [0, 3, 6, 9, 12], "5_shift_first": [0, 2, 6, 9, 12]}
    n = len(y)
    cols = {}
    for mode in MODES:
        for m, probabilities in by_model.items():
            p = probabilities[mode]
            targets = list(extra) if m in focus and all(x in by_model for x in focus) else []
            cols[(m, mode)] = (
                np.searchsorted(EDGES, p, side="right"), p - y, targets
            )
    estimates, boot = {}, {}
    for (m, mode), (_, _, targets) in cols.items():
        met = modes[mode]["metrics"][m]
        estimates[(m, mode, "15_equal")] = met["ece15"]
        for grid in targets:
            estimates[(m, mode, grid)] = float(
                np.abs(np.add.reduceat(met["bin_errors"], extra[grid])).sum() / n)
    for key in estimates:
        boot[key] = np.empty(n_boot)
    rng = np.random.default_rng(seed)
    scratch = np.empty(n)
    for j in range(n_boot):
        shared = np.bincount(rng.integers(0, n, n), minlength=n).astype(np.float64)
        for (m, mode), (bin_id, residual, targets) in cols.items():
            np.multiply(shared, residual, out=scratch)
            errors = np.bincount(bin_id, weights=scratch, minlength=15)
            boot[(m, mode, "15_equal")][j] = np.abs(errors).sum() / n
            for grid in targets:
                boot[(m, mode, grid)][j] = np.abs(np.add.reduceat(errors, extra[grid])).sum() / n

    def add(a, mode_a, b, mode_b, grid="15_equal"):
        ka, kb = (a, mode_a, grid), (b, mode_b, grid)
        ci = np.quantile(boot[ka] - boot[kb], [.025, .975])
        out["intervals"].append({"a": a, "mode_a": mode_a, "b": b, "mode_b": mode_b,
                                 "grid": grid, "estimate": estimates[ka] - estimates[kb],
                                 "ci95": ci.tolist()})

    for mode in MODES:
        for a, b in pairs:
            add(a, mode, b, mode)
        if all(m in by_model for m in focus):
            for grid in extra:
                add(focus[0], mode, focus[1], mode, grid)
    for m in by_model:
        for mode in MODES[1:]:
            add(m, mode, m, "raw")
    out["status"] = "computed" if n_boot >= 1000 else "test_only_few_replicates"
    return out


def compare(y_test, by_model, *, n_boot, seed):
    """Analyze an aligned partial or complete panel for a single task and seed.

    Each by_model[model] must be the probability dictionary from score().
    The OOF prior and unit-gate control never enter the seven-model ranks.
    Call with n_boot=0 for the inexpensive point-estimate audit.
    """
    n_boot, seed = index(n_boot), index(seed)
    if n_boot < 0 or seed < 0:
        raise ValueError("n_boot and seed must be nonnegative integers")
    if not by_model:
        raise ValueError("No models to compare")
    allowed = PRIMARY + (PRIOR, "UnitGate")
    unknown = set(by_model) - set(allowed)
    if unknown:
        raise ValueError(f"Unrecognized model names: {unknown}")
    y = _labels(y_test, "y_test")
    by = {}
    for m in allowed:
        if m not in by_model:
            continue
        if set(by_model[m]) != set(MODES):
            raise ValueError(f"{m}: expected exactly {MODES}")
        by[m] = {}
        for mode in MODES:
            p = _vector(by_model[m][mode], f"{m}/{mode}", len(y))
            if p.min() < 0 or p.max() > 1:
                raise ValueError(f"{m}/{mode}: probabilities outside [0, 1]")
            by[m][mode] = p
    primary = [m for m in PRIMARY if m in by]
    missing = [m for m in PRIMARY if m not in by]
    modes = {}
    for mode in MODES:
        metrics = {m: _metrics(y, by[m][mode]) for m in by}
        modes[mode] = _audit_mode(metrics, primary)
    cross_mode = {}
    for ma, mb in combinations(MODES, 2):
        changes = {}
        for k in METRICS:
            def oriented(mode):
                return {m: (-1 if k == "auc" else 1) * modes[mode]["metrics"][m][k]
                        for m in primary}
            changes[k] = _disagree(oriented(ma), oriented(mb))
        cross_mode[ma + "_vs_" + mb] = changes
    return {
        "complete": not missing, "primary_models": primary, "missing_primary": missing,
        "status": "seven_primary_models" if not missing else "partial_panel",
        "prior_present": PRIOR in by, "n_test": len(y),
        "rules": {
            "primary": list(PRIMARY), "metrics": list(METRICS),
            "ordering": "best to worst, higher AUC, smaller losses and ECE",
            "pair_preference": "+1 prefers a, -1 prefers b, 0 ties",
            "reversed_pairs": "ordered by the first metric or mode, preferred model first",
            "ties": (f"Round to {RANK_DIGITS} decimal places for ranking only. "
                     "Ties in either ranking are excluded from comparable pairs."),
            "width_bins": "[lo, hi), last bin includes 1. Cuts use np.linspace(0,1,16).",
            "equal_mass": ("Stable score sort, 15 nearly equal groups in test-row order. "
                           "Also report cuts snapped to nearest intact probability-tie boundary, "
                           "preferring the lower boundary and merging duplicates."),
            "gap_sensitivity": "Strict absolute unrounded ECE gap > epsilon, descriptive only",
            "signed_count": "sum(predicted probability) - sum(observed label)",
            "logloss": f"Probability clipped to [{LOG_EPS}, 1-{LOG_EPS}] for log loss only",
            "classification_threshold": 0.5,
        },
        "modes": modes, "cross_mode": cross_mode,
        "controls": _control_differences(modes, by),
        "bootstrap": _bootstrap(y, by, modes, primary, n_boot, seed),
    }

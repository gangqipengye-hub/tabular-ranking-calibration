"""Verify the exploratory appendix from the bundled summaries (standard library only).

Old ECE values are reconstructions from rounded bin means. BINARY_V1 contains
different fits, so its intervals apply only to the new within-fit differences.
"""

import csv
import json
from decimal import Decimal
from itertools import combinations
from pathlib import Path


EVIDENCE = Path(__file__).resolve().parents[1] / "evidence"
GPR, MLP = "GPR-Net", "TabularMLP"
GRIDS = {"5_equal": 3, "5_shift_first": 2}


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def five_bin_ece(run, first):
    """Merge signed errors before taking absolute values, retaining empty bins."""
    bins = run["reliability_bins"]
    count, conf, acc = (bins[k] for k in ("bin_count", "bin_conf", "bin_acc"))
    edges = [round(Decimal(i) / 15, 4) for i in range(16)]
    check(bins["bin_edges"] == edges, f"Unexpected bin edges for {run['model']}")
    check(len(count) == len(conf) == len(acc) == 15 and sum(count) == 500_000,
          f"Unexpected historical bin counts for {run['model']}")
    errors = [n * (p - y) if n else 0 for n, p, y in zip(count, conf, acc)]
    cuts = (0, first, 6, 9, 12, 15)
    return sum(abs(sum(errors[i:j])) for i, j in zip(cuts, cuts[1:])) / sum(count)


def check_airlines(archive):
    runs = [r for r in archive["airlines10m"]["runs"] if r["seed"] == 42]
    loss = {r["model"]: r["logloss"] for r in runs}
    check(len(loss) == len(runs) == 7, "Expected seven distinct Airlines models")
    print("Historical Airlines, seed 42, ECE reconstructed from rounded means")
    print("Log loss order:", " < ".join(sorted(loss, key=loss.get)))
    reversals = {}
    for grid, first in GRIDS.items():
        ece = {r["model"]: five_bin_ece(r, first) for r in runs}
        order = sorted(ece, key=ece.get)
        margin = ece[GPR] - ece[MLP]
        pairs = {(a, b) for a, b in combinations(sorted(loss), 2)
                 if (loss[a] - loss[b]) * (ece[a] - ece[b]) < 0}
        reversals[grid] = pairs
        print(f"{grid}  GPR-Net={ece[GPR]:.12f}  TabularMLP={ece[MLP]:.12f}  "
              f"GPR-Net minus TabularMLP={margin:+.12f}  reversals={len(pairs)}/21")
        print("ECE order:", " < ".join(order))
        expected = "-0.000200183028" if first == 3 else "+0.000007259100"
        check(margin == Decimal(expected), f"Historical margin changed for {grid}")
        check(order[:2] == ([GPR, MLP] if first == 3 else [MLP, GPR]),
              f"Historical top two changed for {grid}")
        check(len(pairs) == 12, f"Expected 12 reversals for {grid}")
    before, after = reversals["5_equal"], reversals["5_shift_first"]
    lost, gained = before - after, after - before
    print("Lost:", sorted(lost), "Gained:", sorted(gained))
    check(lost == {("LightGBM", "PLRResNet")} and gained == {(GPR, MLP)},
          "Unexpected pair exchange")


def check_ablations(archive):
    print("\nHistorical ablations, 2 million training rows per dataset")
    expected = {
        "airlines10m": {
            "GPR-Net (Full)": ("0.411877", "0.002145"),
            "w/o Adaptive Gate": ("0.411827", "0.001214"),
            "Val-Tuned Logit Stack (w=0.95)": ("0.411812", "0.001613"),
        },
        "higgs": {
            "GPR-Net (Full)": ("0.478103", "0.002033"),
            "w/o Adaptive Gate": ("0.471285", "0.001763"),
            "Val-Tuned Logit Stack (w=0.10)": ("0.467314", "0.004039"),
        },
    }
    for data, variants in expected.items():
        check(archive[data]["ablation_n_train"] == 2_000_000, f"Wrong size for {data}")
        for name, reference in variants.items():
            row, = (r for r in archive[data]["ablation"] if r["variant"] == name)
            ll, ece = row["logloss"], row["ece"]
            print(f"{data:12} {name:31} log loss={ll:.6f}  ECE={ece:.6f}")
            check((ll, ece) == tuple(map(Decimal, reference)), f"{data} {name} changed")


def check_new_raw():
    print("\nBINARY_V1 Airlines, raw predictions, paired 95% intervals for the ECE gap")
    with (EVIDENCE / "BINARY_V1" / "boundary.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["data"] == "airlines" and r["mode"] == "raw"]
    counts = {42: (13, 12), 102: (13, 9), 202: (13, 13)}
    check(len(rows) == 6, "Expected six raw Airlines boundary records")
    for seed, expected in counts.items():
        for grid, count in zip(GRIDS, expected):
            row, = (r for r in rows if int(r["seed"]) == seed and r["grid"] == grid)
            gap, lo, hi = (Decimal(row[k]) for k in ("gap_gpr_minus_mlp", "lower", "upper"))
            key = f"seed={seed} {grid}"
            print(f"{key}  leader={row['leader']}  reversals={row['reversed']}/21  "
                  f"GPR-Net minus TabularMLP={gap:+.12f}  [{lo:+.12f}, {hi:+.12f}]")
            check(row["leader"] == GPR and gap < 0, f"Unexpected ECE ordering for {key}")
            check(int(row["reversed"]) == count, f"Unexpected reversal count for {key}")
            check(lo < 0 < hi, f"Expected the gap interval to straddle zero for {key}")


if __name__ == "__main__":
    with (EVIDENCE / "historical_results.json").open(encoding="utf-8") as stream:
        historical = json.load(stream, parse_float=Decimal)
    check_airlines(historical)
    check_ablations(historical)
    check_new_raw()
    print("\nHistorical and BINARY_V1 summary checks passed.")

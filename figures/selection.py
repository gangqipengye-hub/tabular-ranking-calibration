"""Plot the pair and frontier diagnostics from the archived shared draws."""
import csv
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
W, H = 409, 478  # points before placement in the article
from plot_style import (INK, GRAY as SLATE, GUIDE as GRID, BLUE, STYLE, scatter_style)


def read_table(name):
    with (HERE.parent / "results" / name).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def read_inputs():
    pairs = [z for z in read_table("selection/direction.csv") if not z["variant"].endswith("_refit")]
    front = sorted((z for z in pairs if int(z["both_undominated_seeds"]) == 3),
                   key=lambda z: -int(z["both_kept"]))
    row, = [z for z in read_table("frontier/stable_leaders.csv")
            if z["task"] == "higgs" and z["mode"] == "raw"]
    counts = [int(row[k]) for k in ("stable_front_unchanged", "stable_lost_only",
                                    "stable_joined_only", "stable_lost_and_joined")]
    leader_pair, = [r for r in front if r["dataset"] == "higgs" and r["variant"] == "raw"
                    and r["loss_pref"] == "TabularResNet" and r["ece_pref"] == "GPR-Net"]
    assert len(pairs) == 37 and len(front) == 4 and int(row["draws"]) == 1000
    assert sum(counts) == int(row["both_leaders_stable"]) == int(leader_pair["kept_on_front"])
    # In this panel only PLRResNet can leave and only TabularMLP can enter.
    # Check the four printed categories against the individual draw records.
    draws = [d for d in read_table("frontier/higgs_draws.csv") if int(d["both_original_leaders"])]
    check = [0] * 4
    for d in draws:
        assert not d["GPR_off_seeds"] and int(d["PLR_GPR_pair"])
        check[int(bool(d["PLR_off_seeds"])) + 2*int(bool(d["MLP_on_seeds"]))] += 1
    assert check == counts
    # One shared draw may change several fits. Count that draw only once
    # for each affected seed and once for the union.
    margin, = [r for r in read_table("frontier/margins.csv") if r["event"] == "either_change"]
    seeds = ("42", "102", "202")
    by_seed = [int(margin["seed_" + seed]) for seed in seeds]
    affected = [set(d["PLR_off_seeds"].split("|") + d["MLP_on_seeds"].split("|")) - {""}
                for d in draws]
    assert all(ids <= set(seeds) for ids in affected)
    assert by_seed == [sum(s in ids for ids in affected) for s in seeds]
    union = sum(bool(ids) for ids in affected)
    assert union == sum(counts[1:]) == int(margin["changed"])
    # Use the same eligible draws for both rules, not the larger group
    # obtained by screening on mean-score leaders alone.
    matched = read_table("robustness/higgs_matched.csv")
    assert len(draws) == int(margin["eligible"]) == sum(int(r["n"]) for r in matched)
    assert union == sum(int(r["n"]) for r in matched if int(r["seedwise_changed"]))
    mean_changed = sum(int(r["n"]) for r in matched if int(r["means_changed"]))
    changes = [(f"Seed {s}", n) for s, n in zip(seeds, by_seed)]
    changes.extend([("Any seed", union), ("Mean scores", mean_changed)])
    return pairs, front, counts, changes


@mpl.rc_context(STYLE)
def make():
    pairs, front, counts, changes = read_inputs()
    fig = plt.figure(figsize=(W/72, H/72))

    def text(x, y, label, size=9, color=INK, align="left", bold=False):
        fig.text(x/W, 1-y/H, label, fontsize=size, ha=align, va="center",
                 weight="bold" if bold else "normal", color=color)

    def rect(x, y, w, h, color):
        fig.add_artist(Rectangle((x/W, 1-(y+h)/H), w/W, h/H,
                                 transform=fig.transFigure, fc=color, ec="none"))

    def line(x, y, color=SLATE, width=.65):
        fig.add_artist(Line2D([v/W for v in x], [1-v/H for v in y],
                              color=color, lw=width, transform=fig.transFigure))

    # (a) Every point retains its unrounded coordinates, including the cases
    # at the ceiling. Separate tasks so the seven HIGGS cases remain visible.
    text(4, 9, "(a)  ECE gap and retention", 11.6)
    modes = ("raw", "temperature", "isotonic")
    symbols = ("Raw", "Temperature", "Isotonic")
    assert len({tuple(sorted((z["loss_pref"], z["ece_pref"]))) for z in pairs}) == 16
    assert len({tuple(sorted((z["loss_pref"], z["ece_pref"]))) for z in front}) == 3
    for i, (dataset, label, left) in enumerate([("airlines", "Airlines", 47), ("higgs", "HIGGS", 234)]):
        rows = [z for z in pairs if z["dataset"] == dataset]
        assert len(rows) == (30, 7)[i]
        text(left, 29, f"{label} ({len(rows)} cases)", 10.65)
        ax = fig.add_axes([left/W, 1-146/H, 165/W, 105/H])
        ax.set_xscale("log")
        ax.set_xlim(.0049, 5.7)
        ax.set_ylim(163, 1075)
        ax.xaxis.set_major_locator(FixedLocator([.01, .03, .1, .3, 1., 3.]))
        ax.set_xticklabels(["0.01", "0.03", "0.1", "0.3", "1", "3"])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_yticks([200, 400, 600, 800, 1000], labels=["200", "400", "600", "800", "1,000"])
        ax.tick_params(labelsize=9.8, length=3, pad=3)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=GRID, lw=.46)
        ax.axvline(1, color=SLATE, lw=.64, ls=(0, (3, 3)), zorder=1.8)
        if i:
            ax.tick_params(axis="y", labelleft=False)
        else:
            ax.set_ylabel("Draws retaining both choices", labelpad=4, fontsize=10.1)
        for j, mode in enumerate(modes):
            pts = [r for r in rows if r["variant"] == mode]
            if not pts:
                continue
            style = scatter_style(j, 16)
            # A raw dot and a temperature square nearly coincide on HIGGS.
            # Draw the square as an outline so neither mark hides the other.
            if j == 1:
                style.update(facecolors="none", edgecolors=BLUE, linewidths=.9, s=36 if i else 22)
            ax.scatter([float(r["obs_ece_min"])*1000 for r in pts],
                       [int(r["both_kept"]) for r in pts],
                       **style, label=symbols[j], zorder=4 if j == 0 else 3)
        if not i:
            handles, names = ax.get_legend_handles_labels()
            fig.legend(handles, names, loc="center right", bbox_to_anchor=(.997, 1-9/H),
                       ncols=3, columnspacing=1.4, frameon=False, handletextpad=.48,
                       handlelength=.9, fontsize=10.4)
            ceiling = [r for r in rows if int(r["both_kept"]) == 1000]
            assert [sum(r["variant"] == v for r in ceiling) for v in modes] == [3, 7, 0]
            gaps = [float(r["obs_ece_min"])*1000 for r in ceiling]
            lo, hi = min(gaps), max(gaps)
            ax.plot([lo, lo, hi, hi], [1045, 1065, 1065, 1045], color=SLATE, lw=.65)
            mid = (lo*hi)**.5
            ax.plot([mid, mid], [1065, 1125], color=SLATE, lw=.65, clip_on=False)
            ax.text(mid, 1179, f"{len(ceiling)} at 1,000", fontsize=9.65, ha="center", va="center")
        else:
            for a, b, dx, dy in [("TabularMLP", "GPR-Net", 13, 12), ("XGBoost", "CatBoost", -102, -6)]:
                r, = [z for z in rows if z["variant"] == "temperature"
                      and z["loss_pref"] == a and z["ece_pref"] == b]
                x, y = float(r["obs_ece_min"])*1000, int(r["both_kept"])
                ax.annotate(a+" / "+b, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=9.8,
                            arrowprops=dict(arrowstyle="-", shrinkA=2, shrinkB=5, color=SLATE, lw=.66),
                            ha="left", va="center", color=INK)
    text(223, 173, "Minimum ECE gap across seeds  ×  1,000  (log scale)", 10.6, align="center")

    # (b) Draw counts are nested, not independent bar estimates.
    text(4, 199, "(b)  Both models on the observed frontier at all three seeds", 11.6)
    left, width = 143, 173
    text(4, 220, "Pair and setting", 9.9, color=SLATE)
    text(left, 220, "Retained preferences", 9.9, color=SLATE)
    text(405, 220, "On frontier / retained", 9.9, align="right", color=SLATE)
    line([3,405], [228,228], width=.6)
    ax = fig.add_axes([left/W, 1-330/H, width/W, 100/H])
    ax.set_xlim(0, 1000)
    ax.set_ylim(-.5, 3.5)
    ax.set_xticks([0, 250, 500, 750, 1000], labels=["0", "250", "500", "750", "1,000"])
    ax.set_axisbelow(True)
    ax.grid(axis="x", lw=.45, color=GRID)
    ax.tick_params(labelsize=9.8, length=3, pad=3)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    for i, r in enumerate(front):
        u, v = int(r["kept_on_front"]), int(r["both_kept"])
        assert u <= v <= 1000
        ax.barh(3-i, v, height=.35, color="#D5D9DC")
        ax.barh(3-i, u, height=.35, color=BLUE)
        y = 242.5 + 25*i
        label = r["loss_pref"]+" / "+r["ece_pref"]
        setting = {"raw": "raw", "temperature": "temperature scaling", "isotonic": "isotonic"}[r["variant"]]
        prefix = {"higgs": "HIGGS", "airlines": "Airlines"}[r["dataset"]]
        text(4, y-4.9, label, 10.2)
        text(4, y+5.4, prefix+", "+setting, 9.35, color=SLATE)
        text(388, y, f"{u} / {v}", 10.55, align="right")

    # (c) Keep the partition of the 599 draws separate from the five change rates.
    total = sum(counts)
    text(4, 364, f"(c)  Uncalibrated HIGGS, both leaders retained at all three seeds ({total} draws)", 11.6)
    text(4, 384, "Entry or exit at any seed", 9.9, color=SLATE)
    text(191, 384, "Draws", 9.9, align="right", color=SLATE)
    line([3,192], [392,392], width=.6)
    for i, (n, label) in enumerate(zip(counts, ["No change", "PLRResNet exit only", "TabularMLP entry only", "Entry and exit"])):
        y = 403 + 18.3*i
        text(4,y,label,10.15)
        rect(105,y-3.4,59*n/max(counts),6.8,SLATE)
        text(190,y,str(n),10.4,align="right")
    line([3,192], [472,472], width=.6)

    text(213, 384, "Frontier", 9.9, color=SLATE)
    text(345, 384, "Changes", 9.9, align="right", color=SLATE)
    text(404, 384, "Rate", 9.9, align="right", color=SLATE)
    line([212,405], [392,392], width=.6)
    line([212,405], [437,437], color=GRID)
    for i, ((label, n), y) in enumerate(zip(changes, (400.5,414.5,428.5,446,461))):
        text(213, y, label, 10.2)
        text(345, y, f"{n} / {total}", 10.2, align="right")
        text(404, y, f"{n/total:.1%}", 10.2, align="right")
    line([212,405], [472,472], width=.6)
    fig.savefig(HERE/"fig3_selection.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    make()

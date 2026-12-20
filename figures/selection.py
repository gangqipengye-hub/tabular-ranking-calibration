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
INK, SLATE, GRID = "#183449", "#455D70", "#D5E1E9"
TEAL, PALE, BLUE, RUST = "#00756F", "#BED8EB", "#4166AD", "#B54C1E"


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


def make():
    pairs, front, counts, changes = read_inputs()
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42,
        "axes.spines.right": False, "axes.spines.top": False, "axes.linewidth": .6,
        "axes.edgecolor": "#9AADB8", "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK, "ytick.color": INK, "xtick.major.width": .55, "ytick.major.width": .55,
        "figure.facecolor": "white", "savefig.transparent": False,
    })
    fig = plt.figure(figsize=(W/72, H/72))

    def text(x, y, label, size=9, color=INK, align="left", bold=False):
        fig.text(x/W, 1-y/H, label, fontsize=size, ha=align, va="center",
                 weight="bold" if bold else "normal", color=color)

    def rect(x, y, w, h, color):
        fig.add_artist(Rectangle((x/W, 1-(y+h)/H), w/W, h/H,
                                 transform=fig.transFigure, fc=color, ec="none"))

    def key(x, y, color, label):
        rect(x, y-3.6, 9, 7.2, color)
        text(x+14, y, label, 8.9)

    def line(x, y, color=SLATE, width=.65):
        fig.add_artist(Line2D([v/W for v in x], [1-v/H for v in y],
                              color=color, lw=width, transform=fig.transFigure))

    # (a) The horizontal coordinate is the smallest observed ECE gap over seeds.
    text(5, 10, "(a)  Score gaps and stability", 10.2, bold=True)
    ax = fig.add_axes([55/W, 1-143/H, 342/W, 113/H])
    ax.set_xscale("log")
    ax.set_xlim(.0049, 5.7)
    ax.set_ylim(172, 1064)
    ax.xaxis.set_major_locator(FixedLocator([.01, .03, .1, .3, 1., 3.]))
    ax.set_xticklabels(["0.01", "0.03", "0.1", "0.3", "1", "3"])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_yticks([200, 400, 600, 800, 1000], labels=["200", "400", "600", "800", "1,000"])
    ax.tick_params(labelsize=8.8, length=3, pad=3)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, lw=.6)
    ax.axvline(1, color=SLATE, lw=.75, ls=(0, (3, 3)))
    ax.set_xlabel("Smallest ECE gap across seeds × 1,000  (log scale)", labelpad=4)
    ax.set_ylabel("Draws retaining both choices", labelpad=4, fontsize=8.8)
    for mode, tag, color, symbol in [("raw", "Raw", BLUE, "o"), ("temperature", "Temp.", TEAL, "s"),
                                     ("isotonic", "Isotonic", RUST, "^")]:
        pts = [z for z in pairs if z["variant"] == mode]
        ax.scatter([float(r["obs_ece_min"])*1000 for r in pts], [int(r["both_kept"]) for r in pts],
                   marker=symbol, s=33 if symbol != "^" else 41, fc=color, ec="white", lw=.45,
                   label=tag, alpha=.91, zorder=3)
    fig.legend(*ax.get_legend_handles_labels(), loc="center right", bbox_to_anchor=(.996, 1-10/H),
               ncols=3, columnspacing=.92, frameon=False, handletextpad=.38, handlelength=.95, fontsize=8.9)
    for a, b, dx, dy in [("TabularMLP", "GPR-Net", 14, 12), ("XGBoost", "CatBoost", -105, -2)]:
        r, = [z for z in pairs if z["dataset"] == "higgs" and z["variant"] == "temperature"
              and z["loss_pref"] == a and z["ece_pref"] == b]
        x, y = float(r["obs_ece_min"])*1000, int(r["both_kept"])
        ax.annotate(a+" / "+b, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=8.85,
                    arrowprops=dict(arrowstyle="-", shrinkA=2, shrinkB=4, color=SLATE, lw=.66),
                    ha="left", va="center", color=INK)

    # (b) Draw counts are nested, not independent bar estimates.
    text(5, 193, "(b)  Pairs on the observed Pareto frontier at all three seeds", 10.2, bold=True)
    key(5, 213, TEAL, "Both on the frontier")
    key(135, 213, PALE, "At least one dominated")
    text(404, 213, "On front / retained", 8.75, align="right", bold=True)
    left, width = 150, 157
    ax = fig.add_axes([left/W, 1-329/H, width/W, 104/H])
    ax.set_xlim(0, 1000)
    ax.set_ylim(-.5, 3.5)
    ax.set_xticks([0, 250, 500, 750, 1000], labels=["0", "250", "500", "750", "1,000"])
    ax.set_axisbelow(True)
    ax.grid(axis="x", lw=.6, color=GRID)
    ax.tick_params(labelsize=8.8, length=2.8, pad=3)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    for i, r in enumerate(front):
        u, v = int(r["kept_on_front"]), int(r["both_kept"])
        assert u <= v <= 1000
        ax.barh(3-i, v, height=.50, color=PALE)
        ax.barh(3-i, u, height=.50, color=TEAL)
        y = 238 + 26*i
        label = r["loss_pref"]+" / "+r["ece_pref"]
        setting = {"raw": "raw", "temperature": "temperature scaling", "isotonic": "isotonic"}[r["variant"]]
        prefix = {"higgs": "HIGGS", "airlines": "Airlines"}[r["dataset"]]
        text(5, y-4.6, label, 9)
        text(5, y+5.4, prefix+", "+setting, 8.75, color=SLATE)
        text(358, y, f"{u} / {v}", 9.3, align="center", bold=True)
    text(left+width/2, 353, "Draws retaining both choices", align="center")

    # (c) Classify a shared draw by whether an entry or exit occurred at any seed.
    total = sum(counts)
    text(5, 376, f"(c)  Uncalibrated HIGGS with both leaders unchanged ({total} draws)", 10.2, bold=True)
    text(5, 394, "Entries and exits across seeds", 9.1, bold=True)
    x = 5
    colors = [PALE, RUST, TEAL, INK]
    for i, (n, color) in enumerate(zip(counts, colors)):
        w = 186*n/total
        rect(x, 402, w, 17, color)
        if i:
            line([x, x], [402, 419], color="white", width=1)
        text(x+w/2, 410.5, str(n), 9.5, color="white" if i else INK, align="center", bold=True)
        x += w
    key(5, 430, colors[0], "No change in membership")
    key(5, 443, colors[1], "Exit only (PLRResNet)")
    key(5, 456, colors[2], "Entry only (TabularMLP)")
    key(5, 469, colors[3], "Both exit and entry")

    # Explicit denominators emphasize the matched subset for the two rules.
    text(211, 394, "Frontier", 9.1, bold=True)
    text(346, 394, "Changes", 9.1, align="right", bold=True)
    text(401, 394, "Rate", 9.1, align="right", bold=True)
    line([209, 404], [401, 401], color=SLATE)
    line([209, 404], [446, 446], color=GRID)
    for i, ((label, n), y) in enumerate(zip(changes, (409, 423, 437, 455, 469))):
        text(211, y, label, 9, bold=i >= 3)
        text(346, y, f"{n} / {total}", 9, align="right", bold=i >= 3)
        text(401, y, f"{n/total:.1%}", 9, align="right", bold=i >= 3)
    fig.savefig(HERE/"fig3_selection.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    make()

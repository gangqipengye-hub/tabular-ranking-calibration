"""Rebuild Figures 1 and 2 and the supplementary leader plot from the six CPU reports.

Run from any directory. Supply --root to point to a separate BINARY_V1.
Every label, marker, line, and heat-map tile is a vector object.
"""
import argparse
import itertools
import json
from pathlib import Path
from statistics import mean

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
DATA = ("airlines", "higgs")
NAMES = {"airlines": "Airlines", "higgs": "HIGGS"}
SEEDS = (42, 102, 202)
MODES = ("raw", "temperature", "isotonic")
MODELS = ("XGBoost", "LightGBM", "CatBoost", "TabularMLP", "TabularResNet",
          "PLRResNet", "GPR-Net")
TITLES = ("Raw", "Temperature scaling", "Isotonic regression")
SHORT = ("Raw", "Temp.", "Iso.")
MARKERS = ("o", "s", "^")
COLORS = ("#4166AD", "#007F79", "#BB552A")
INK = "#183449"
SUBTLE = "#455D70"
LINE = "#CEDAE2"
GRID = "#DFE7EB"
WHITE = "#FFFFFF"
WIDTH = 409
mpl.rcParams.update({
    "pdf.fonttype": 42, "pdf.use14corefonts": False,
    "font.family": "DejaVu Sans", "font.size": 9, "axes.unicode_minus": False,
    "text.color": INK, "figure.facecolor": WHITE, "savefig.facecolor": WHITE,
    "lines.solid_capstyle": "round", "savefig.transparent": False,
})


def read_inputs(root, stability):
    reports, ranks = {}, {}
    for d, seed in itertools.product(DATA, SEEDS):
        p = root / d / str(seed)
        rep = json.loads((p / "bootstrap_1000.json").read_text(encoding="utf-8"))
        info = rep["inputs"]
        assert (info["dataset"], info["seed"], info["smoke"]) == (d, seed, False)
        assert rep["complete"] and tuple(rep["primary_models"]) == MODELS
        assert rep["bootstrap"]["status"] == "computed"
        assert rep["bootstrap"]["n_boot"] == 1000
        assert len(rep["bootstrap"]["intervals"]) == 91
        if stability:
            res = json.loads((p / "rank_stability.json").read_text(encoding="utf-8"))
            assert res["inputs"] == info and res["replayed_intervals"] == 91
        for m in MODES:
            z = rep["modes"][m]
            for model in MODELS:
                assert z["metrics"][model]["n"] == 500000
            reports[d, seed, m] = z
            if stability:
                q = res["modes"][m]
                assert z["rankings"]["ece15"][0] == [q["ece_leader"]]
                assert sum(q["reversal_histogram"]) == 1000
                assert q["same_ece_leader"] == q["ece_leader_counts"][q["ece_leader"]]
                assert sum(q["ece_leader_counts"].values()) == 1000
                ranks[d, seed, m] = q
    return reports, ranks


def sheet(height):
    fig = plt.figure(figsize=(WIDTH / 72, height / 72))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, WIDTH)
    ax.set_ylim(height, 0)
    ax.set_axis_off()
    return fig, ax


def label(ax, x, y, s, size=9.2, weight="normal", align="left", color=INK):
    ax.text(x, y, s, ha=align, va="center", fontsize=size, weight=weight,
            color=color, clip_on=False, zorder=5)


def line(ax, x1, y1, x2, y2, color=LINE, lw=.6):
    ax.plot([x1, x2], [y1, y2], color=color, lw=lw, zorder=1)


def point(ax, x, y, i, size=5.5):
    ax.plot([x], [y], marker=MARKERS[i], ms=size + .6 * (i == 2),
            mfc=COLORS[i], mec=COLORS[i], mew=.35, linestyle="none", zorder=4)


def save(fig, name):
    fig.savefig(HERE / (name + ".pdf"), format="pdf",
                metadata={"Creator": "Matplotlib", "CreationDate": None, "ModDate": None})
    plt.close(fig)


def score_plot(reports):
    fig, ax = sheet(280)
    for i, x in enumerate((64, 116, 245)):
        point(ax, x, 9, i)
        label(ax, x+9, 9, TITLES[i], 9.4)
    pitch = 29
    for k, model in enumerate(MODELS):
        label(ax, 80, 53 + pitch*k, model, 9.5, align="right")
    for panel, d in enumerate(DATA):
        left = (90, 258)[panel]
        right = left + 141
        maximum, step = [(6, 1), (15, 3)][panel]
        def xcoord(v):
            return left + v * (right-left)/maximum
        label(ax, left, 29, f"({chr(97+panel)})  {NAMES[d]}", 10.2, "bold")
        for tick in range(0, maximum+1, step):
            x = xcoord(tick)
            line(ax, x, 39, x, 241.5, GRID, .6)
            label(ax, x, 252, str(tick), 9, align="center", color=SUBTLE)
        for k in range(8):
            y = 38.5 + k*pitch
            line(ax, 2 if panel == 0 else left, y, right, y,
                 LINE if k in (0,3,6,7) else "#EDF1F4", .7 if k in (0,7) else .48)
        for k, model in enumerate(MODELS):
            for i, mode in enumerate(MODES):
                y = 53 + pitch*k + (i-1)*8
                vals = [1000*reports[d,s,mode]["metrics"][model]["ece15"] for s in SEEDS]
                assert 0 <= min(vals) <= max(vals) <= maximum
                x0, x1 = xcoord(min(vals)), xcoord(max(vals))
                line(ax, x0, y, x1, y, COLORS[i], 1.05)
                for x in [x0, x1]:
                    line(ax, x, y-1.95, x, y+1.95, COLORS[i], .76)
                point(ax, xcoord(mean(vals)), y, i, 4.7)
    label(ax, 244, 272, "15-bin ECE  ×  1,000", 9.6, align="center")
    save(fig, "fig1_scores")


def pair_plot(reports):
    pairs = list(itertools.combinations(MODELS, 2))
    freqs = {}
    for d, mode in itertools.product(DATA, MODES):
        counter = dict.fromkeys(pairs, 0)
        for seed in SEEDS:
            z = reports[d,seed,mode]
            met = z["metrics"]
            reversed_set = set()
            for a, b in pairs:
                def gap(key):
                    return round(met[a][key], 12) - round(met[b][key], 12)
                sign = gap("logloss")*gap("ece15")
                assert sign != 0
                if sign < 0:
                    counter[a,b] += 1
                    reversed_set.add(frozenset((a,b)))
            ref = z["logloss_vs_ece15"]
            assert ref["comparable"] == 21 and ref["reversals"] == len(reversed_set)
            assert {frozenset(p) for p in ref["reversed_pairs"]} == reversed_set
        freqs[d,mode] = [counter[p] for p in pairs]
    fig, ax = sheet(397)
    pitch = 14.55
    first = 48
    xs = (180, 219, 258, 307, 346, 385)
    fills = ("#F1F5F7", "#ACD8D3", "#357F79", "#074E4D")
    text = ("#687D8B", INK, WHITE, WHITE)
    label(ax, 4, 28, "Model A", 9.5, "bold")
    label(ax, 86, 28, "Model B", 9.5, "bold")
    for k, d in enumerate(DATA):
        label(ax, xs[1+3*k], 10, NAMES[d], 10.1, "bold", "center")
        line(ax, xs[3*k]-18.5, 19.5, xs[3*k+2]+18.5, 19.5, LINE, .7)
        for i in range(3):
            x = xs[3*k+i]
            label(ax, x, 29, SHORT[i], 9.2, "bold", "center", COLORS[i])
    line(ax, 3, first-pitch/2-1, WIDTH-4, first-pitch/2-1, "#9EB2BF", .7)
    for j,(a,b) in enumerate(pairs):
        y = first+j*pitch
        if j==0 or a != pairs[j-1][0]:
            label(ax, 4, y, a, 9.05, "bold")
            if j:
                line(ax, 3, y-pitch/2, 156, y-pitch/2)
        label(ax, 86, y, b, 9.15)
        for x, vals in zip(xs, freqs.values()):
            n = vals[j]
            ax.add_patch(Rectangle((x-18.75,y-pitch/2+.55),37.5,pitch-1.1,
                                   facecolor=fills[n], edgecolor="none", zorder=2))
            label(ax,x,y+.1,str(n),9.05,"bold" if n else "normal","center",text[n])
    last = first+(len(pairs)-1)*pitch
    line(ax, 3, last+pitch/2+2, WIDTH-4, last+pitch/2+2, "#9EB2BF", .8)
    for j,t in enumerate(("All three seeds", "At least one seed")):
        y = last+23+j*17
        label(ax, 4, y, t, 9.2, "bold")
        for x, vals in zip(xs, freqs.values()):
            n = sum(k >= (3 if j==0 else 1) for k in vals)
            label(ax, x, y, str(n), 9.4, "bold", "center")
    line(ax, 3, last+51, WIDTH-4, last+51, "#9EB2BF", .7)
    save(fig,"fig2_pairs")


def leader_plot(ranks):
    fig, ax = sheet(384)
    x0, x1 = 197, 363
    pitch = 16.2
    for j,d in enumerate(DATA):
        top = j*191 + 9
        label(ax,3,top,f"({chr(97+j)})  {NAMES[d]}",10.3,"bold")
        label(ax, x0, top, "Resamples retaining the leader", 9.55,"bold")
        y0 = top+34
        for x,s,align in ((3,"Calibration","left"),(91,"Seed","center"),(116,"ECE leader","left")):
            label(ax,x,top+17,s,9.2,align=align,color=SUBTLE)
        for t in (0,25,50,75,100):
            x = x0+(x1-x0)*t/100
            label(ax,x,top+17,str(t)+"%",8.65,align="center",color=SUBTLE)
            line(ax,x,y0-.5*pitch,x,y0+8.5*pitch,GRID,.65)
        for k in (0,3,6,9):
            y=y0+(k-.5)*pitch
            line(ax,3,y,WIDTH-3,y,LINE if k not in (0,9) else "#A8BBC7",.65)
        for i,mode in enumerate(MODES):
            label(ax,3,y0+pitch*3*i,("Raw","Temperature","Isotonic")[i],9.05,"bold",color=COLORS[i])
            for k,s in enumerate(SEEDS):
                y = y0+pitch*(3*i+k)
                r = ranks[d,s,mode]
                value = r["same_ece_leader"]/10
                x=x0+(x1-x0)*value/100
                label(ax,91,y,str(s),9.1,align="center")
                label(ax,116,y,r["ece_leader"],9.1)
                line(ax,x0,y,x,y,COLORS[i],1.05)
                point(ax,x,y,i,5.3)
                label(ax,405,y,f"{value:.1f}%",9.05,"bold","right",COLORS[i])
    save(fig,"supplement_leaders")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=HERE.parent/"evidence"/"BINARY_V1")
    parser.add_argument("--scores-only",action="store_true",help="Rebuild only Figs. 1 and 2")
    args = parser.parse_args()
    records, stability = read_inputs(args.root,not args.scores_only)
    score_plot(records)
    pair_plot(records)
    if not args.scores_only:
        leader_plot(stability)

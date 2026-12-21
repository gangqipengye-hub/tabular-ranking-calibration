"""Rebuild Figures 1 and 2 and the supplementary leader plot from the six CPU reports.

Run from any directory. Supply --root to point to a separate BINARY_V1.
Every label, marker, line, and seed indicator is a vector object.
"""
import argparse
import itertools
import json
from pathlib import Path
from statistics import mean

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt

HERE = Path(__file__).resolve().parent
DATA = ("airlines", "higgs")
NAMES = {"airlines": "Airlines", "higgs": "HIGGS"}
SEEDS = (42, 102, 202)
MODES = ("raw", "temperature", "isotonic")
MODELS = ("XGBoost", "LightGBM", "CatBoost", "TabularMLP", "TabularResNet",
          "PLRResNet", "GPR-Net")
TITLES = ("Raw", "Temperature scaling", "Isotonic regression")
SHORT = ("Raw", "Temp.", "Iso.")
from plot_style import STYLE, INK, GRAY as SUBTLE, RULE as LINE, GUIDE as GRID, COLORS, marker
WIDTH = 409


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
    ax.plot([x], [y], **marker(i, size), zorder=4)


def save(fig, name):
    fig.savefig(HERE / (name + ".pdf"), format="pdf",
                metadata={"Creator": "Matplotlib", "CreationDate": None, "ModDate": None})
    plt.close(fig)


@mpl.rc_context(STYLE)
def score_plot(reports):
    fig, ax = sheet(279)
    for i, x in enumerate((74, 127, 249)):
        point(ax, x, 8, i)
        label(ax, x+8, 8, TITLES[i], 10.6)
    pitch = 29
    for k, model in enumerate(MODELS):
        label(ax, 77, 51 + pitch*k, model, 10.6, align="right")
    for panel, d in enumerate(DATA):
        left = (88, 257)[panel]
        right = left + 142
        maximum, step = [(6, 1), (15, 3)][panel]
        def xcoord(v):
            return left + v * (right-left)/maximum
        label(ax, left, 27, f"({chr(97+panel)})  {NAMES[d]}", 11.5)
        for tick in range(0, maximum+1, step):
            x = xcoord(tick)
            if tick and tick < maximum:
                line(ax, x, 37, x, 239, GRID, .42)
            line(ax, x, 239, x, 242, SUBTLE)
            label(ax, x, 251, str(tick), 10, align="center")
        line(ax,left,239,right,239,SUBTLE,.68)
        for k in (3,6):
            y = 36.5 + k*pitch
            line(ax, 4 if panel==0 else left, y, right, y, "#C3C5C7", .46)
        for k, model in enumerate(MODELS):
            for i, mode in enumerate(MODES):
                y = 51 + pitch*k + (i-1)*7.95
                vals = [1000*reports[d,s,mode]["metrics"][model]["ece15"] for s in SEEDS]
                assert 0 <= min(vals) <= max(vals) <= maximum
                x0, x1 = xcoord(min(vals)), xcoord(max(vals))
                line(ax, x0, y, x1, y, COLORS[i], .93)
                for x in [x0, x1]:
                    line(ax, x, y-1.95, x, y+1.95, COLORS[i], .78)
                point(ax, xcoord(mean(vals)), y, i, 5.2)
    label(ax, 243, 270, "15-bin ECE  ×  1,000", 10.85, align="center")
    save(fig, "supplement_scores")


@mpl.rc_context(STYLE)
def pair_plot(reports):
    pairs = list(itertools.combinations(MODELS, 2))
    freqs, membership = {}, {}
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
            membership[d,mode,seed] = reversed_set
            ref = z["logloss_vs_ece15"]
            assert ref["comparable"] == 21 and ref["reversals"] == len(reversed_set)
            assert {frozenset(p) for p in ref["reversed_pairs"]} == reversed_set
        freqs[d,mode] = [counter[p] for p in pairs]
    fig, ax = sheet(390)
    pitch, first = 13.25, 46
    xs = (169, 211, 253, 308, 350, 392)
    label(ax, 3, 28, "Model A", 10.4)
    label(ax, 76, 28, "Model B", 10.4)
    for k, d in enumerate(DATA):
        label(ax, xs[1+3*k]-3, 8, NAMES[d], 11.5, "normal", "center")
        line(ax, xs[3*k]-23, 17, xs[3*k+2]+16, 17, LINE, .64)
        for i, title in enumerate(SHORT):
            label(ax, xs[3*k+i]-3, 28, title, 10.3, "normal", "center")
    line(ax, 2, 37, WIDTH-2, 37, INK, .77)
    group = 0
    for j,(a,b) in enumerate(pairs):
        start = j == 0 or a != pairs[j-1][0]
        if j and start:
            group += 1
        y = first + j*pitch + group*4.1
        if start:
            label(ax, 3, y, a, 10.1)
            if j:
                line(ax, 2, y-pitch/2-2, WIDTH-2, y-pitch/2-2, GRID, .55)
        label(ax, 76, y, b, 10.1)
        for x, ((d,mode), vals) in zip(xs, freqs.items()):
            n = vals[j]
            track = [frozenset((a,b)) in membership[d,mode,s] for s in SEEDS]
            assert sum(track) == n
            for k, present in enumerate(track):
                ax.plot(x-15+k*6,y,marker="o",ms=3.85,linestyle="none",
                        mfc=COLORS[1] if present else "white",
                        mec=COLORS[1] if present else "#94979B",mew=.55)
            label(ax,x+8,y,str(n),10.2,"bold" if n==3 else "normal","center",
                  COLORS[1] if n==3 else (INK if n else "#66696C"))
    last = y
    line(ax, 2, last+10, WIDTH-2, last+10, INK, .65)
    for j,t in enumerate(("All three seeds", "At least one seed")):
        y = last+22+j*16
        label(ax, 3, y, t, 10.3)
        for x, vals in zip(xs, freqs.values()):
            n = sum(k >= (3 if j==0 else 1) for k in vals)
            label(ax, x-3, y, str(n), 10.4, "bold" if not j else "normal", "center")
    line(ax, 2, last+49, WIDTH-2, last+49, INK, .8)
    save(fig,"supplement_pairs")


@mpl.rc_context(STYLE)
def leader_plot(ranks):
    fig, ax = sheet(384)
    x0, x1 = 197, 363
    pitch = 16.2
    for j,d in enumerate(DATA):
        top = j*191 + 9
        label(ax,3,top,f"({chr(97+j)})  {NAMES[d]}",11.5,"normal")
        label(ax, x0, top, "Resamples retaining the leader", 10.5,"normal")
        y0 = top+34
        for x,s,align in ((3,"Calibration","left"),(91,"Seed","center"),(116,"ECE leader","left")):
            label(ax,x,top+17,s,9.2,align=align,color=SUBTLE)
        for t in (0,25,50,75,100):
            x = x0+(x1-x0)*t/100
            label(ax,x,top+17,str(t)+"%",9.7,align="center",color=SUBTLE)
            line(ax,x,y0-.5*pitch,x,y0+8.5*pitch,GRID,.45)
        for k in (0,3,6,9):
            y=y0+(k-.5)*pitch
            line(ax,3,y,WIDTH-3,y,LINE if k not in (0,9) else INK,.65)
        for i,mode in enumerate(MODES):
            label(ax,3,y0+pitch*3*i,("Raw","Temperature","Isotonic")[i],10,"normal",color=COLORS[i])
            for k,s in enumerate(SEEDS):
                y = y0+pitch*(3*i+k)
                r = ranks[d,s,mode]
                value = r["same_ece_leader"]/10
                x=x0+(x1-x0)*value/100
                label(ax,91,y,str(s),10,align="center")
                label(ax,116,y,r["ece_leader"],10)
                line(ax,x0,y,x,y,COLORS[i],1.05)
                point(ax,x,y,i,5.3)
                label(ax,405,y,f"{value:.1f}%",10,"normal","right",COLORS[i])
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

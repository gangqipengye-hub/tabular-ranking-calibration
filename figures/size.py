"""Figure 3. Holding model choices fixed while changing the evaluation sample."""

from pathlib import Path
import csv
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from plot_style import STYLE, INK, BLUE, GRAY, GUIDE, RULE, PAPER

HERE = Path(__file__).resolve().parent
W, H = 422, 248


def data():
    with (HERE.parent / "results/validation/size_cells.csv").open(
        encoding="utf8", newline=""
    ) as f:
        rows = [
            r
            for r in csv.DictReader(f)
            if r["eligible"] == "common" and r["direction"] == "both"
        ]
    assert len(rows) == 8
    for row in rows:
        assert (
            int(row["units"]) == 5000
            and int(row["valid"]) == {15: 9997, 20: 9919}[int(row["grid"])]
        )
    return sorted(rows, key=lambda r: (int(r["grid"]), -int(r["S"]), -int(r["V"])))


@mpl.rc_context(STYLE)
def main():
    fig = plt.figure(figsize=(W / 72, H / 72))

    def tx(x, y, s, fs=10, align="center", **kw):
        fig.text(x / W, y / H, s, fontsize=fs, ha=align, va="center", **kw)

    def line(y, color=GUIDE, lw=0.5):
        fig.add_artist(
            mpl.lines.Line2D(
                [0, 1], [y / H, y / H], transform=fig.transFigure, color=color, lw=lw
            )
        )

    for x, t in [
        (32, "Rows (k)"),
        (104, "Pass rate (%)"),
        (211, "Difference (pp)"),
        (312, "C − L (pp)"),
        (394, "Extra loss"),
    ]:
        tx(x, 238, t, 10.5, fontweight="bold")
    for x, t in [
        (14, "S"),
        (48, "V"),
        (87, "C"),
        (122, "L"),
        (312, "(MCSE)"),
        (394, "(nats)"),
    ]:
        tx(x, 224, t, 9.8)
    ax = fig.add_axes([152 / W, 24 / H, 117 / W, 192 / H])
    ax.set(xlim=(-3.2, 17.4), ylim=(24, 216), xticks=[0, 5, 10, 15], yticks=[])
    ax.spines["left"].set_visible(False)
    ax.tick_params(labelsize=9, pad=3)
    ax.axvline(0, color=GRAY, lw=0.75, zorder=0)
    for x in (5, 10, 15):
        ax.axvline(x, color=GUIDE, lw=0.4, zorder=0)
    line(215, GRAY, 0.65)
    for y, g, n in [(204, 15, "9,997"), (108, 20, "9,919")]:
        tx(2, y, f"{g} bins", 10.6, "left", fontweight="bold")
        tx(145, y, f"{n} matched pairs", 9.45, "right", color=GRAY)
    for y in (162, 66):
        line(y)
    line(119, GRAY, 0.6)
    line(24, GRAY, 0.65)
    for i, r in enumerate(data()):
        y = [186, 170, 153, 137, 90, 74, 57, 41][i]
        c = BLUE if int(r["S"]) == 250000 else INK
        tx(14, y, str(int(r["S"]) // 1000), color=c)
        tx(48, y, str(int(r["V"]) // 1000), color=c)
        for x, key in [(99, "pct"), (135, "baseline_pct")]:
            tx(x, y, f"{float(r[key]):.2f}", 10, "right", color=c)
        d, se = float(r["delta_pp"]), float(r["mcse_pp"])
        ax.errorbar(
            d,
            y,
            xerr=se,
            fmt="o" if i % 2 == 0 else "s",
            color=c,
            markersize=3.6,
            elinewidth=1.0,
            capsize=2.7,
            capthick=0.85,
            mec=c,
            markeredgewidth=0.8,
            mfc=c if i % 2 == 0 else PAPER,
        )
        tx(308, y, f"{d:+.2f}".replace("-", "−"), 10, "right", color=c)
        tx(313, y, f"({se:.2f})", 9.65, "left", color=c)
        tx(418, y, f"{float(r['delta_loss']):.6f}", 10, "right", color=c)
    fig.savefig(
        HERE / "fig3_size.pdf",
        metadata={"Creator": "Matplotlib", "CreationDate": None, "ModDate": None},
    )
    plt.close(fig)


if __name__ == "__main__":
    main()

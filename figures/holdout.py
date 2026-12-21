"""Figure 2. Evaluation on disjoint halves after applying the rule to selection rows."""

from pathlib import Path
import csv
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
import numpy as np
from plot_style import STYLE, INK, BLUE, GRAY, GUIDE, RULE, PAPER

HERE = Path(__file__).resolve().parent
W, H = 409, 189


def series():
    with (HERE.parent / "results/holdout/limits.csv").open(encoding="utf8") as f:
        records = [
            r
            for r in csv.DictReader(f)
            if r["task"] == "higgs"
            and r["candidates"] == "7"
            and r["design"] == "halves"
        ]
    for k in ("20", "15"):
        a = sorted(
            (r for r in records if r["bins"] == k), key=lambda r: float(r["cap"])
        )
        assert len(a) == 41
        x = np.array([float(r["cap"]) for r in a]) * 1000
        assert np.allclose(x, np.arange(380, 421) / 100)
        cost = np.array([float(r["delta_loss"]) for r in a]) * 1000
        delta = np.array(
            [
                100
                * (int(r["passed"]) - int(r["loss_only_pass_matched"]))
                / int(r["selected"])
                for r in a
            ]
        )
        assert all(int(r["selected"]) in (999, 1000) for r in a)
        yield x, cost, delta


@mpl.rc_context(STYLE)
def main():
    data = list(series())
    with (HERE.parent / "results/validation/policies.csv").open(
        encoding="utf8"
    ) as stream:
        values = {
            r["grid"]: r
            for r in csv.DictReader(stream)
            if (r["task"], r["pool"], r["direction"], r["fit"])
            == ("higgs", "raw", "forward", "mean")
        }
    fig = plt.figure(figsize=(W / 72, H / 72))
    axes = [fig.add_axes([x / W, 37 / H, 160 / W, 108 / H]) for x in (26, 236)]
    leg = []
    for i, (ax, xpos, title) in enumerate(
        zip(
            axes,
            (2, 205),
            (r"Extra log loss ($\times\,10^{-3}$)", "Change in pass rate (pp)"),
        )
    ):
        fig.text(xpos / W, 172 / H, ("(a)", "(b)")[i], fontsize=11.3, fontweight="bold")
        fig.text((xpos + 17) / W, 172 / H, title, fontsize=11.3)
        ax.set(xlim=(3.79, 4.21), xticks=np.arange(38, 43) / 10)
        ax.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
        ax.set_xlabel(r"ECE limit ($\times\,10^{-3}$)", labelpad=2)
        ax.tick_params(axis="both", pad=3)
        if i:
            ax.set(ylim=(-5, 20), yticks=[-5, 0, 5, 10, 15, 20])
            ax.axhline(0, color=GRAY, lw=0.68, zorder=0)
        else:
            ax.set(ylim=(0, 5), yticks=np.arange(6))
        ax.axvline(4.0, color=RULE, ls=(0, (2, 2)), lw=0.65, zorder=0)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=GUIDE, linewidth=0.4)
        for j, (color, style, mkr, lab) in enumerate(
            [(BLUE, "-", "o", "20 bins"), (INK, (0, (4, 1.7)), "s", "15 bins")]
        ):
            x, y = data[j][0], data[j][i + 1]
            (artist,) = ax.plot(
                x,
                y,
                color=color,
                ls=style,
                lw=1.25,
                marker=mkr,
                ms=4.6,
                markevery=[20],
                mec=color,
                mew=0.78,
                mfc=PAPER if j else color,
                label=lab,
            )
            row = values[("20", "15")[j]]
            se = float(row["mcse_pp"]) if i else 1000 * float(row["mcse_loss"])
            assert (
                abs(
                    y[20]
                    - (float(row["delta_pp"]) if i else 1000 * float(row["delta_loss"]))
                )
                < 1e-8
            )
            ax.errorbar(
                x[20],
                y[20],
                yerr=se,
                fmt="none",
                color=color,
                capsize=3.25,
                elinewidth=1.1,
                capthick=1.05,
                zorder=1.9,
            )
            if not i:
                leg.append(artist)
    fig.legend(
        handles=leg,
        loc="center",
        bbox_to_anchor=(0.5, 157 / H),
        ncol=2,
        handlelength=2.1,
        handletextpad=0.55,
        columnspacing=1.7,
        borderaxespad=0,
        fontsize=10,
    )
    fig.savefig(
        HERE / "fig2_holdout.pdf",
        metadata={"Creator": "Matplotlib", "CreationDate": None, "ModDate": None},
    )
    plt.close(fig)


if __name__ == "__main__":
    main()

"""First article figure. All positions and counts come from decision_costs.py."""
from pathlib import Path
import csv

import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from plot_style import STYLE, INK, BLUE, RULE, PAPER, GUIDE, GRAY

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "results/selection_costs"


def table(file):
    with (DATA / (file + ".csv")).open(encoding="utf8") as handle:
        return list(csv.DictReader(handle))


def panel(fig, x, y, label, description):
    fig.text(x / 409, y / 309, label, ha="left", va="baseline",
             fontsize=11.1, fontweight="bold")
    fig.text((x+16) / 409, y / 309, description, ha="left", va="baseline",
             fontsize=11.1)


def axes(fig, x, y, width, height):
    return fig.add_axes([x/409, y/309, width/409, height/309])


def intervals(fig):
    panel(fig, 3, 295, "(a)", "Which classifier meets the limit at the lowest loss?")
    ax = axes(fig, 54, 230, 342, 54)
    ax.set(xlim=(2.,5.2),ylim=(-.53,1.53))
    part = [r for r in table("intervals") if r["candidates"]=="7" and r["bins"]=="20"
            and r["draw"] in ("0","1")]
    assert len(part)==6
    fill = {"GPR-Net":"#E6E7E8", "PLRResNet":"#CCDEE9", "TabularResNet":"#F8F9F9"}
    for r in part:
        left = float(r["lower_inclusive"])*1000
        right = min(5.2,float(r["upper_exclusive"])*1000)
        y = 1-int(r["draw"])
        model = r["candidate"].split("/")[0]
        ax.barh(y,right-left,height=.63,left=left,color=fill[model],
                edgecolor=GRAY,linewidth=.55)
        mid = (left+right)*.5
        # Keep the two labels off the common vertical limit.
        if r["draw"]=="1" and model=="PLRResNet":
            mid = (left+4)*.5
        if r["draw"]=="0" and model=="TabularResNet":
            mid = (4+right)*.5
        ax.text(mid,y,model,va="center",ha="center",fontsize=9.45)
    ax.axvline(4.,linestyle=(0,(3,2)),lw=1.1,color=BLUE)
    ax.set_yticks([0,1],["Draw 1","Original"])
    ax.tick_params(axis="y",length=0,pad=6)
    ax.set_xticks(np.arange(2,5.1,.5))
    ax.spines["left"].set_visible(False)
    ax.set_xlabel(r"Mean ECE limit ($\times 10^{-3}$)",labelpad=3)


def limits(fig):
    panel(fig, 3, 182, "(b)", "Sensitivity to the limit")
    ax=axes(fig,39,38,146,128)
    ax.set(xlim=(3.79,4.21),ylim=(0,700))
    ax.set_yticks([0,200,400,600])
    ax.set_xticks([3.8,3.9,4.0,4.1,4.2])
    ax.grid(axis="y",lw=.38,color=GUIDE)
    ax.axvline(4.,color=RULE,lw=.65,ls=(0,(3,2)))
    for g,color,line,label_x,label_y in [(20,BLUE,"-",3.915,618),(15,INK,"--",3.90,242)]:
        r=[q for q in table("limits") if int(q["bins"])==g and q["candidates"]=="7"]
        x=np.array([float(q["cap"])*1000 for q in r])
        y=np.array([int(q["other_classifier"]) for q in r])
        assert len(y)==41 and x[20]==4. and y[20]=={15:276,20:441}[g]
        ax.plot(x,y,linestyle=line,lw=1.35,color=color)
        ax.plot([4.],[y[20]],marker="o",ms=4.6,mfc=color,mec=PAPER,mew=.6)
        ax.text(label_x,label_y,str(g)+" bins",ha="center",color=color,fontsize=9.8)
    ax.set_xlabel(r"Mean ECE limit ($\times 10^{-3}$)",labelpad=3)
    ax.set_ylabel("Changes per 1,000 draws",labelpad=4)


def deltas(fig):
    panel(fig,211,182,"(c)","Cost of a change")
    ax=axes(fig,242,38,157,128)
    ax.set(xlim=(0,17),ylim=(0,2.55))
    ax.set_yticks([0,.5,1,1.5,2,2.5])
    ax.set_xticks([0,4,8,12,16])
    rows=[r for r in table("switches") if r["bins"]=="20"]
    assert len(rows)==441
    for model,marker,color,lx,ly in [
        ("PLRResNet","o",BLUE,1.9,1.68),
        ("TabularMLP","s",INK,8.3,.76),
        ("GPR-Net","^",GRAY,10.65,2.23)]:
        q=[r for r in rows if r["choice"]==model+"/raw"]
        x,y=np.array([[float(r["loss_increase"]),float(r["ece_decrease"])] for r in q]).T*1000
        assert np.min(x)>0 and np.max(x)<17 and np.min(y)>0 and np.max(y)<2.55
        if marker=="o":
            ax.scatter(x,y,marker=marker,s=6,c=color,alpha=.50,linewidths=0)
        else:
            ax.scatter(x,y,marker=marker,s=8,facecolor="none",edgecolor=color,linewidths=.52)
        ha="left" if marker=="o" else "center"
        ax.text(lx,ly,model+"\n("+str(len(q))+")",ha=ha,va="center",
                linespacing=1.05,fontsize=9.2,color=color)
    ax.set_xlabel(r"Increase in log loss ($\times 10^{-3}$)",labelpad=3)
    ax.set_ylabel(r"Decrease in ECE ($\times 10^{-3}$)",labelpad=3)


@mpl.rc_context(STYLE)
def main():
    fig=plt.figure(figsize=(409/72,309/72))
    intervals(fig)
    limits(fig)
    deltas(fig)
    fig.savefig(HERE/"fig1_choice.pdf",
                metadata={"Creator":"Matplotlib","CreationDate":None,"ModDate":None})
    plt.close(fig)


if __name__=="__main__":
    main()

"""Rebuild Figs. 4-6 from the audited CPU reports and the loss clipping table."""
import csv,json,argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

HERE=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument('--root',type=Path,default=HERE.parent/'evidence/BINARY_V1')
root=parser.parse_args().root
from plot_style import (INK as ink, GRAY, GUIDE as grid, COLORS as colors, STYLE,
                        marker, scatter_style)
datasets=['airlines','higgs']
seeds=[42,102,202]
modes=['raw','temperature','isotonic']
names=['Raw','Temperature','Isotonic']
def load(d,s):
    return json.loads((root/d/str(s)/'bootstrap_1000.json').read_bytes())
def save(fig,name):
    fig.savefig(HERE/(name+'.pdf'),metadata={'CreationDate':None,'ModDate':None})
    plt.close(fig)
def legend(fig,which,pos):
    handles=[Line2D([0],[0],**marker(i),label=names[i]) for i in which]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.54,pos),ncol=len(which),
        frameon=False,handletextpad=.45,columnspacing=1.7,borderaxespad=0,handlelength=.9)

@matplotlib.rc_context(STYLE)
def prior():
    fig,axs=plt.subplots(1,2,figsize=(5.68,3.78),sharey=True)
    fig.subplots_adjust(left=.239,right=.978,top=.89,bottom=.168,wspace=.19)
    for k,(d,ax) in enumerate(zip(datasets,axs)):
        ax.set_title(['(a)  Airlines','(b)  HIGGS'][k],loc='center',pad=9)
        ax.axvline(0,color=ink,lw=.8,ls=(0,(3,2)),zorder=1)
        ax.set_xlim([(-5,1.7),(-12,2.5)][k])
        ax.set_xticks([[-4,-2,0],[-12,-8,-4,0]][k])
        ax.tick_params(axis='y',length=0,pad=4)
        ax.set_axisbelow(True)
        ax.grid(axis='x',lw=.42,color=grid)
        if not k:
            fig.text(.01,.923,'Calibration',fontsize=10,color=GRAY)
            fig.text(.211,.923,'Seed',fontsize=10,ha='center',color=GRAY)
        ax.spines['left'].set_visible(False)
        ax.set_ylim(-.55,10.5)
        ax.set_yticks([10,9,8,6,5,4,2,1,0],seeds*3)
        for j,mode in enumerate(modes):
            ctr=9-4*j
            if not k:
                ax.text(-.68,ctr,names[j],transform=ax.get_yaxis_transform(),ha='left',
                        va='center',fontsize=10.4,color=ink)
            if j<2:ax.axhline(ctr-2,color=grid,lw=.65)
            for i,seed in enumerate(seeds):
                x,=[v for v in load(d,seed)['bootstrap']['intervals'] if v['a']=='GPR-Net' and v['b']=='OOF-XGBoost-Ens' and v['mode_a']==v['mode_b']==mode]
                mid=x['estimate']*1000
                lo,hi=np.array(x['ci95'])*1000
                y=ctr+1-i
                ax.hlines(y,lo,hi,lw=1.05,color=colors[j])
                ax.vlines([lo,hi],y-.13,y+.13,lw=.8,color=colors[j])
                ax.plot(mid,y,**marker(j,5.6))
    fig.text(.604,.026,'ECE difference  ×  1,000  (GPR-Net minus prior)',ha='center',fontsize=10.6)
    save(fig,'fig4_prior')


@matplotlib.rc_context(STYLE)
def changes():
    rows=list(csv.DictReader((root/'clipping.csv').open('r',encoding='utf8')))
    fig,axs=plt.subplots(1,2,figsize=(5.68,3.72),sharey=True)
    fig.subplots_adjust(left=.134,right=.978,top=.80,bottom=.168,wspace=.132)
    for k,(d,ax) in enumerate(zip(datasets,axs)):
        ax.set_title(['(a)  Airlines','(b)  HIGGS'][k],loc='left',pad=9)
        ax.tick_params(labelsize=9.9)
        ax.set_axisbelow(True)
        ax.set_xlim(-1.12,.84)
        ax.set_ylim(-12.4,2.1)
        ax.set_yticks([-12,-10,-8,-6,-4,-2,0,2])
        ax.set_xticks([-1,-.5,0,.5])
        ax.axvspan(0,.84,ymin=0,ymax=12.4/14.5,facecolor='#F0F1F2',edgecolor='none',zorder=-3)
        ax.axvline(0,lw=.68,color=GRAY,zorder=1.3)
        ax.axhline(0,lw=.68,color=GRAY,zorder=1.3)
        tradeoffs = {}
        def pool(m):
            return {(r['model'],r['seed']):r for r in rows if r['dataset']==d and float(r['eps'])==1e-15 and r['mode']==m}
        raw=pool('raw')
        for j in [2,1]:
            pts=pool(modes[j])
            assert len(pts)==21
            x,y=[[(float(raw[i][key])-float(r[key]))*(-1000) for i,r in pts.items()] for key in ['loss','ece']]
            assert min(x)>-1.12 and max(x)<.84 and min(y)>-12.4 and max(y)<2.1
            ax.scatter(x,y,**scatter_style(j, 24),zorder=4-j)
            tradeoffs[j] = sum(u>0 and v<0 for u,v in zip(x,y))
        assert (tradeoffs[1],tradeoffs[2]) == (0,(16,7)[k])
        for j, yc in [(1,-9.7),(2,-10.95)]:
            ax.text(.078,yc,('Temp.' if j==1 else 'Isotonic'),fontsize=9.3,
                    color=ink,ha='left',va='center')
            ax.text(.78,yc,f'{tradeoffs[j]}/21',fontsize=9.3,color=ink,ha='right',va='center')
    axs[0].set_ylabel('Change in ECE  ×  1,000',fontsize=10.6)
    fig.text(.555,.031,'Change in log loss  ×  1,000',ha='center',fontsize=10.6)
    legend(fig,[1,2],.90)
    save(fig,'fig5_score_changes')


@matplotlib.rc_context(STYLE)
def counts():
    fig,axs=plt.subplots(1,2,figsize=(5.68,3.15),gridspec_kw={'width_ratios':[1.42,1]})
    fig.subplots_adjust(left=.135,right=.986,bottom=.19,top=.864,wspace=.285)
    s=load('airlines',42)['modes']['raw']['metrics']
    a,b=axs
    a.set_title('(a)  Errors by probability bin',loc='left',pad=10)
    b.set_title('(b)  Net error',loc='left',pad=10)
    for ax in axs:
        ax.axhline(0,color=GRAY,lw=.48,zorder=.8)
        ax.tick_params(labelsize=9.85)
        ax.set_axisbelow(True)
        ax.grid(axis='y',lw=.43,color=grid)
    # A fixed left/right order and contrasting lightness distinguish the series.
    # Omit edge strokes to keep empty bins at zero height.
    styles=[dict(facecolor='#2B3034',edgecolor='none',linewidth=0),
            dict(facecolor='#668EAD',edgecolor='none',linewidth=0)]
    for j,m in enumerate(['XGBoost','GPR-Net']):
        a.bar(np.arange(1,16)+.2*(j*2-1),s[m]['bin_errors'],width=.40,label=m,**styles[j])
        vals=[load('airlines',seed)['modes']['raw']['metrics'][m]['signed_count'] for seed in seeds]
        b.bar(np.arange(3)+.174*(j*2-1),vals,width=.34,**styles[j])
    a.set_xlim(.2,15.8)
    a.set_xticks([1,3,5,7,9,11,13,15])
    a.set_yticks([-500,-250,0,250,500,750])
    a.set_ylim(-545,790)
    a.set_xlabel('Bin number at seed 42')
    a.set_ylabel('Predicted minus observed delays')
    b.set_ylim(-226,8)
    b.set_yticks([0,-50,-100,-150,-200])
    b.set_xticks([0,1,2],[str(x) for x in seeds])
    b.set_xlabel('Training seed')
    # The last few bars are fractions of a point high at print size. Keep
    # the linear scale and tabulate the signed errors beside the legend.
    # Membership comes from the bin counts, never the rounded bar heights.
    a.add_patch(matplotlib.patches.Rectangle((.305,.49),.695,.505,transform=a.transAxes,
                zorder=1.9,facecolor="white",edgecolor="none"))
    a.text(.365,.941,"Bin",ha="center",va="center",transform=a.transAxes,fontsize=9.7)
    for i in range(9,15):
        a.text(.365,.858-.067*(i-9),str(i+1),ha="center",va="center",
               transform=a.transAxes,fontsize=9.3)
    for j,m in enumerate(("XGBoost","GPR-Net")):
        x=.695+.298*j
        a.text(x,.941,m,ha="right",va="center",transform=a.transAxes,fontsize=9.7)
        a.add_patch(matplotlib.patches.Rectangle((x-.263,.921),.047,.043,
                    transform=a.transAxes,zorder=2,**styles[j]))
        for i in range(9,15):
            observed=s[m]["bin_counts"][i]
            error=s[m]["bin_errors"][i]
            value=f"{error:+.2f}".replace("-", "−") if observed else "—"
            a.text(x-.032,.858-.067*(i-9),value,ha="right",va="center",
                   transform=a.transAxes,fontsize=9.3)
    a.plot([.32,1],[.903,.903],lw=.52,color=GRAY,transform=a.transAxes)
    save(fig,'fig6_cancellation')
if __name__=='__main__':prior();changes();counts()

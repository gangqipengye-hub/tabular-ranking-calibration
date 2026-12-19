"""Rebuild Figs. 4-6 from the audited CPU reports and the loss clipping table."""
import csv,json,argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator
from matplotlib.lines import Line2D
import numpy as np

HERE=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument('--root',type=Path,default=HERE.parent/'evidence/BINARY_V1')
root=parser.parse_args().root
plt.rcParams.update({'pdf.fonttype':42,'ps.fonttype':42,'font.family':'DejaVu Sans',
    'font.size':9,'axes.labelsize':9,'axes.titlesize':10,'axes.titleweight':'bold',
    'axes.spines.right':False,'axes.spines.top':False,'axes.linewidth':.6,
    'xtick.labelsize':8.4,'ytick.labelsize':8.4,'xtick.major.width':.55,'ytick.major.width':.55,
    'axes.edgecolor':'#8393a0','text.color':'#183449','axes.labelcolor':'#183449',
    'xtick.color':'#183449','ytick.color':'#183449'})
datasets=['airlines','higgs']
seeds=[42,102,202]
modes=['raw','temperature','isotonic']
names=['Raw','Temperature','Isotonic']
colors=['#4166AD','#007F79','#BB552A']
symbols=['o','s','^']
ink='#183449'
grid='#d9e1e6'
def load(d,s):
    return json.loads((root/d/str(s)/'bootstrap_1000.json').read_bytes())
def save(fig,name):
    fig.savefig(HERE/(name+'.pdf'),metadata={'CreationDate':None,'ModDate':None})
    plt.close(fig)
def legend(fig,which,pos):
    handles=[Line2D([0],[0],color=colors[i],lw=0,marker=symbols[i],ms=5,label=names[i]) for i in which]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.54,pos),ncol=len(which),
        frameon=False,handletextpad=.45,columnspacing=1.7,borderaxespad=0,handlelength=.9)

def prior():
    fig,axs=plt.subplots(1,2,figsize=(5.68,3.78),sharey=True)
    fig.subplots_adjust(left=.235,right=.962,top=.896,bottom=.245,wspace=.18)
    for k,(d,ax) in enumerate(zip(datasets,axs)):
        ax.set_title(['Airlines','HIGGS'][k],loc='left',pad=8)
        ax.axvline(0,color=ink,lw=.8,ls=(0,(3,2)),zorder=1)
        ax.set_xlim([(-5,1.7),(-12,2.5)][k])
        ax.set_xticks([[-4,-2,0],[-12,-8,-4,0]][k])
        ax.tick_params(axis='y',length=0,pad=4)
        ax.grid(axis='x',lw=.5,color=grid,zorder=0)
        ax.spines['left'].set_visible(False)
        ax.set_ylim(-.55,10.5)
        ax.set_yticks([10,9,8,6,5,4,2,1,0],seeds*3)
        for j,mode in enumerate(modes):
            ctr=9-4*j
            if not k:ax.text(-.25,ctr,['Raw','Temp.','Isotonic'][j],transform=ax.get_yaxis_transform(),ha='right',va='center',fontsize=8.6,fontweight='bold',color=colors[j])
            if j<2:ax.axhline(ctr-2,color=grid,lw=.65)
            for i,seed in enumerate(seeds):
                x,=[v for v in load(d,seed)['bootstrap']['intervals'] if v['a']=='GPR-Net' and v['b']=='OOF-XGBoost-Ens' and v['mode_a']==v['mode_b']==mode]
                mid=x['estimate']*1000
                lo,hi=np.array(x['ci95'])*1000
                y=ctr+1-i
                ax.hlines(y,lo,hi,lw=1.35,color=colors[j])
                ax.vlines([lo,hi],y-.13,y+.13,lw=.8,color=colors[j])
                ax.plot(mid,y,marker=symbols[j],ms=5,color=colors[j],mec='white',mew=.4)
    fig.text(.59,.096,'ECE difference × 1,000  (GPR-Net minus prior)',ha='center',fontsize=9)
    fig.text(.59,.028,'Lower for GPR-Net  ←  0  →  Lower for the prior',ha='center',fontsize=8.5)
    save(fig,'fig4_prior')

def changes():
    rows=list(csv.DictReader((root/'clipping.csv').open('r',encoding='utf8')))
    fig,axs=plt.subplots(1,2,figsize=(5.68,3.72),sharey=True)
    fig.subplots_adjust(left=.15,right=.973,top=.776,bottom=.185,wspace=.095)
    for k,(d,ax) in enumerate(zip(datasets,axs)):
        ax.set_title(['Airlines','HIGGS'][k],loc='left',pad=8)
        ax.tick_params(labelsize=9)
        ax.set_axisbelow(True)
        ax.set_xlim(-1.12,.84)
        ax.set_ylim(-12.4,2.1)
        ax.set_yticks([-10,-8,-6,-4,-2,0,2])
        ax.set_xticks([-1,-.5,0,.5])
        ax.axvspan(0,.84,ymin=0,ymax=12.4/14.5,color='#fcf0e9',zorder=-3)
        ax.grid(lw=.52,color=grid,zorder=-2)
        ax.axvline(0,lw=.8,color=ink,zorder=1.3)
        ax.axhline(0,lw=.8,color=ink,zorder=1.3)
        def pool(m):
            return {(r['model'],r['seed']):r for r in rows if r['dataset']==d and float(r['eps'])==1e-15 and r['mode']==m}
        raw=pool('raw')
        for j in [2,1]:
            pts=pool(modes[j])
            assert len(pts)==21
            x,y=[[(float(raw[i][key])-float(r[key]))*(-1000) for i,r in pts.items()] for key in ['loss','ece']]
            assert min(x)>-1.12 and max(x)<.84 and min(y)>-12.4 and max(y)<2.1
            ax.scatter(x,y,c=colors[j],s=25 if j==1 else 34,marker=symbols[j],edgecolors='white',linewidths=.42,alpha=.88,zorder=4-j)
        ax.text(.42,-11.65,'Lower ECE\nHigher loss',fontsize=9.2,color='#813719',ha='center',va='bottom',
                bbox={'facecolor':'#fcf0e9','edgecolor':'none','pad':1.5})
    axs[0].set_ylabel('Change in ECE × 1,000',fontsize=9.5)
    fig.text(.565,.045,'Change in log loss × 1,000',ha='center',fontsize=9.5)
    legend(fig,[1,2],.89)
    save(fig,'fig5_score_changes')

@matplotlib.rc_context({'hatch.linewidth':.62,'axes.labelsize':9.5})
def counts():
    fig,axs=plt.subplots(1,2,figsize=(5.68,3.15),gridspec_kw={'width_ratios':[1.22,1]})
    fig.subplots_adjust(left=.152,right=.979,bottom=.225,top=.851,wspace=.30)
    s=load('airlines',42)['modes']['raw']['metrics']
    a,b=axs
    a.set_title('Errors by risk bin',loc='left',pad=9)
    b.set_title('Net error by seed',loc='left',pad=9)
    for ax in axs:
        ax.axhline(0,color=ink,lw=.8)
        ax.tick_params(labelsize=9)
        ax.set_axisbelow(True)
        ax.grid(axis='y',lw=.55,color=grid)
    # Distinct fills and a vector hatch keep the series identifiable in grayscale.
    # No edge stroke, so an empty bin cannot appear as a short bar.
    styles=[dict(facecolor=colors[0],edgecolor='none',linewidth=0),
            dict(facecolor='#f9ceae',edgecolor='#a4411d',hatch='////',linewidth=0)]
    for j,m in enumerate(['XGBoost','GPR-Net']):
        a.bar(np.arange(1,16)+.2*(j*2-1),s[m]['bin_errors'],width=.40,label=m,**styles[j])
        vals=[load('airlines',seed)['modes']['raw']['metrics'][m]['signed_count'] for seed in seeds]
        b.bar(np.arange(3)+.174*(j*2-1),vals,width=.34,**styles[j])
    a.set_xlim(.2,15.8)
    a.set_xticks([1,3,5,7,9,11,13,15])
    a.set_yticks([-500,-250,0,250,500,750])
    a.set_ylim(-545,790)
    a.set_xlabel('Probability bin at seed 42')
    a.set_ylabel('Predicted minus observed delays')
    b.set_ylim(-220,8)
    b.set_xticks([0,1,2],[str(x) for x in seeds])
    b.set_xlabel('Training seed')
    a.legend(frameon=False,fontsize=9.2,loc='upper right',handlelength=1.25,handletextpad=.5)
    save(fig,'fig6_cancellation')
if __name__=='__main__':prior();changes();counts()

"""Generate desktop report figures with Windows Python."""
import csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path('results/forecast')
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
    'axes.edgecolor':'#bbbbbb','axes.titleweight':'bold','axes.titlelocation':'left',
    'text.color':'#192d40','xtick.color':'#435765','ytick.color':'#435765','font.size':10})
colors=['#087969','#b94724','#365cab','#89519c','#ad731e','#376167','#3c8ba5','#950055']
def setup(ax):
    ax.grid(axis='y',alpha=.23)
    ax.set_axisbelow(True)
    ax.tick_params(length=0,pad=6)
def save(fig,name,title,sub):
    fig.suptitle(title,x=.055,y=.98,ha='left',fontsize=16,fontweight='bold')
    fig.text(.055,.89,sub,fontsize=10)
    fig.tight_layout(rect=(.02,.01,.99,.87),w_pad=2)
    fig.savefig(root/(name+'.png'),dpi=160)
    plt.close(fig)
with (root/'trajectories.csv').open() as f:trace=list(csv.DictReader(f))
fig,axs=plt.subplots(1,3,figsize=(12,4.7))
for ax,(key,title) in zip(axs,[('compute','Disagreement accuracy'),('key_support','Key preference, logits'),('pre','After averaging before MLP')]):
    setup(ax)
    ax.set_title(title,pad=12)
    for j,s in enumerate(['479','487','499']):
        rows=[r for r in trace if r['seed']==s and r['label']=='perfect']
        ax.plot([int(r['step']) for r in rows],[float(r[key]) for r in rows],'.-',color=colors[j],label=s,lw=2)
    ax.set_xlabel('Shortcut updates')
    if key!='key_support':ax.set_ylim(-.035,1.04)
axs[0].legend(frameon=False)
save(fig,'onset','The same shortcut produces different failure trajectories',
     'Exploratory modulo 53 seeds  •  Reversed badge, development split  •  Averaging requires multiple keys')
with (root/'endpoints.csv').open() as f:end=list(csv.DictReader(f))
fig,axs=plt.subplots(1,2,figsize=(11,5))
for ax,comp in zip(axs,[False,True]):
    setup(ax)
    rows=[r for r in end if r['qual']=='1' and r['step']=='800' and r['split']=='test' and (int(r['seed'])>=700)==comp and float(r['drop'])>=.20]
    seeds=sorted(set(r['seed'] for r in rows))
    ax.set_title(('Composition' if comp else 'Modulo 53')+f'   /   {len(seeds)} seeds, {len(rows)} forks',pad=10)
    ax.set_ylim(-.03,1.04)
    ax.set_xticks(range(6),['None','1','2','4','8','Full'])
    ax.set_xlabel('Correction rank')
    if not rows:
        ax.text(.5,.5,'No eligible declines',transform=ax.transAxes,ha='center')
        continue
    for j,(key,label) in enumerate([('r','Key removal'),('teacher','Parent target'),('random','Random'),('shuffle','Shuffled')]):
        vals=np.array([[np.mean([float(r[k]) for r in rows if r['seed']==s]) for k in ['base']+[key+str(a) for a in (1,2,4,8,64)]] for s in seeds])
        ax.plot(vals.mean(0),'o-',lw=2,ms=4,color=colors[j],label=label)
        if j==0:
            for v in vals:ax.plot(v,color=colors[0],alpha=.23,lw=1)
    ax.legend(frameon=False,fontsize=8)
axs[0].set_ylabel('Computation accuracy')
save(fig,'rank','Recovery at update 800 on held-out inputs',
     'Qualified parents with a ≥20 point decline  •  Seed means, thin lines show individual seeds  •  Lookup checked separately')

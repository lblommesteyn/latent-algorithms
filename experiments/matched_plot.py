import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .matched_report import *
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
    'axes.edgecolor':'#bbc9d0','axes.titleweight':'bold','axes.titlelocation':'left',
    'text.color':'#1c3248','xtick.color':'#456070','ytick.color':'#456070','font.size':10})
colors=['#15746c','#b04a26','#3759ab','#6d5394','#687d88']
def setup(ax):
    ax.grid(axis='y',alpha=.23)
    ax.set_axisbelow(True)
    ax.tick_params(length=0,pad=6)
    ax.set_ylim(-2,103)
def save(fig,name,title,sub):
    fig.suptitle(title,x=.055,y=.98,ha='left',fontsize=16,fontweight='bold')
    fig.text(.055,.888,sub,fontsize=10)
    fig.tight_layout(rect=(.02,.01,.99,.86),w_pad=2)
    fig.savefig(base/(name+'.png'),dpi=165)
    plt.close(fig)
surv=list(csv.DictReader(open(base/'survival.csv')))
def vals(label,metric):
    return np.array([100*float(v[metric]) for v in surv if v['stage']==label and v['qualified']=='True'])
fig,axs=plt.subplots(1,2,figsize=(11,5))
for ax in axs:setup(ax)
for i,(key,title) in enumerate([('compute','End-to-end'),('DP_aligned','Transfer into parent'),('DD_raw','Transfer into descendant')]):
    matrix=np.stack([vals(k,key) for k in ['complete','end']])
    axs[0].plot([0,1],matrix.mean(1),'.-',color=colors[i],lw=2,ms=12,label=title)
    if i==1:axs[0].plot([0,1],matrix,color=colors[i],alpha=.25,lw=1)
axs[0].set_xticks([0,1],['First takeover','Update 1,600'])
axs[0].set_xlim(-.15,1.15)
axs[0].set_ylabel('Accuracy (%)')
axs[0].legend(loc='upper right',frameon=False,fontsize=9)
axs[0].set_title('How long does the signal survive?')
for i,key in enumerate(['continued','decay']):
    for j,metric in enumerate(['compute','DP_aligned']):
        a=vals(key,metric)
        x=i+(j-.5)*.3
        axs[1].bar(x,a.mean(),width=.28,color=colors[j],alpha=.8,label=['End-to-end','Transfer into parent'][j] if i==0 else None)
        axs[1].scatter(x+np.linspace(-.055,.055,len(a)),a,s=15,color='#142e43',zorder=3)
        axs[1].text(x,max(a)+3,f'{a.mean():.1f}%',ha='center')
axs[1].set_xticks([0,1],['Decay 0.8','Decay 0.05'])
axs[1].set_title('Paired continuation to update 1,600')
axs[1].legend(loc='upper left',frameon=False,fontsize=9)
save(fig,'survival','Identical failure can hide different intermediate computations',
    'Five qualified permutation seeds   /   Thin lines and dots show individual seeds   /   Parent transfer uses development alignment')
fig,axs=plt.subplots(1,2,figsize=(11,5))
for ax,path,title in zip(axs,[base,base/'pressure'],['Original schedule','Higher rate and decay']):
    setup(ax)
    d=read(path/'summary.json')
    levels=[10,30,50,70,90]
    data=[d['refined'+str(i)] for i in levels]
    for j,(metric,label) in enumerate([('base','Unedited'),('frozen','Frozen'),('trained','64 updates'),('scratch','Scratch')]):
        ax.plot(levels,[v[metric]['mean']*100 if v[metric] else np.nan for v in data],'.-',lw=2,ms=10,color=colors[j],label=label)
    ax.set_xticks(levels,[str(i)+'%\n'+str(v['base']['n'] if v['base'] else 0)+' seeds' for i,v in zip(levels,data)])
    ax.set_title(title,pad=10)
    ax.set_xlabel('Development impairment target')
axs[0].set_ylabel('Held-out arithmetic accuracy (%)')
axs[1].legend(frameon=False,ncol=2,loc='upper right',fontsize=8)
save(fig,'curves','Recovery at matched arithmetic impairment',
    'Refined crossings within five points   /   Mean within seed first   /   Different targets can include different seeds')

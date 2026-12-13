import csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path('results/isolation')
fig,axes=plt.subplots(1,2,figsize=(11,5.4))
for ax,cross in zip(axes,[False,True]):
    path=root/'cross' if cross else root
    d=json.loads((path/'contrasts.json').read_text())
    y=d['results']['all-800-frozen-key']
    vals=np.array([y[k]['seeds'] for k in 'ABCD']).T*100
    ax.imshow(vals,cmap='Blues',aspect='auto',vmin=0,vmax=100)
    ax.set_yticks(range(8),d['groups']['all'])
    ax.set_xticks(range(4),['Late\nLate','Late\nEarly','Early\nLate','Early\nEarly'] if cross else ['Intact\nKeep','Intact\nReset','Weaker\nKeep','Weaker\nReset'])
    ax.set_title('Training checkpoints' if cross else 'Attention head intervention',loc='left',pad=9,fontweight='bold')
    ax.tick_params(length=0,pad=6)
    ax.spines[:].set_visible(False)
    for (i,j),v in np.ndenumerate(vals):
        ax.text(j,i,f'{v:.1f}',color='white' if v>58 else '#142b3a',ha='center',va='center')
fig.suptitle('Held-out arithmetic after frozen correction (%)',x=.05,ha='left',fontsize=17,fontweight='bold')
fig.text(.05,.885,'800 shortcut updates   /   Rows are seeds   /   Column labels give starting weights above optimizer history')
fig.tight_layout(rect=(.025,.01,.985,.86),w_pad=3)
fig.savefig(root/'crossover.png',dpi=165)

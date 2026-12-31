from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
rows=list(csv.DictReader(Path('results/measurements.csv').open()))
fig,axes=plt.subplots(1,3,figsize=(12,4.3),sharey=True)
colors=['#226466','#BE522A','#485795']
for ax,ds,title in zip(axes,['nsl','unsw','cic'],['NSL-KDD','UNSW-NB15','CIC-IDS2017']):
    for model,color in zip(['lr','svm','gbt'],colors):
        by_k={int(r['stage'][3:]):float(r['jaccard5']) for r in rows if r['dataset']==ds and r['model']==model and r['stage'].startswith('E3-')}
        if by_k:
            ax.plot(list(by_k),list(by_k.values()),marker='o',label=model.upper(),color=color,lw=2)
    ax.set_title(title,loc='left',weight='bold')
    ax.set_ylim(0,1.03)
    ax.set_xticks([2,4,8,16] if ds=='cic' else [2,4,8])
    ax.grid(axis='y',alpha=.2)
    ax.spines[['top','right']].set_visible(False)
    ax.set_xlabel('Partition count')
    if ax.lines:ax.legend(frameon=False,loc='lower left')
    else:ax.text(.5,.5,'No completed E3 runs',transform=ax.transAxes,ha='center')
axes[0].set_ylabel('Mean paired Jaccard, top 5')
fig.suptitle('Local model retraining with a fixed background',fontsize=15)
fig.tight_layout()
fig.savefig('results/stability.png',dpi=160)

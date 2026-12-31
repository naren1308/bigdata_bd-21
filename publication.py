"""Publication inputs. Only paired Spark runs enter these tables."""
from pathlib import Path
from itertools import product
import json,sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mllib import ROOT,counts
from spark_study import conditions

NAMES={'nsl':'NSL-KDD','unsw':'UNSW-NB15','cic':'CIC-IDS2017'}
MODELS={'lr':'Logistic regression','svm':'Linear SVM','gbt':'GBT'}
OUT=Path('research')
OUT.mkdir(exist_ok=True)
def avg(values):
    usable=[v for v in values if v is not None]
    return float(np.mean(usable)) if usable else None

def compile_tables():
    conditions_table=[]
    models=[]
    comparisons=[]
    alerts=[]
    cards=[]
    for ds,kind in product(NAMES,MODELS):
        folder=ROOT/ds
        if not (folder/'schema.json').exists():continue
        schema=json.loads((folder/'schema.json').read_text())
        for stage,tags,size in conditions(ds):
            p=folder/'paired'/kind/(stage+'.json')
            if not p.is_file():continue
            row=json.loads(p.read_text())
            meta=dict(dataset=NAMES[ds],algorithm=kind.upper(),stage=stage)
            alerts.extend([dict(**meta,seed=trial['seed'],fit=trial['tag'],**trial['accuracy'],
                                runtime=trial['runtime'],rows=row['rows'],B=size,training_time=trial['fit_seconds'],
                                castle_seconds=trial['castle_seconds'],max_error=trial['additivity'])
                          for trial in row['trials']])
            if stage=='E0':
                models.append(dict(**meta,**row['trials'][0]['accuracy']))
            rules=np.array(row['rule_pairs'])
            r=row['rule_validation']
            seconds=np.array([t['runtime'] for t in row['trials']])
            explanation=np.array([t['castle_seconds'] for t in row['trials']])
            measurements=dict(**meta,clusters=schema['k'],rows=row['rows'],runs=len(tags),B=size,
                   median_seconds=np.median(seconds),rate_per_1000=1000*np.median(seconds)/row['rows'],
                   rules_seconds=np.median(explanation),local_box_fidelity=avg([t['local_rule_fidelity'] for t in row['trials']]),
                   rule_jaccard=rules[:,0].mean(),interval=rules[:,1].mean(),same_label=rules[:,2].mean(),
                   rule_stability=rules[:,3].mean(),rule_coverage=avg([i['coverage'] for i in r]),
                   conflict=avg([i['conflict'] for i in r]),rule_fidelity=avg([i['fidelity'] for i in r]))
            for k in [5,10]:
                arr=np.array(row['pairs'][str(k)],float)
                measurements.update({f'j{k}':np.mean(arr[:,0]),f'sd{k}':np.std(arr[:,0]),
                                     f'tau{k}':np.nanmean(arr[:,1]),f'min{k}':arr[:,0].min(),f'max{k}':arr[:,0].max()})
            conditions_table.append(measurements)
            check=folder/'replicates'/kind/(stage+'.json')
            halves=json.loads(check.read_text()) if check.is_file() else {}
            for key,card in row['cards'].items():
                label,k=map(int,key.split('-'))
                for method in ['stable','plain','random']:
                    data=card[method]
                    comparison=dict(**meta,label=label,k=k,method=method,budget=len(data['features']),
                        overlap=halves.get(key,{}).get(method),features=' | '.join(data['features']))
                    for field in ['agreement','fidelity','coverage']:
                        comparison[field]=avg([item[field] for item in data['heldout']])
                    comparisons.append(comparison)
                for feature,probability in zip(schema['groups'],card['selection']):
                    cards.append(dict(**meta,label=label,k=k,feature=feature,frequency=probability,
                                      selected=int(feature in card['stable']['features'])))
    for values,name in [(conditions_table,'stability'),(models,'detection'),(comparisons,'summaries'),(alerts,'trials'),(cards,'selection')]:
        pd.DataFrame(values).to_csv(OUT/(name+'.csv'),index=False)
    return pd.DataFrame(conditions_table),pd.DataFrame(comparisons),pd.DataFrame(cards)

def figure(table,summary,frequency):
    if table.empty:return
    palette=['#006D77','#AC4C22','#575A9D']
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white'})
    for stage,title,axis,metric in [('E1','Background sensitivity','Background size','j5'),
            ('E3','Local training and feature agreement','Partition count','j5'),
            ('E1','Exact attribution runtime','Background size','median_seconds'),
            ('E3','Local training and rule stability','Partition count','rule_stability')]:
        fig,axes=plt.subplots(1,3,figsize=(11.5,3.9),sharey=True)
        for ax,(ds,name) in zip(axes,NAMES.items()):
            ticks=[50,100,500,1000] if stage=='E1' else counts(ds)
            for color,model in zip(palette,MODELS):
                subset=table[(table.dataset==name)&(table.algorithm==model.upper())].set_index('stage')
                y=[subset.loc[f'{stage}-{k}',metric] if f'{stage}-{k}' in subset.index else np.nan for k in ticks]
                ax.plot(range(len(y)),y,marker='o',lw=1.9,color=color,label=model.upper())
            ax.set_xticks(range(len(ticks)),ticks)
            ax.set_title(name,loc='left',weight='bold')
            ax.set_xlabel(axis)
            ax.grid(axis='y',alpha=.18)
            if metric=='median_seconds':ax.set_yscale('log')
            else:ax.set_ylim(0,1.04)
        axes[0].set_ylabel({'j5':'Top-five Jaccard','rule_stability':'Rule stability','median_seconds':'Median seconds per 10,000 rows'}[metric])
        axes[-1].legend(loc='best',frameon=False)
        fig.suptitle(title,size=14)
        fig.tight_layout()
        fig.savefig(OUT/f'{stage}-{metric}.png',dpi=160)
        plt.close(fig)
    labs=['E1-100','E2-8','E3-8','size-8']
    for col,title,keys in [('j5','How the source of variation affects top-five agreement',labs),
                          ('rule_stability','Comparison of rule and feature agreement',['j5','rule_stability']),
                          ('fidelity','Attack card fidelity at eight partitions',['stable','plain','random'])]:
        fig,ax=plt.subplots(figsize=(11,4.4))
        positions=np.arange(9)
        combinations=list(product(NAMES.values(),[m.upper() for m in MODELS]))
        for j,key in enumerate(keys):
            vals=[]
            for ds,algo in combinations:
                subset=table[(table.dataset==ds)&(table.algorithm==algo)]
                if col=='j5':entry=subset[subset.stage==key].j5
                elif col=='rule_stability':entry=subset[subset.stage=='E3-8'][key]
                else:
                    entry=summary[(summary.dataset==ds)&(summary.algorithm==algo)&(summary.stage=='E3-8')&(summary.label==1)&(summary.k==5)&(summary.method==key)].fidelity
                vals.append(entry.mean() if len(entry) else np.nan)
            ax.bar(positions+(j-(len(keys)-1)/2)*.19,vals,width=.177,label=key,color=(palette+['#BB922E'])[j])
        ax.set_xticks(positions,[d.split('-')[0]+chr(10)+a for d,a in combinations])
        ax.set_ylim(0,1.14)
        ax.set_title(title,loc='left',weight='bold',pad=12)
        ax.legend(frameon=False,ncols=len(keys),loc='upper left')
        ax.grid(axis='y',alpha=.16)
        fig.tight_layout()
        fig.savefig(OUT/(col+'-bars.png'),dpi=160)
        plt.close(fig)
    subset=frequency[(frequency.stage=='E3-8')&(frequency.label==1)&(frequency.k==5)]
    for dataset,part in subset.groupby('dataset'):
        matrix=part.pivot(index='feature',columns='algorithm',values='frequency')
        matrix=matrix.loc[matrix.max(axis=1).nlargest(12).index]
        fig,ax=plt.subplots(figsize=(6,4.4))
        img=ax.imshow(matrix,cmap='GnBu',aspect='auto',vmin=0,vmax=1)
        ax.set_xticks(range(len(matrix.columns)),matrix.columns)
        ax.set_yticks(range(len(matrix)),matrix.index)
        for (i,j),v in np.ndenumerate(matrix.to_numpy()):
            ax.text(j,i,f'{v:.0%}',ha='center',va='center',color='white' if v>.65 else '#132a40')
        ax.set_title(dataset+'   /   Attack top-five frequency',loc='left',pad=12)
        fig.tight_layout()
        fig.savefig(OUT/(dataset+'-frequency.png'),dpi=160)
        plt.close(fig)

if __name__=='__main__':
    tables=compile_tables()
    print(len(tables[0]),'MLlib conditions',flush=True)
    if '--tables' not in sys.argv:figure(*tables)

"""Standalone sensitivity and cached-input reference-model timing checks."""
from pathlib import Path
import json,sys,time
from itertools import product
from statistics import median
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from mllib import ROOT
from frozen import Frozen
from metrics import top
from spark_study import atomic

def timings(root,model):
    data=np.load(root/'fit.npy',mmap_mode='r') if (root/'fit.npy').exists() else np.load(root/'fit.npz')['x']
    points=np.load(root/'eval.npz')['x']
    bg=data[np.random.default_rng(42).choice(len(data),100,replace=False)]
    info=[]
    for n in [1000,5000,10000]:
        subset=points[:n]
        for i in range(3):
            fit=Frozen(root/'ref'/(model+'.json'))
            start=time.perf_counter()
            phi=fit.explain(subset,bg)
            elapsed=time.perf_counter()-start
            info.append(dict(rows=n,repetition=i+1,seconds=elapsed,error=fit.error))
    return info

def sensitivity():
    measures=[]
    for folder in ROOT.glob('*/paired/*'):
        root=folder.parents[1]
        names=json.loads((root/'schema.json').read_text())['groups']
        for file in folder.glob('E3-*.json'):
            experiment=json.loads(file.read_text())
            for key,card in experiment['cards'].items():
                label,k=map(int,key.split('-'))
                for threshold in [.4,.6,.8,1.]:
                    indexes=[int(i) for i in top(np.array(card['score']),k) if card['selection'][i]>=threshold]
                    selected=[names[i] for i in indexes]
                    if threshold==.6:assert selected==card['stable']['features']
                    measures.append(dict(dataset=root.name,model=folder.name,stage=file.stem,label=label,
                                        k=k,threshold=threshold,count=len(selected),features=' | '.join(selected)))
    pd.DataFrame(measures).to_csv('research/threshold.csv',index=False)

def run():
    data=[]
    for name,kind in product(['nsl','unsw','cic'],['lr','svm','gbt']):
        root=ROOT/name
        if not (root/'ref'/(kind+'.json')).exists():continue
        dest=root/(kind+'-timings.json')
        if not dest.exists():atomic(dest,timings(root,kind))
        for trial in json.loads(dest.read_text()):
            data.append(dict(dataset=name,model=kind,**trial))
        print(name,kind,flush=True)
    summary=pd.DataFrame(data)
    summary.to_csv('research/time_by_rows.csv',index=False)
    med=summary.groupby(['dataset','model','rows']).seconds.median().unstack()
    med.to_csv('research/time_medians.csv')
    sensitivity()
    print(len(summary),'timing trials')

if __name__=='__main__':
    with threadpool_limits(1):run()

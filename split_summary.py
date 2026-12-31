"""Recompute summary agreement on independently aggregated halves of each paired stage."""
import sys,json,time
from itertools import product
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from metrics import summarize,top
from spark_study import ROOT,conditions,atomic
from frozen import Frozen

def overlap(a,b):
    return float(len(set(a)&set(b))/len(set(a)|set(b))) if len(a)+len(b) else None

def evaluate(root,kind,stage):
    report=json.loads((root/'paired'/kind/(stage+'.json')).read_text())
    schema=json.loads((root/'schema.json').read_text())
    names=schema['groups']
    x=np.load(root/'eval.npz')['x']
    data=np.load(root/'fit.npy',mmap_mode='r') if (root/'fit.npy').exists() else np.load(root/'fit.npz')['x']
    train_ids=np.load(root/'fit.npz')['ids']
    index={int(j):i for i,j in enumerate(train_ids)}
    categories=['proto','protocol','service','state','flag']
    by_col=[next((c for c in categories if name.startswith(c+'_')),name) for name in schema['columns']]
    columns=[[i for i,g in enumerate(by_col) if g==name] for name in names]
    assert sum(map(len,columns))==x.shape[1]
    labels=Frozen(root/'ref'/(kind+'.json')).predict(x)
    grouped=[]
    for trial in report['trials']:
        model=Frozen(root/trial['tag']/(kind+'.json'))
        bg=data[[index[t] for t in trial['background']]]
        phi=model.explain(x,bg)
        grouped.append(np.column_stack([phi[:,idx].sum(1) for idx in columns]))
    matrix=np.array(grouped)
    cut=len(matrix)//2
    checks={}
    for label,k in product([0,1],[5,10]):
        key=f'{label}-{k}'
        if key not in report['cards']:continue
        a,b=matrix[:cut,labels==label],matrix[cut:,labels==label]
        first,_,_=summarize(a,k)
        second,_,_=summarize(b,k)
        assert report['cards'][key]['stable']['features']==[names[j] for j in first]
        plain_a=top(abs(a).mean((0,1)),len(first)).tolist()
        plain_b=top(abs(b).mean((0,1)),len(second)).tolist()
        checks[key]=dict(stable=overlap(first,second),plain=overlap(plain_a,plain_b),
                         held_features=[names[j] for j in second],count=[len(first),len(second)])
    return checks

def main():
    while True:
        missing=False
        for ds in ['unsw','nsl','cic']:
            root=ROOT/ds
            for stage,_,_ in conditions(ds):
                if stage=='E0' or stage.startswith(('E4','size')):continue
                for kind in ('lr','svm','gbt'):
                    target=root/'replicates'/kind/(stage+'.json')
                    if target.exists():continue
                    if not (root/'paired'/kind/(stage+'.json')).exists():
                        missing=True
                        continue
                    target.parent.mkdir(exist_ok=True,parents=True)
                    print(ds,kind,stage,flush=True)
                    atomic(target,evaluate(root,kind,stage))
        if not missing or '--follow' not in sys.argv:return
        time.sleep(25)

if __name__=='__main__':
    with threadpool_limits(1):main()

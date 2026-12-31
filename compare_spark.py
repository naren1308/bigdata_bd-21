"""Compare full-model explanations using the actual Spark split thresholds."""
import json,re
from pathlib import Path
import numpy as np
from leaf_shap import explain,pattern
from metrics import stability
from threadpoolctl import threadpool_limits

def parse_trees(filename,x):
    paths=[]
    stack=[]
    for raw in filename.read_text().splitlines():
        line=raw.strip()
        if line.startswith('Tree '):
            weight=float(line.split('weight ')[1].split(')')[0])
            stack=[]
        elif line.startswith(('If ','Else ')):
            feature,op,cut=re.search(r'feature (\d+) (<=|>) ([^)]+)',line).groups()
            if op=='>':
                while stack[-1][2]==False:
                    stack.pop()
                prior=stack.pop()
                assert prior[:2]==(int(feature),float(cut))
            stack.append((int(feature),float(cut),op=='<='))
        elif line.startswith('Predict:'):
            indices={f:i for i,f in enumerate(sorted({item[0] for item in stack}))}
            paths.append((stack.copy(),indices,pattern(x,stack,indices),weight*float(line.split()[-1])))
    return paths

def verify():
    out=Path('results/E4')
    split=np.load(out/'split.npz')
    cols=split['features']
    names=list(dict.fromkeys(c.split('_')[0] for c in cols))
    group=np.array([[int(c.split('_')[0]==name) for name in names] for c in cols])
    bg=np.loadtxt(out/'fit.csv',delimiter=',',max_rows=100)[:,2:]
    rows=np.loadtxt(out/'evaluation.csv',delimiter=',')
    x=rows[np.argsort(rows[:,0]),2:]
    summary={'features':names}
    for kind in ['lr','svm','gbt']:
        values=[]
        scores=[]
        performance=[]
        for k in [2,4,8]:
            data=json.loads((out/f'{kind}-{k}.json').read_text())
            score=np.load(out/f'{kind}-{k}.npy')
            if kind=='gbt':
                paths=parse_trees(out/f'trees-{k}.txt',x)
                phi,cache=explain(paths,bg,x)
                baseline=sum(v*h[0] for _,_,v,h in cache)
            else:
                phi=(x-bg.mean(0))*data['weights']
                baseline=data['intercept']+bg.mean(0)@data['weights']
            np.testing.assert_allclose(phi.sum(1)+baseline,score,atol=1e-6)
            values.append(phi@group)
            scores.append(score)
            performance.append([data['accuracy'],data['roc_auc'],data['average_precision'],data['fpr']])
        summary[kind]=dict(pairs={k:stability(values,k) for k in (5,10)},metrics=performance,
                           flips=[float(np.mean((s>0)!=(scores[0]>0))) for s in scores])
        print(kind,summary[kind]['flips'])
    (out/'comparison.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
if __name__=='__main__':
    with threadpool_limits(1):
        verify()

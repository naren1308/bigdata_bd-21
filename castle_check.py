"""Independent CASTLE diagnostics on frozen reference models. No test-time tuning."""
from pathlib import Path
import json,sys,time
import numpy as np
from itertools import combinations
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits
from frozen import Frozen
from mllib import ROOT
from spark_study import atomic
from metrics import matches

def box_iou(a,b):
    # Measure relative volume on non-constant training axes only.
    left,right,_=a
    low,high,_=b
    width=np.maximum(right,high)-np.minimum(left,low)
    valid=width>0
    if not valid.any():return 1.
    intersect=np.maximum(np.minimum(right,high)-np.maximum(left,low),0)
    if np.any(intersect[valid]==0):return 0.
    ab=np.log(intersect[valid]).sum()
    return float(1/(np.exp(np.log((right-left)[valid]).sum()-ab)+np.exp(np.log((high-low)[valid]).sum()-ab)-1))

def measure(root,kind):
    fit=np.load(root/'fit.npy',mmap_mode='r') if (root/'fit.npy').exists() else np.load(root/'fit.npz')['x']
    alerts=np.load(root/'eval.npz')['x']
    fixed=np.random.default_rng(42).choice(len(fit),100,replace=False)
    bg=fit[fixed]
    model=Frozen(root/'ref'/(kind+'.json'))
    y=model.predict(bg)
    z=model.predict(alerts)
    k=json.loads((root/'schema.json').read_text())['k']
    km=KMeans(k,random_state=42,n_init=5).fit(bg)
    rules=[]
    for i in range(k):
        group=km.labels_==i
        rules.append((bg[group].min(0),bg[group].max(0),int(y[group].mean()>=.5)))
    pred=np.array([r[2] for r in rules])[km.predict(alerts)]
    boxes=np.zeros((2,len(alerts)),bool)
    details=[]
    for rule in rules:
        mask=matches(rule,alerts)
        boxes[rule[2]]|=mask
        details.append(dict(target=rule[2],matched=int(mask.sum()),agreement=float((z[mask]==rule[2]).mean()) if mask.any() else None))
    purity=np.mean([r['agreement'] for r in details if r['matched']>0]) if any(r['matched'] for r in details) else None
    cover=float(boxes.any(0).mean())
    cross=[box_iou(a,b) for a,b in combinations(rules,2) if a[2]!=b[2]]
    overlap=float(np.mean(cross)) if cross else None
    quality=(purity+cover+1-overlap)/3 if purity is not None and overlap is not None else None
    ref=json.loads((root/'paired'/kind/'E0.json').read_text())
    np.testing.assert_allclose(ref['trials'][0]['local_rule_fidelity'],np.mean(pred==z))
    pivots=json.loads((root/(kind+'-pivots.json')).read_text())
    np.testing.assert_allclose(km.cluster_centers_,pivots['centers'],atol=1e-6)
    return dict(k=k,alerts=len(alerts),purity=purity,coverage=cover,cross_class_iou=overlap,
                conflict=float(boxes.all(0).mean()),quality=quality,rules=details,
                nearest_agreement=float((pred==z).mean()),local_agreement=pivots['local']['agreement'])

def run():
    while True:
        missing=[]
        for ds in ['unsw','nsl','cic']:
            folder=ROOT/ds
            for model in ['lr','svm','gbt']:
                dest=folder/(model+'-castle.json')
                if dest.exists():continue
                if not (folder/'paired'/model/'E0.json').exists():
                    missing.append(dest)
                    continue
                result=measure(folder,model)
                atomic(dest,result)
                print(ds,model,result['nearest_agreement'],result['local_agreement'],flush=True)
        if not missing or '--follow' not in sys.argv:break
        time.sleep(25)
if __name__=='__main__':
    with threadpool_limits(1):run()

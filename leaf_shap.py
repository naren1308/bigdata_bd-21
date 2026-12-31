"""Exact empirical interventional contributions for shallow sklearn boosting trees."""
from math import comb
import numpy as np

def leaves(node,tree,path):
    if tree.children_left[node]<0:
        yield path,float(tree.value[node,0,0])
        return
    for child,left in [(tree.children_left[node],True),(tree.children_right[node],False)]:
        yield from leaves(child,tree,path+[(tree.feature[node],tree.threshold[node],left)])

def pattern(rows,path,indices):
    code=np.zeros(len(rows),dtype=np.int32)
    for feature,threshold,left in path:
        code |= ((rows[:,feature]<=threshold)!=left).astype(np.int32)<<indices[feature]
    return code

def prepare(model,x):
    points=x.astype(np.float32,copy=False)
    paths=[]
    for estimator in model.estimators_[:,0]:
        for path,value in leaves(0,estimator.tree_,[]):
            indices={f:i for i,f in enumerate(sorted({p[0] for p in path}))}
            paths.append((path,indices,pattern(points,path,indices),value*model.learning_rate))
    return paths

def explain(paths,bg,x,*,spark=False):
    phi=np.zeros_like(x,dtype=float)
    background=bg if spark else bg.astype(np.float32)
    prepared=[]
    for path,indices,codes,value in paths:
        n=1<<len(indices)
        hist=np.bincount(pattern(background,path,indices),minlength=n)/len(bg)
        prepared.append((indices,codes,value,hist))
        # A leaf contributes only if every split dimension passes on at least one side.
        table=np.zeros((n,len(indices)))
        for a in range(n):
            for b in np.flatnonzero(hist):
                if a & b or not (a|b):
                    continue
                q,r=a.bit_count(),int(b).bit_count()
                for feature,i in indices.items():
                    if (a|b)&(1<<i):
                        weight=1/((q+r)*comb(q+r-1,r-1 if b&(1<<i) else r))
                        table[a,i]+=value*hist[b]*weight*(1 if b&(1<<i) else -1)
        phi[:,list(indices)]+=table[codes]
    return phi,prepared

def masked_score(prepared,features,base,rows):
    score=np.full(rows,base,dtype=float)
    for indices,codes,value,hist in prepared:
        mask=sum(1<<i for feature,i in indices.items() if feature in features)
        probability=sum(p for code,p in enumerate(hist) if code & ~mask==0)
        score[(codes & mask)==0]+=value*probability
    return score

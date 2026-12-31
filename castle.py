"""CASTLE reproduction per BD-21 steps 1-5 and a pivot-space local check."""
from pathlib import Path
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.linear_model import Ridge
from metrics import narrow,overlap,matches

def choose_k(data):
    sample=data[np.random.default_rng(42).choice(len(data),3000,replace=False)]
    counts=np.arange(2,41)
    inertia=np.array([KMeans(int(k),n_init=3,random_state=42).fit(sample).inertia_ for k in counts])
    curve=(inertia-inertia[-1])/max(inertia[0]-inertia[-1],1e-15)
    knee=int(counts[np.argmax(1-(counts-2)/38-curve)])
    return knee,inertia.tolist()

def build(model,data,x,count,seed,limits):
    labels=model.predict(data)
    km=KMeans(count,random_state=seed,n_init=5).fit(data)
    candidates=[]
    for i in range(count):
        rows=km.labels_==i
        if not rows.any():raise ValueError('Empty CASTLE cluster')
        target=int(labels[rows].mean()>=.5)
        candidates.append((data[rows].min(0),data[rows].max(0),target))
    cluster=km.predict(x)
    agreement=float(np.mean(np.array([r[2] for r in candidates])[cluster]==model.predict(x)))
    return [narrow(rule,*limits) for rule in candidates],cluster,km.cluster_centers_,agreement

def surrogate(model,pivots,x,data):
    # Fixed 100 stratified-by-position probes. Draw 128 training-donor neighbours per probe.
    rng=np.random.default_rng(42)
    points=x[np.linspace(0,len(x)-1,100,dtype=int)]
    donors=data[rng.integers(len(data),size=(100,128))]
    alpha=rng.uniform(0,1,(100,128,1))
    neighbours=points[:,None,:]+alpha*(donors-points[:,None,:])
    flat=neighbours.reshape(-1,x.shape[1])
    mapped=1/(1+euclidean_distances(flat,pivots))
    labels=model.predict(flat).reshape(100,128)
    base=1/(1+euclidean_distances(points,pivots))
    predictions=[]
    weights=[]
    for i,(z,y) in enumerate(zip(mapped.reshape(100,128,-1),labels)):
        reg=Ridge(alpha=.001).fit(z,y,sample_weight=np.exp(-alpha[i,:,0]**2*4))
        predictions.append(int(reg.predict(base[i:i+1])[0]>=.5))
        weights.append(reg.coef_.tolist())
    return dict(probes=100,neighbours=128,weights=weights,agreement=float((model.predict(points)==predictions).mean()))

def compare(first,second):
    a,ia=first
    b,ib=second
    weights=np.bincount(ia*len(b)+ib,minlength=len(a)*len(b))/len(ia)
    values=np.asarray([[*overlap(i,j),int(i[2]==j[2])] for i in a for j in b])
    jaccard,interval,agreement=weights@values
    return [float(v) for v in (jaccard,interval,agreement,(jaccard+interval)/2)]

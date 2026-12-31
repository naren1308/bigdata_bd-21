"""Evaluate paired explanations on fixed alerts."""
from itertools import combinations
import numpy as np
from scipy.stats import kendalltau
from sklearn.cluster import KMeans


def top(values, k):
    return np.argsort(-abs(values), axis=-1, kind="stable")[..., :k]


def stability(values, k):
    reference = top(abs(values[0]).mean(0), 20)
    # Rank comparisons use the same reference dimensions for every pair.
    left,right = np.triu_indices(len(reference),1)
    ranks = abs(np.asarray(values)[:,:,reference])
    signs = np.sign(ranks[:,:,left]-ranks[:,:,right]).astype(np.int8)
    norms = np.sqrt(np.count_nonzero(signs,axis=2))
    selected = top(np.asarray(values), k)
    pairs = []
    for i,j in combinations(range(len(values)),2):
        count = (selected[i,:,:,None]==selected[j,:,None,:]).sum((1,2))
        denom = norms[i]*norms[j]
        valid = denom>0
        concordance = (signs[i]*signs[j]).sum(1)
        tau = float(np.mean(concordance[valid]/denom[valid])) if valid.any() else None
        pairs.append([float(np.mean(count/(2*k-count))),tau])
    return pairs


def summarize(values, k):
    importance = abs(values).mean(1)
    median = np.median(importance, axis=0)
    median /= max(median.sum(), 1e-15)
    frequency = np.mean([np.isin(np.arange(len(median)), top(row,k)) for row in importance],0)
    consistency = np.maximum.reduce([(np.sign(values)==s).mean(0) for s in (-1,0,1)]).mean(0)
    score = median * frequency * consistency
    chosen = [int(i) for i in top(score,k) if frequency[i]>=.6]
    return chosen, frequency.tolist(), score.tolist()


def boxes(x, predictions, points, clusters, seed):
    km = KMeans(clusters, random_state=seed, n_init=5).fit(x)
    rules = []
    for i in np.unique(km.labels_):
        rows = km.labels_==i
        rules.append((x[rows].min(0), x[rows].max(0), int(predictions[rows].mean()>=.5)))
    return rules, km.predict(points)


def matches(rule, x):
    lo, hi, _ = rule
    return ((x>=lo)&(x<=hi)).all(1)



def informative(rule):
    return set(np.flatnonzero(np.isfinite(rule[0])))


def overlap(a,b):
    first,second=informative(a),informative(b)
    common=sorted(first&second)
    if not common:
        return 0.,0.
    lo=np.maximum(a[0][common],b[0][common])
    hi=np.minimum(a[1][common],b[1][common])
    union=np.maximum(a[1][common],b[1][common])-np.minimum(a[0][common],b[0][common])
    ratio=np.divide(np.maximum(hi-lo,0),union,out=np.ones_like(union),where=union>0)
    return len(common)/len(first|second),float(ratio.mean())


def narrow(rule,lower,upper):
    lo,hi,target=rule
    keep=(upper>lower)&((hi-lo)<.95*(upper-lower))
    return np.where(keep,lo,-np.inf),np.where(keep,hi,np.inf),target


def select_rules(runs, validation, labels):
    groups=[]
    for run,rules in enumerate(runs):
        for rule in rules:
            similar=[(np.mean(overlap(rule,group[0][1])),i) for i,group in enumerate(groups)
                     if group[0][1][2]==rule[2] and group[-1][0]!=run]
            strength,index=max(similar,default=(0,None))
            if strength>=.7:
                groups[index].append((run,rule))
            else:
                groups.append([(run,rule)])
    selected=[]
    for target in (0,1):
        pool=[]
        for group in groups:
            if group[0][1][2]!=target:
                continue
            lows=np.array([r[0] for _,r in group])
            highs=np.array([r[1] for _,r in group])
            lo,hi=np.full(lows.shape[1],-np.inf),np.full(lows.shape[1],np.inf)
            for j in np.flatnonzero(np.isfinite(lows).mean(0)>=.6):
                valid=np.isfinite(lows[:,j])
                lo[j],hi[j]=np.median(lows[valid,j]),np.median(highs[valid,j])
            if not np.isfinite(lo).any():
                continue
            rule=(lo,hi,target)
            mask=matches(rule,validation)
            if mask.any():
                pool.append((rule,mask,len(group)/len(runs),float((labels[mask]==target).mean())))
        unused=np.ones(len(labels),bool)
        for _ in range(min(5,len(pool))):
            gains=[freq*precision*np.mean(mask&unused) for _,mask,freq,precision in pool]
            if max(gains)<=0:
                break
            rule,mask,freq,precision=pool.pop(np.argmax(gains))
            selected.append((rule,freq,precision,float((mask&unused).mean())))
            unused &= ~mask
    return sorted(selected,key=lambda item:-item[2])

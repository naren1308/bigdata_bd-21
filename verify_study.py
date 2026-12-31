"""Independent small-case regression checks for the paired study."""
from itertools import combinations
from math import comb
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from scipy.stats import kendalltau
from leaf_shap import prepare, explain, masked_score
from metrics import stability,top

rng=np.random.default_rng(13)
x=rng.normal(size=(100,6))
m=GradientBoostingClassifier(n_estimators=7,max_depth=4,random_state=42).fit(x,(x[:,0]*x[:,1]+x[:,2]>0))
bg=x[:17]
points=x[17:29]
phi,cache=explain(prepare(m,points),bg,points)
base=m._raw_predict_init(bg[:1])[0,0]
scores={}
for size in range(7):
    for chosen in combinations(range(6),size):
        hybrids=np.tile(bg,(len(points),1,1))
        hybrids[:,:,list(chosen)]=points[:,None,list(chosen)]
        expected=m.decision_function(hybrids.reshape(-1,6)).reshape(len(points),-1).mean(1)
        np.testing.assert_allclose(masked_score(cache,chosen,base,len(points)),expected,atol=1e-10)
        scores[frozenset(chosen)]=expected
for j in range(6):
    exact=sum((scores[a|{j}]-scores[a])/(6*comb(5,len(a))) for a in scores if j not in a)
    np.testing.assert_allclose(phi[:,j],exact,atol=1e-10)
a,b=rng.integers(-3,4,size=(2,100,25)).astype(float)
ref=top(abs(a).mean(0),20)
for k in (5,10):
    pair=stability([a,b],k)[0]
    expected=np.mean([kendalltau(abs(i[ref]),abs(j[ref])).statistic for i,j in zip(a,b)])
    np.testing.assert_allclose(pair,[np.mean([len(set(i)&set(j))/len(set(i)|set(j)) for i,j in zip(top(a,k),top(b,k))]),expected])
print('All 64 coalitions, six contributions and both rank comparisons passed.')

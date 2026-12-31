"""Independent checks of the exported Spark decision functions and paired metrics."""
from math import comb
import json
from pathlib import Path
from itertools import combinations
import numpy as np
from scipy.stats import kendalltau
from frozen import Frozen
from metrics import stability,top
from mllib import ROOT,bucket
from threadpoolctl import threadpool_limits

def check_game(file,x,bg):
    model=Frozen(file)
    # Fix every non-player at x. Use a small marginal game with all 64 coalitions.
    if model.linear:
        keep=top(model.w,6)
    else:
        from compare_spark import parse_trees
        keep=np.unique([f for path,_,_,_ in parse_trees(model.structure,x) for f,_,_ in path])[:6]
    assert len(keep)==6
    background=np.tile(x[0],(len(bg),1))
    background[:,keep]=bg[:,keep]
    contrib=model.explain(x,background)
    game={}
    for n in range(7):
        for chosen in combinations(keep,n):
            trial=background.copy()
            trial[:,chosen]=x[0,list(chosen)]
            value=model.score(trial).mean()
            game[frozenset(chosen)]=value
            np.testing.assert_allclose(model.masked(x,[0],list(chosen))[0],value,rtol=1e-8,atol=1e-7)
    for feature in keep:
        expected=sum((game[a|{feature}]-val)/(6*comb(5,len(a))) for a,val in game.items() if feature not in a)
        np.testing.assert_allclose(contrib[0,feature],expected,atol=1e-7)
    assert abs(contrib[0,np.setdiff1d(range(x.shape[1]),keep)]).max()<1e-8
    print(file,'64 coalitions passed')

def verify():
    for ds in ['unsw','nsl','cic']:
        folder=ROOT/ds
        x=np.load(folder/'eval.npz')['x']
        data=np.load(folder/'fit.npz')
        bg=data['x'][:15]
        assert not np.intersect1d(data['ids'],np.load(folder/'val.npz')['ids']).size
        indices=bucket(data['ids'][:2000],42,4)
        ids=data['ids'][:2000]
        np.testing.assert_array_equal(ids[indices],ids[::-1][bucket(ids[::-1],42,4)][::-1])
        for kind in ['lr','svm','gbt']:
            file=folder/'ref'/(kind+'.json')
            if file.exists():check_game(file,x[:1],bg)
    a,b=np.random.default_rng(42).integers(-3,4,(2,70,30))
    a,b=a.astype(float),b.astype(float)
    ref=top(abs(a).mean(0),20)
    truth=np.mean([kendalltau(abs(i[ref]),abs(j[ref])).statistic for i,j in zip(a,b)])
    np.testing.assert_allclose(stability([a,b],5)[0][1],truth)
    print('Kendall tau-b and row hashing passed')

if __name__=='__main__':
    with threadpool_limits(1):verify()


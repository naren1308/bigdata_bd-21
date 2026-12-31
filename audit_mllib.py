"""Check every Spark scorecard, input membership, seed manifest and held-out metric."""
from mllib import ROOT,SEEDS,CONFIG,counts,jobs,bucket
from spark_study import conditions
from pathlib import Path
from itertools import combinations
from collections import Counter
import numpy as np
import json,hashlib,sys
from functools import lru_cache

def digest(path):
    with path.open('rb') as fp:return hashlib.file_digest(fp,'sha256').hexdigest()

def validate(strict):
    totals=Counter()
    trace={}
    for ds in ['nsl','unsw','cic']:
        root=ROOT/ds
        if not (root/'features.json').exists():
            if strict:raise RuntimeError(ds)
            continue
        fit,val,test=[np.load(root/(tag+'.npz')) for tag in ['fit','val','eval']]
        ids=fit['ids']
        # Every paired estimator must be checked against the same ordered IDs.
        @lru_cache(maxsize=40)
        def indices(seed,k):
            return bucket(ids,seed,k)

        assert not np.intersect1d(ids,val['ids']).size
        assert np.unique(ids).size==len(ids) and np.unique(test['ids']).size==10000
        if ds=='cic':
            src=np.load('data/cic/official_split.npz')
            assert len(ids)==1585216 and len(val['ids'])==396304
            np.testing.assert_array_equal(np.sort(np.r_[ids,val['ids']]),np.sort(src['train']))
            assert np.isin(test['ids'],src['test']).all()
        elif ds=='unsw':
            assert len(ids)+len(val['ids'])==175341 and max(test['ids'])<82332
        else:
            assert len(ids)+len(val['ids'])==125973 and max(test['ids'])<22544
            for key,source in zip(['train','validation','test'],[ids,val['ids'],test['ids']]):
                np.testing.assert_array_equal(np.load('results/E4/split.npz')[key],source)
        for tag,k,seed in jobs(ds):
            folder=root/tag
            if not (folder/'lr.json').exists():
                if strict:raise FileNotFoundError(folder)
                continue
            if tag.startswith('E3-'):
                expected=ids[indices(seed,k)]
            elif tag.startswith('size-'):
                expected=ids[np.random.default_rng(seed).choice(len(ids),len(ids)//k,replace=False)]
            else:expected=ids
            if tag.startswith(('size','E3')):
                np.testing.assert_array_equal(np.load(folder/'ids.npy'),expected)
            for kind in ('lr','svm','gbt'):
                file=folder/(kind+'.json')
                if not file.exists():
                    if strict:raise FileNotFoundError(file)
                    continue
                model=json.loads(file.read_text())
                assert model['rows']==len(expected) and model['config']==CONFIG and model['seed']==seed
                assert model['spark'].startswith('3.5.')
                assert model['seconds']>0
                if kind=='gbt':assert model['trees'].count('Tree ')==50
                else:assert len(model['weights'])==test['x'].shape[1]
                trace[file.as_posix()]=digest(file)
                totals['fits']+=1
        fixed=ids[np.random.default_rng(42).choice(len(ids),100,replace=False)]
        for stage,tags,b in conditions(ds):
            available=None
            for kind in ('lr','svm','gbt'):
                file=root/'paired'/kind/(stage+'.json')
                if not file.exists():
                    if strict:raise FileNotFoundError(file)
                    continue
                trace[file.as_posix()]=digest(file)
                report=json.loads(file.read_text())
                assert report['rows']==10000 and report['model']==kind and report['stage']==stage
                trials=report['trials']
                assert [t['tag'] for t in trials]==tags
                assert max(t['additivity'] for t in trials)<1e-5
                for i,t in enumerate(trials):
                    seed=42+i
                    assert t['seed']==seed and t['runtime']>0 and t['castle_seconds']>0
                    if stage.startswith('E1'):
                        want=ids[np.random.default_rng(seed).choice(len(ids),b,replace=False)]
                    elif stage.startswith('E2'):
                        k=int(stage.split('-')[1])
                        part=indices(seed,k)
                        want=ids[np.random.default_rng(seed).choice(part,b,replace=False)]
                    else:want=fixed
                    np.testing.assert_array_equal(t['background'],want)
                    assert all(0<=v<=1 for v in t['accuracy'].values())
                backgrounds=[t['background'] for t in trials]
                if available is None:available=backgrounds
                assert available==backgrounds
                n=len(tags)*(len(tags)-1)//2
                for key in ('5','10'):
                    pairs=np.array(report['pairs'][key],float)
                    assert pairs.shape==(n,2) and np.all((pairs[:,0]>=0)&(pairs[:,0]<=1))
                    assert np.nanmax(abs(pairs[:,1]))<=1.000001
                    if stage=='E0':np.testing.assert_allclose(pairs,1.,atol=1e-10)
                rules=np.array(report['rule_pairs'])
                assert rules.shape==(n,4) and ((rules>=0)&(rules<=1.000001)).all()
                np.testing.assert_allclose(rules[:,3],rules[:,:2].mean(1))
                for card in report['cards'].values():
                    for method in ['stable','plain','random']:
                        same=card[method]
                        assert len(same['heldout'])==len(tags)-len(tags)//2
                        assert len(same['features'])==len(card['stable']['features'])
                        for x in same['heldout']:assert all(0<=v<=1.000001 for v in x.values())
                for rec in report['rule_validation']:
                    assert 0<=rec['conflict']<=rec['coverage']<=1
                if stage.startswith(('E1','E2','E3')):
                    half=root/'replicates'/kind/(stage+'.json')
                    if half.exists():
                        check=json.loads(half.read_text())
                        assert set(check)==set(report['cards'])
                        totals['replicates']+=1
                    elif strict:raise FileNotFoundError(half)
                totals['conditions']+=1
                totals['explanations']+=len(trials)*10000
    if strict:
        assert totals['fits']==615 and totals['conditions']==138 and totals['replicates']==96,totals
    Path('results/mllib/verified.json').write_text(json.dumps(dict(totals=totals,digests=trace),indent=2))
    print(totals)

if __name__=='__main__':validate('--strict' in sys.argv)

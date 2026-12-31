"""Paired SHAP and CASTLE study over exported Spark MLlib models."""
from pathlib import Path
from itertools import combinations
from time import perf_counter
from functools import lru_cache
import json,sys,time,os
import numpy as np
from sklearn.metrics import classification_report,roc_auc_score,average_precision_score,confusion_matrix
from threadpoolctl import threadpool_limits
from metrics import stability,top,summarize,select_rules,matches
from frozen import Frozen
from castle import choose_k,build,surrogate,compare
from mllib import ROOT,SEEDS,counts,bucket

def atomic(path,payload):
    tmp=path.with_suffix('.pending')
    tmp.write_text(json.dumps(payload,allow_nan=False,indent=2))
    tmp.replace(path)

def conditions(ds):
    yield 'E0',['ref']*2,100
    for b in (50,100,500,1000):
        yield f'E1-{b}',['ref']*10,b
    for k in counts(ds):
        yield f'E2-{k}',['ref']*10,100
        for family in ['E3','size']:
            yield f'{family}-{k}',[f'{family}-{k}-{i}' for i in SEEDS],100
    if ds=='nsl':yield 'E4',['ref','E4-4','E4-8'],100

def mask_rule(r):
    lo,hi,t=r
    return dict(label=t,conditions={str(i):[float(lo[i]),float(hi[i])] for i in np.flatnonzero(np.isfinite(lo))})

def detection(y,scores):
    pred=(scores>0).astype(int)
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return dict(accuracy=float(np.mean(y==pred)),precision=float(tp/max(1,tp+fp)),
                recall=float(tp/max(1,tp+fn)),f1=float(2*tp/max(1,2*tp+fp+fn)),
                roc_auc=roc_auc_score(y,scores),average_precision=average_precision_score(y,scores),
                fpr=float(fp/(tn+fp)))

def cards(values,names,columns,labels,models,x,raw):
    cut=len(models)//2
    result={}
    for label in [0,1]:
        ids=np.flatnonzero(labels==label)
        if not len(ids):continue
        sample=values[:cut,ids]
        for k in (5,10):
            chosen,frequency,weights=summarize(sample,k)
            avg=abs(sample).mean((0,1))
            m=len(chosen)
            alternatives={'stable':chosen,'plain':top(avg,m),'random':np.random.default_rng(42).choice(len(names),m,replace=False)}
            card=dict(direction=np.sign(sample.mean((0,1))[chosen]).tolist(),selection=frequency,score=weights)
            for method,features in alternatives.items():
                keep=[j for i in features for j in columns[i]]
                results=[]
                for j in range(cut,len(models)):
                    model=models[j]
                    scores=model.masked(x,ids,keep)
                    total=abs(values[j,ids]).sum(1)
                    hits=(top(values[j,ids],k)[:,:,None]==np.array(features)[None,None,:]).sum((1,2))
                    results.append(dict(fidelity=float(((scores>0)==(model.raw[ids]>0)).mean()),
                         coverage=float(np.mean(abs(values[j,ids][:,features]).sum(1)/np.maximum(total,1e-15))),
                         agreement=float(hits.mean()/k)))
                card[method]=dict(features=[names[i] for i in features],heldout=results)
            result[f'{label}-{k}']=card
    return result

class Study:
    def __init__(self,ds):
        self.ds=ds
        self.root=ROOT/ds
        self.train,self.val,self.eval=[np.load(self.root/(t+'.npz')) for t in ('fit','val','eval')]
        self.data=np.load(self.root/'fit.npy',mmap_mode='r') if (self.root/'fit.npy').exists() else self.train['x']
        self.ids=self.train['ids']
        self.x=self.eval['x']
        self.y=self.eval['y']
        self.valid=self.val['x']
        assert len(self.x)==len(np.unique(self.eval['ids']))==10000
        self.names=json.loads((self.root/'features.json').read_text())
        categories=['protocol','flag','service','proto','state']
        def group(n):
            return next((c for c in categories if n.startswith(c+'_')),n)
        self.groups=list(dict.fromkeys(map(group,self.names)))
        self.columns=[np.flatnonzero([group(n)==g for n in self.names]) for g in self.groups]
        self.lo,self.hi=self.data.min(0),self.data.max(0)
        self.k,self.curve=choose_k(self.data)
        self.ids_fixed=np.random.default_rng(42).choice(len(self.data),100,replace=False)
        self.refs={}
        self.probes=self.data[np.random.default_rng(41).choice(len(self.data),min(len(self.data),10000),replace=False)]
        atomic(self.root/'schema.json',dict(columns=self.names,groups=self.groups,k=self.k,inertia=self.curve))
    def stage(self,kind,stage,tags,size):
        start=perf_counter()
        ref=self.refs.setdefault(kind,Frozen(self.root/'ref'/(kind+'.json')))
        models=[]
        values=[]
        rule_sets=[]
        trials=[]
        reference=ref.predict(self.x)
        validation=ref.predict(self.valid)
        for i,tag in enumerate(tags):
            seed=42+i
            model=Frozen(self.root/tag/(kind+'.json'))
            rng=np.random.default_rng(seed)
            if stage.startswith('E1'):
                sample=rng.choice(len(self.data),size,replace=False)
            elif stage.startswith('E2'):
                subset=bucket(self.ids,seed,int(stage.split('-')[1]))
                sample=rng.choice(subset,size,replace=False)
            else:sample=self.ids_fixed
            bg=self.data[sample]
            t=perf_counter()
            phi=model.explain(self.x,bg)
            elapsed=perf_counter()-t
            grouped=np.column_stack([phi[:,cols].sum(1) for cols in self.columns])
            np.testing.assert_allclose(phi.sum(1),grouped.sum(1),atol=1e-7)
            values.append(grouped)
            if not model.linear: del model.paths
            models.append(model)
            t=perf_counter()
            cluster_seed=seed if stage.startswith(('E1','E2')) else 42
            rules,idx,centers,agreement=build(model,bg,self.x,self.k,cluster_seed,(self.lo,self.hi))
            box_seconds=perf_counter()-t
            rule_sets.append((rules,idx))
            trials.append(dict(tag=tag,seed=seed,background=self.ids[sample].tolist(),runtime=elapsed,
                castle_seconds=box_seconds,local_rule_fidelity=agreement,additivity=model.error,
                accuracy=detection(self.y,model.raw),fit_seconds=model.meta['seconds']))
            if i==0 and stage=='E0':
                atomic(self.root/(kind+'-pivots.json'),dict(centers=centers.tolist(),local=surrogate(model,centers,self.x,self.probes)))
        values=np.stack(values)
        cut=len(models)//2
        if stage=='E0':
            np.testing.assert_array_equal(values[0],values[1])
            np.testing.assert_array_equal(rule_sets[0][1],rule_sets[1][1])
        rules=select_rules([r for r,_ in rule_sets[:cut]],self.valid,validation)
        summary=[]
        for model in models[cut:]:
            seen=np.zeros((2,len(self.x)),bool)
            answers=np.full(len(self.x),-1)
            for rule,_,_,_ in rules:
                mask=matches(rule,self.x)
                seen[rule[2]]|=mask
                answers[mask&(answers<0)]=rule[2]
            hit=answers>=0
            summary.append(dict(coverage=float(hit.mean()),conflict=float(seen.all(0).mean()),
                                fidelity=float((answers[hit]==model.predict(self.x)[hit]).mean()) if hit.any() else None))
        pairs={str(k):stability(values,k) for k in [5,10]}
        details=cards(values,self.groups,self.columns,reference,models,self.x,None)
        return dict(dataset=self.ds,model=kind,stage=stage,rows=len(self.x),trials=trials,pairs=pairs,
                    rule_pairs=[compare(a,b) for a,b in combinations(rule_sets,2)],
                    cards=details,rules=[dict(**mask_rule(r),frequency=f,precision=p,new_coverage=c) for r,f,p,c in rules],
                    rule_validation=summary,wall_seconds=perf_counter()-start)

def available(ds):
    root=ROOT/ds
    for stage,tags,size in conditions(ds):
        for kind in ['lr','svm','gbt']:
            out=root/'paired'/kind/(stage+'.json')
            if not out.exists() and all((root/t/(kind+'.json')).exists() for t in tags):
                yield kind,stage,tags,size,out

def execute():
    studies={}
    while True:
        advanced=False
        for ds in [v for v in ('nsl','unsw','cic') if not set(sys.argv[1:])&{'nsl','unsw','cic'} or v in sys.argv]:
            for kind,stage,tags,size,out in available(ds):
                if ds not in studies:studies[ds]=Study(ds)
                print(ds,kind,stage,flush=True)
                out.parent.mkdir(parents=True,exist_ok=True)
                atomic(out,studies[ds].stage(kind,stage,tags,size))
                advanced=True
        if not advanced:
            if '--follow' not in sys.argv:return
            if all((ROOT/ds/tag/'gbt.json').exists() for ds in ('nsl','unsw','cic') for _,tags,_ in conditions(ds) for tag in tags):
                return
            time.sleep(20)

if __name__=='__main__':
    with threadpool_limits(1):execute()

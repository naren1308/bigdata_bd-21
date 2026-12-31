"""MLlib fits with immutable split IDs and resumable per-model checkpoints."""
from pathlib import Path
import os,json,time,hashlib
import numpy as np
from pyspark.sql import SparkSession,functions as F
from pyspark.ml.classification import LogisticRegression,LinearSVC,GBTClassifier
from pyspark.ml.feature import VectorAssembler
from sklearn.metrics import classification_report,roc_auc_score,average_precision_score,confusion_matrix

ROOT=Path('results/mllib')
import yaml
SETTINGS=yaml.safe_load(Path('config.yaml').read_text())
SEEDS=SETTINGS['mllib']['seeds']
assert SEEDS==list(range(42,52))

CONFIG=dict(linear=dict(maxIter=100,regParam=.01),trees=dict(maxIter=50,maxDepth=5,stepSize=.1,seed=42))
assert CONFIG['linear']==SETTINGS['linear']
assert CONFIG['trees']==dict(**SETTINGS['gbt'],seed=SETTINGS['seed'])
def counts(ds):
    return SETTINGS['study']['counts']+([SETTINGS['mllib']['cic_extra']] if ds=='cic' else [])

def freeze(ds):
    dest=ROOT/ds
    dest.mkdir(parents=True,exist_ok=True)
    if ds=='nsl':
        from study import read,encode
        tr,y,_=read('Train')
        te,z,_=read('Test')
        meta=np.load('results/E4/split.npz')
        a,b,c=[meta[k] for k in ('train','validation','test')]
        train,rest,names=encode(tr[a],np.vstack([tr[b],te[c]]))
        splits=[(train,y[a],a),(rest[:len(b)],y[b],b),(rest[len(b):],z[c],c)]
    else:
        src=Path('data',ds)
        names=json.loads((src/'manifest.json').read_text())['features']
        splits=[]
        for tag in ('train','validation','evaluation'):
            block=np.load(src/(tag+'.npz'))
            splits.append((block['x'],block['y'],block['ids']))
    for tag,(x,y,ids) in zip(['fit','val','eval'],splits):
        assert len(np.unique(ids))==len(ids) and np.isfinite(x).all()
        np.savez(dest/(tag+'.npz'),x=x.astype('float64'),y=y,ids=ids)
        if tag=='fit':
            np.savetxt(dest/'features.csv',np.column_stack([ids,y,x]),delimiter=',',fmt='%.17g')
    (dest/'features.json').write_text(json.dumps(names))

def bucket(ids,seed,k):
    return np.flatnonzero(np.fromiter((int.from_bytes(hashlib.blake2b(f'{seed}:Train-{i}'.encode(),digest_size=8).digest(),'big')%k==0 for i in ids),bool))

def jobs(ds):
    yield 'ref',2,42
    for k in counts(ds):
        if ds=='nsl' and k!=2:yield f'E4-{k}',k,42
        for seed in SEEDS:
            yield f'E3-{k}-{seed}',k,seed
            yield f'size-{k}-{seed}',k,seed

def train(spark,ds):
    folder=ROOT/ds
    if not (folder/'features.json').exists():freeze(ds)
    train=np.load(folder/'fit.npz')
    ids=train['ids']
    names=json.loads((folder/'features.json').read_text())
    columns=['v'+str(i) for i in range(len(names))]
    frame=spark.read.schema(','.join(c+' double' for c in ['id','label']+columns)).csv(str((folder/'features.csv').resolve()))
    base=VectorAssembler(inputCols=columns,outputCol='features').transform(frame).select('id','label','features').cache()
    assert base.count()==len(ids)
    for tag,k,seed in jobs(ds):
        checkpoint=folder/tag
        checkpoint.mkdir(exist_ok=True)
        if (checkpoint/'gbt.json').exists() and (checkpoint/'lr.json').exists() and (checkpoint/'svm.json').exists():continue
        if tag.startswith(('E3','size')):
            chosen=bucket(ids,seed,k) if tag.startswith('E3') else np.random.default_rng(seed).choice(len(ids),len(ids)//k,replace=False)
            np.save(checkpoint/'ids.npy',ids[chosen])
            path=(checkpoint/'ids.txt').resolve()
            np.savetxt(path,ids[chosen],fmt='%d')
            subset=spark.read.schema('id double').csv(str(path))
            part=base.join(F.broadcast(subset),'id','left_semi').repartition(2,F.xxhash64('id',F.lit(42)))
            expected=len(chosen)
        else:
            part=base.repartition(k,F.xxhash64('id',F.lit(42)))
            expected=len(ids)
        part=part.sortWithinPartitions('id').cache()
        assert part.count()==expected
        for kind,algo in [('lr',LogisticRegression(**CONFIG['linear'])),('svm',LinearSVC(**CONFIG['linear'])),('gbt',GBTClassifier(**CONFIG['trees']))]:
            dest=checkpoint/(kind+'.json')
            if dest.exists():continue
            print(ds,tag,kind,flush=True)
            start=time.perf_counter()
            model=algo.fit(part)
            info=dict(rows=expected,seed=seed,k=k,seconds=time.perf_counter()-start,config=CONFIG,spark=spark.version)
            if kind=='gbt':
                info['trees']=model.toDebugString
            else:
                info.update(weights=model.coefficients.toArray().tolist(),intercept=model.intercept)
            pending=dest.with_suffix('.pending')
            pending.write_text(json.dumps(info,allow_nan=False))
            pending.replace(dest)
        part.unpersist(blocking=True)
    base.unpersist(blocking=True)

if __name__=='__main__':
    spark=SparkSession.builder.master('local[4]').config('spark.ui.enabled','false').config('spark.driver.memory','4g').config('spark.sql.shuffle.partitions','4').config('spark.sql.adaptive.enabled','false').getOrCreate()
    spark.sparkContext.setLogLevel('ERROR')
    try:
        import sys
        for dataset in sys.argv[1:] or ('unsw','cic','nsl'):
            train(spark,dataset)
    finally:spark.stop()

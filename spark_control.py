"""Train full-data Spark controls on identical rows at each partition count."""
from pathlib import Path
import json, time
import numpy as np
from pyspark.sql import SparkSession, functions as F
from pyspark.ml.classification import LogisticRegression, LinearSVC, GBTClassifier
from pyspark.ml.feature import VectorAssembler
from sklearn.metrics import classification_report,roc_auc_score,average_precision_score,confusion_matrix
from study import read, encode
from sklearn.model_selection import train_test_split

def benchmark():
    train,y,_=read('Train')
    test,z,_=read('Test')
    fit,val=train_test_split(np.arange(len(y)),test_size=.2,stratify=y,random_state=42)
    ids,_=train_test_split(np.arange(len(z)),train_size=10000,stratify=z,random_state=42)
    x,t,names=encode(train[fit],test[ids])
    folder=Path('results/E4')
    folder.mkdir(parents=True,exist_ok=True)
    np.savez(folder/'split.npz',train=fit,validation=val,test=ids,features=names)
    spark=SparkSession.builder.master('local[4]').config('spark.ui.enabled','false').config('spark.driver.memory','3g').getOrCreate()
    spark.sparkContext.setLogLevel('ERROR')
    def frame(tag,data,labels,indices):
        file=folder/(tag+'.csv')
        np.savetxt(file,np.column_stack([indices,labels,data]),delimiter=',',fmt='%.17g')
        cols=['v'+str(i) for i in range(data.shape[1])]
        table=spark.read.schema(','.join(c+' double' for c in ['id','label']+cols)).csv(str(file.resolve()))
        return VectorAssembler(inputCols=cols,outputCol='features').transform(table).select('id','label','features')
    base=frame('fit',x,y[fit],fit).cache()
    evaluation=frame('evaluation',t,z[ids],ids).cache()
    assert base.count()==len(fit) and evaluation.count()==10000
    for k in [2,4,8]:
        part=base.repartition(k,F.xxhash64('id',F.lit(42))).sortWithinPartitions('id').cache()
        assert part.count()==len(fit)
        for name,algo in [('lr',LogisticRegression(maxIter=100,regParam=.01)),('svm',LinearSVC(maxIter=100,regParam=.01)),('gbt',GBTClassifier(maxIter=50,maxDepth=5,seed=42))]:
            target=folder/f'{name}-{k}.json'
            if target.exists(): continue
            print(name,k,flush=True)
            start=time.perf_counter()
            model=algo.fit(part)
            rows=model.transform(evaluation).orderBy('id').select('id','label','prediction','rawPrediction').collect()
            actual,pred,score=np.array([(r.label,r.prediction,r.rawPrediction[1]) for r in rows]).T
            assert np.array_equal([r.id for r in rows],np.sort(ids))
            tn,fp,fn,tp=confusion_matrix(actual,pred).ravel()
            metrics=classification_report(actual,pred,output_dict=True,zero_division=0)
            metrics.update(roc_auc=roc_auc_score(actual,score),average_precision=average_precision_score(actual,score),fpr=fp/(tn+fp),seconds=time.perf_counter()-start)
            if name!='gbt':
                weights=model.coefficients.toArray()
                np.testing.assert_allclose(t[np.argsort(ids)]@weights+model.intercept,score,atol=1e-6)
                metrics.update(weights=weights.tolist(),intercept=model.intercept)
            else:
                metrics.update(importance=model.featureImportances.toArray().tolist())
                (folder/f'trees-{k}.txt').write_text(model.toDebugString)
            np.save(folder/f'{name}-{k}.npy',score)
            target.write_text(json.dumps(metrics,allow_nan=False))
        part.unpersist()
    spark.stop()

if __name__=='__main__':
    benchmark()

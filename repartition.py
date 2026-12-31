"""Check explanation invariance after Spark redistributes a frozen evaluation frame."""
from pathlib import Path
import json
import numpy as np
from pyspark.sql import SparkSession,functions as F
from compare_spark import parse_trees,explain

def main():
    root=Path('results/E4')
    n=len(np.load(root/'split.npz')['features'])
    bg=np.loadtxt(root/'fit.csv',delimiter=',',max_rows=100)[:,2:]
    original=np.loadtxt(root/'evaluation.csv',delimiter=',')
    expected=original[np.argsort(original[:,0])]
    spark=SparkSession.builder.master('local[2]').config('spark.ui.enabled','false').getOrCreate()
    spark.sparkContext.setLogLevel('ERROR')
    try:
        schema=','.join(f'f{i} double' for i in range(n+2))
        frame=spark.read.schema(schema).csv(str((root/'evaluation.csv').resolve()))
        result={}
        for parts in (2,4,8):
            reordered=frame.repartition(parts,F.xxhash64('f0',F.lit(42)))
            assert reordered.rdd.getNumPartitions()==parts
            rows=np.array([tuple(row) for row in reordered.collect()])
            np.testing.assert_array_equal(rows[np.argsort(rows[:,0])],expected)
            x=rows[:,2:]
            result[parts]={}
            for kind in ['lr','svm','gbt']:
                params=json.loads((root/f'{kind}-2.json').read_text())
                if kind=='gbt':
                    values,_=explain(parse_trees(root/'trees-2.txt',x),bg,x)
                else:
                    values=(x-bg.mean(0))*params['weights']
                values=values[np.argsort(rows[:,0])]
                if parts==2:
                    np.save(root/f'{kind}-frozen.npy',values)
                reference=np.load(root/f'{kind}-frozen.npy')
                np.testing.assert_array_equal(reference,values)
                result[parts][kind]=float(abs(reference-values).max())
            print(parts,result[parts],flush=True)
        (root/'repartition.json').write_text(json.dumps(result,indent=2))
    finally:
        spark.stop()
if __name__=='__main__':main()

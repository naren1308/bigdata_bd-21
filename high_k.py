"""Assign a disjoint set of partition counts to a separate local Spark driver."""
import sys
from pathlib import Path
import mllib
from pyspark.sql import SparkSession

if __name__=='__main__':
    ks=set(map(int,sys.argv[1:]))
    assert ks and ks<={8,16}
    plan=[spec for spec in mllib.jobs('cic') if spec[1] in ks]
    assert len(plan)==20*len(ks)
    spark=SparkSession.builder.master('local[2]').config('spark.ui.enabled','false').config('spark.driver.memory','4g').config('spark.sql.shuffle.partitions','4').config('spark.sql.adaptive.enabled','false').getOrCreate()
    spark.sparkContext.setLogLevel('ERROR')
    try:
        mllib.jobs=lambda ds:iter(plan)
        mllib.train(spark,'cic')
    finally:spark.stop()

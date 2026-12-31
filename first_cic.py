"""Early validation of the frozen CIC split, using the same estimator settings."""
import mllib
from pyspark.sql import SparkSession
from pathlib import Path
import sys

def main(limit):
    spark=SparkSession.builder.master('local[2]').config('spark.ui.enabled','false').config('spark.driver.memory','5g').config('spark.sql.shuffle.partitions','4').config('spark.sql.adaptive.enabled','false').getOrCreate()
    spark.sparkContext.setLogLevel('ERROR')
    planned=list(mllib.jobs('cic'))
    try:
        mllib.jobs=lambda ds:iter(planned[:limit])
        mllib.train(spark,'cic')
    finally:
        spark.stop()
if __name__=='__main__':
    main(int(sys.argv[1]))

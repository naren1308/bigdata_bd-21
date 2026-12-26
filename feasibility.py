"""Generate synthetic Review 1 fixtures and measure Spark partition effects."""
import json
from pathlib import Path
import numpy as np
import yaml
from sklearn.datasets import make_classification
from pyspark.sql import SparkSession
from pyspark.ml.classification import LogisticRegression, LinearSVC, GBTClassifier
from pyspark.ml.linalg import Vectors

cfg = yaml.safe_load(Path("config.yaml").read_text())
seed = cfg["seed"]
out = Path("artifacts").resolve()
out.mkdir(exist_ok=True)
spark = SparkSession.builder.master("local[2]").appName("BD21").getOrCreate()
spark.sparkContext.setLogLevel("ERROR")
results = {}


def frame(d):
    x, y = make_classification(n_samples=cfg["rows"], n_features=d,
                               n_informative=d//2, n_redundant=2, random_state=seed)
    df = spark.createDataFrame([(i, Vectors.dense(v), float(y[i]))
                                for i, v in enumerate(x)], ["id", "features", "label"])
    return x, df


def trees(df, x, name):
    model = GBTClassifier(seed=seed, **cfg["gbt"]).fit(df)
    if name:
        model.write().overwrite().save(str(out/name))
        scores = model.transform(df.filter("id < 1000")).orderBy("id").select("rawPrediction").collect()
        np.savez(out/name, x=x, raw=[r[0][1] for r in scores], weights=model.treeWeights)
    return model.featureImportances.toArray()


x, base = frame(cfg["features"])
samples = {}
for k in cfg["partitions"]:
    df = base.repartition(k).cache()
    samples[k] = {r.id for r in df.sample(False, 0.01, seed).select("id").collect()}
    if k in (2, 32):
        values = {}
        for cls in (LogisticRegression, LinearSVC):
            values[cls.__name__] = cls(**cfg["linear"]).fit(df).coefficients.toArray()
        values["GBT_importance"] = trees(df, x, "full" if k == 2 else None)
        if k == 2:
            baseline = values
        else:
            results["max_abs_change_2_vs_32"] = {
                n: float(max(abs(v-baseline[n]))) for n, v in values.items()}
    df.unpersist()
    print("Finished", k, flush=True)
results["sample_sizes_2_8_and_overlap"] = [len(samples[2]), len(samples[8]),
                                           len(samples[2] & samples[8])]
x, small = frame(6)
trees(small.repartition(2).cache(), x, "small")
spark.stop()
Path("partitions.json").write_text(json.dumps(results, indent=2)+"\n")

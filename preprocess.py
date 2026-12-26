"""Prepare the official NSL-KDD splits locally. No model training."""
import hashlib
from pathlib import Path
from urllib.request import urlretrieve
from pyspark.sql import SparkSession, functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler

root = Path("data")
root.mkdir(exist_ok=True)
checksums = {
    "Train": "1b86d2f957b33082081bba410fe129b475efebcc13c9014c3f447c8271aadf95",
    "Test": "fa46b0935342616aa83b7c2578db355b6a7aaabbc492248172c7a1e8b7ab8f84",
}
spark = SparkSession.builder.master("local[2]").appName("NSL-KDD").getOrCreate()
cats = ["protocol", "service", "flag"]
nums = [f"x{i}" for i in range(41) if i not in (1, 2, 3)]
fields = ["x0", *cats, *nums[1:], "attack", "difficulty"]


def read(split):
    path = root / (split+".txt")
    if not path.exists():
        urlretrieve("https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDD"
                    + split + "+.txt", path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != checksums[split]:
        raise ValueError(f"Unexpected file contents for {split}")
    # The checksum fixes the line order, including any duplicate rows.
    lines = path.read_text().splitlines()
    df = spark.createDataFrame([(f"{split}-{i}", s) for i, s in enumerate(lines)],
                               ["id", "line"])
    schema = ", ".join(f"{f} {'DOUBLE' if f in nums else 'STRING'}" for f in fields)
    parsed = df.select("id", F.from_csv("line", schema, {"mode": "FAILFAST"}).alias("r"))
    return parsed.select("id", "r.*").withColumn("label", (F.col("attack") != "normal").cast("double"))


train = read("Train").cache()
idx = [c+"_idx" for c in cats]
hot = [c+"_vec" for c in cats]
pipeline = Pipeline(stages=[
    StringIndexer(inputCols=cats, outputCols=idx, handleInvalid="keep"),
    OneHotEncoder(inputCols=idx, outputCols=hot, dropLast=False),
    VectorAssembler(inputCols=nums+hot, outputCol="features"),
]).fit(train)
pipeline.write().overwrite().save("data/encoder")
for name, df in [("Train", train), ("Test", read("Test"))]:
    encoded = pipeline.transform(df).select("id", "features", "label")
    encoded.write.mode("overwrite").parquet(f"data/{name}.parquet")
spark.stop()

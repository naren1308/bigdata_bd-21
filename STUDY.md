# NSL-KDD local study

Run from bd21 in PowerShell with Python 3.11. The data folder needs Train.txt and Test.txt from the Review 1 download in preprocess.py. The supplied workspace already contains both verified files.

~~~powershell
python -m venv env-study
.\env-study\Scripts\python -m pip install numpy==2.4.6 scipy==1.17.1 scikit-learn==1.9.1 pyyaml==6.0.5 threadpoolctl==3.6.0
.\env-study\Scripts\python study.py --rows 100 --runs 4
.\env-study\Scripts\python report.py results/lr-paired
~~~

Use --model svm or --model gbt for the other estimators. GBT also needs shap. Defaults use config.yaml. Each execution replaces the report for that estimator.

The first 80% stratified random training split fits the scaler, categorical vocabulary and classifier. Validation selects rules. Test IDs stay fixed. IDs are zero-based source line numbers. Numeric names use zero-based NSL-KDD columns. Class 1 means attack. Linear contributions explain the decision margin. Each run checks reconstruction against the average background margin.

In report.json, pairs are Jaccard and Kendall tau-b in run combination order. Null means undefined. Cards use reference predicted class and feature budget as keys. Frequency and scores follow the features array. The first half of runs selects features and boxes. The second half evaluates feature summaries. Rule fidelity measures agreement with the reference on covered records. Rule bounds use standardized numeric and one-hot coordinates. Matching rounded bounds group rules and the first member supplies exact limits. KMeans uses the background as its sample, so E1 rule changes include cluster fitting variation.

The pilot uses a single local process. The original Spark scripts and their separate Linux environment are described in README.md.

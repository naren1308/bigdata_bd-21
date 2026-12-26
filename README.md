# BD-21 · Review 1

[Review 1 progress and measured results](REVIEW1.md)

**Explanation stability and global summaries across partitions**

When Spark divides the same records differently, do the same features still explain a prediction? Review 1 checks whether we can measure this effect. The experiment uses generated data. It does not measure intrusion detection performance.

## Reproduce the checks

Use Python 3.12 and Java 21 with JAVA_HOME set. Run from the repository root in a virtual environment. The tested environment was Linux with two local Spark workers (threads).

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python feasibility.py
python explain.py
```

On Windows PowerShell activate with `.venv\Scripts\Activate.ps1`. Wait for the first script to finish before starting the second. Each run replaces its local outputs.

1. **Partition checks** — `feasibility.py` uses the seed and settings in `config.yaml`. It fits logistic regression, LinearSVC and gradient-boosted trees on all 20,000 synthetic rows with 40 features using 2 and 32 partitions. It compares coefficients or normalized feature importances and checks the intersection of two seeded 1% samples by row ID. See [partitions.json](partitions.json).
2. **Explanation checks** — `explain.py` reads the saved Spark trees, applies their weights and checks whether the baseline plus contributions recovers the positive-class raw score for 1,000 rows. It handles continuous splits only. On a second six-feature model it enumerates all 64 coalitions for ten rows using the converted predictor and 100 background rows. Both checks fail above an absolute tolerance of 0.00001. See [shap_results.json](shap_results.json).
3. **Background sensitivity** — the same 1,000 training rows are explained twice with disjoint sets of 100 other training rows. Rank by absolute SHAP value, break ties by feature index and average intersection over union per row. Single-run timings exclude explainer setup and vary by machine.

## Optional NSL-KDD preparation

Run `python preprocess.py` to download [KDDTrain+ and KDDTest+](https://github.com/defcom17/NSL_KDD) and verify their SHA-256 checksums. The script retains source line IDs, labels normal as 0 and attacks as 1, and excludes difficulty and attack names from features. It fits categorical encoding on training rows only, with an unknown category for unseen values. Encoders and Parquet splits stay under ignored `data/`. No real-data classifiers are trained.

## Scope

These checks separate sampling effects from changes in model parameters. They do not establish stability of local explanations across partition-trained models. Real-data model evaluation, CASTLE rules, the full stability experiments and global summaries remain future work.

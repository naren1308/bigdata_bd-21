# BD-21 reproduction guide

## Which results to use

The release report reads only the Spark files under results/mllib with the paired tag. The additional reference checkpoints in results/E4 provide an independent NSL control for the partition-order tests. The study uses ten thousand fixed evaluation IDs per dataset. Seeds 42 through 51 are ordered and the first five runs define the summary. Each model JSON describes all coefficients or all weighted tree paths. The frozen feature schema and split lists fix the input contract.

## One-command run

1. Use the project directory with Python 3.11, Java 17, four local cores and room for both the original files and training caches. The pipeline imports the local JDK package when JAVA_HOME is empty. The requirements list includes plotting and offline rendering.
2. Install the project requirements into a new virtual environment. Run the commands in README.md. Use the same directory for every step. For Windows, keep the temporary Spark launcher path relative and free of spaces.
3. Run **python run_pipeline.py all** from a fresh project copy. Run each step sequentially on a single machine. The training queue skips completed models. Use a fresh results folder after changing datasets or settings to avoid mixing checkpoints.
4. Use **python run_pipeline.py release** to regenerate verification, plots, class cards, the manuscript and the two ZIP files after all models and scores have been stored. Inspect research/REPORT.md and the self-contained research/BD-21.html. The HTML contains embedded plots and the additional analyst cards. The results ZIP omits the original network records. The reference ZIP contains all nine exported reference predictors, fitted feature order, IDs, configuration, and source hashes.

## Stages and invariants

- inputs downloads files specified in sources.json and verifies their SHA-256 digests. NSL uses the official training vocabulary and a separate held-out file. UNSW uses the 175,341-row training side and 82,332-row test side. Split by row count because the mirror swaps the filenames. For CIC the complete stratified fit consists of 1,585,216 flows. The files under data/cic originally served the pilot. full_cic.py refits imputation and scaling over the whole fit split and freezes the full study in results/mllib/cic. The classifiers omit identifiers, timestamps and target metadata. Numeric cleaning statistics and categorical vocabularies come only from the fit IDs. Validation does not participate in training.
- train runs the MLlib logistic, linear SVC and gradient-boosted tree estimators. It writes immutable, individually resumable JSON checkpoints, not pickle files. The local Spark drivers process the same estimator configuration on binary targets. Some independent dataset and K blocks ran concurrently. A second Spark driver trained the disjoint K=8 and K=16 CIC blocks. The main driver found these checkpoints already present when it reached those counts. The principal driver skips existing checkpoints.
- explain performs E0, E1, E2, E3, the independent size control and NSL E4. Only results/mllib/*/paired participates in the main publication. The E1 and E2 summary tests must retain separate model objects so each held-out run uses its own background for fidelity. The systematic class summary split is verified independently by split_summary.py. For fresh experiments with fewer than 10 seed runs the release gates will deliberately fail.
- release compares exact raw-score SHAP against all coalitions of a small game, validates saved populations, model dimensions, checksums, rule-card limits, seed membership and the number of held-out trials. The report uses the training summary and five held-out models. Intervals on numeric coordinates are in standardized units. One-hot contributions are summed within their source feature. First-run reference features define the rank comparison.
- check verifies the split and condition artifacts that exist. It allows interrupted experiments. A passing check alone does not certify a release. Only release enforces all 615 study fits, 138 paired conditions and 96 independent summary checks.

## Data sharing

Share the archived reference predictors and the same split manifest with the partner team. Match the frozen row ordering and preprocessing before comparing scores. No independent partner sign-off is implied. The local pilot and historical feasibility scripts below are retained for comparison. Their training limits, metrics and runtime numbers are separate from the MLlib report.

## Historical pilot

# BD-21 execution record

## Reproduce the measurements

Run PowerShell in this directory. The local dependencies installed for these experiments are under .deps and .plots. The original Review 1 files have a separate requirements.txt.

~~~powershell
$env:PYTHONPATH=(Resolve-Path .deps).Path
$env:JAVA_HOME="$env:PYTHONPATH\jdk4py\java-runtime"
$env:SPARK_LOCAL_IP='127.0.0.1'
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
python verify_study.py
python spark_control.py
python compare_spark.py
python datasets.py unsw
python datasets.py cic
python batch.py 1 nsl-lr nsl-svm nsl-gbt unsw-lr unsw-svm unsw-gbt cic-lr cic-svm cic-gbt
python results_table.py
$env:PYTHONPATH="$env:PYTHONPATH;$pwd\.plots"
python figures.py
~~~

Use a fresh output directory for changed code, split settings or parameters. The study resumes an existing report by condition name and checks the command arguments. The Spark script skips existing result files. Run one worker for limited RAM. Python 3.11, Java 17 and Spark 3.5.5 were used locally. See environment-study.txt for versions.

## Data provenance and splits

- NSL-KDD uses the checksums in preprocess.py. Test and training IDs are zero-based within separate source files. Test labels never enter the feature vector.
- UNSW-NB15 comes from the Mireu-Lab/UNSW-NB15 CSV mirror on Hugging Face. The 175,341-row test.csv supplies the training side, and train.csv has 82,332 evaluation records. The class counts identify the split. ID and attack category are excluded.
- CIC-IDS2017 uses the eight MachineLearningCSV files mirrored by c01dsnap/CIC-IDS2017. The official_split.npz filename stores our own seeded 70/30 split of the 2,830,743 rows. The experiment uses 100,000 stratified training-side records because of local memory pressure. The training sample supplies 80,000 fit and 20,000 validation records. IDs refer to the concatenated files in lexicographic order. The repeated forward-header column is discarded. Numeric infinities are imputed with training medians. The dataset contains recurring flows and the random split can place related flows on both sides.

Data files and raw results are local and ignored by Git. The manifests list SHA-256 digests, class counts and feature order. The evaluation IDs are sampled once with stratification. The datasets use a binary attack target. The original features use training-set scaling, with one-hot groups summed before ranking in the grouped reports.

## Interpretation

E4 fits MLlib classifiers on identical frozen numeric rows, sorts by row ID within each partition and compares held-out scores. The Spark controls use 100 optimizer iterations with 0.01 regularization or 50 boosting trees with depth five. compare_spark.py reconstructs the trees from Spark's saved numeric splits, checks every raw score and reports pairwise agreement. The first 100 fit rows supply a common background for this comparison.

The other conditions use local scikit-learn implementations. E0 duplicates identical inputs within one process. Each varied condition uses seeds 42 through 51. The deployment simulation chooses one hash bucket per seed. Fixed-size samples are redrawn independently across seeds. E3 explanations have the same 100 background records throughout. The GBT implementation integrates empirical leaf indicators exactly on the decision margin. The verification script compares an independent exhaustive calculation with all six contributions and checks every masked coalition. No SHAP reference subsampling is applied.

Rules use four KMeans clusters, majority predicted class, coordinate ranges and a 95% range filter. Same-class boxes are grouped at mean Jaccard and interval similarity of 0.7. Median conditions, validation precision and newly covered records determine selection. The first matching rule wins. Uncovered rows are counted separately. Rule explanations are a simplified box method. Local rule overlap in the CSV uses sets of active conditions, so identical geometry may conceal different predicted classes. Interpret coverage and conflict alongside that statistic.

The five discovery runs rank features using normalized median importance times top-k frequency times per-record modal sign agreement. A selection needs frequency at least 0.6. The other five runs test masking fidelity. The model prediction defines the alert class. Summary fidelity is agreement with the detector, distinct from correctness against ground truth. Local and MLlib runs have different training implementations. Treat them as separate studies. Inspect convergence warnings before using a model for substantive conclusions.

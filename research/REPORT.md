# BD-21 · Explanation stability and global summaries across partitions



Final evaluation



## Findings on the same 10,000 records per dataset



Across the nine MLlib classifiers, one-bucket training at K=8 gave a median top-five Jaccard of 0.827. Resampling only a 100-record background gave 0.825. The largest loss occurred for UNSW-NB15 GBT (0.795 to 0.432). The median absolute gap between partition-background sampling and simple sampling was 0.009.



The size-matched control changed the interpretation. The median absolute difference between local training and equally sized random subsets was 0.048. The median Jaccard of the three boosted-tree runs was 0.535. At this K, the median rule score was 1.000.



Across the attack cards the median fidelity difference between stable and plain selection was +0.000. The weakest held-out fidelity was 37.4% for CIC-IDS2017 SVM. Treat that card as a prompt for individual review. The highest observed false-alarm rate was 42.2% for UNSW-NB15 SVM.



Read the detection table before using the global cards. If a model misses threats, an accurate account of that model will repeat its mistakes. The cards express directions relative to the empirical reference population. They do not predict the effect of intervening on a live network.



## Research question



When a supervised intrusion detector sees a different partition of training data, how much do the reasons for the same alert change? We separate input layout, background sampling, local fitting and optimization effects. Abstract scores refer to the attack decision margin.



## Detection quality



| Dataset | MLlib | Accuracy | Precision | Recall | F1 | ROC AUC | AP | FPR |

|---|---|---|---|---|---|---|---|---|

| NSL-KDD | LR | 0.741 | 0.913 | 0.601 | 0.725 | 0.870 | 0.909 | 0.075 |

| NSL-KDD | SVM | 0.742 | 0.913 | 0.605 | 0.727 | 0.830 | 0.891 | 0.076 |

| NSL-KDD | GBT | 0.796 | 0.967 | 0.665 | 0.788 | 0.926 | 0.934 | 0.030 |

| UNSW-NB15 | LR | 0.800 | 0.743 | 0.975 | 0.843 | 0.942 | 0.956 | 0.414 |

| UNSW-NB15 | SVM | 0.809 | 0.744 | 0.998 | 0.852 | 0.930 | 0.944 | 0.422 |

| UNSW-NB15 | GBT | 0.867 | 0.814 | 0.983 | 0.890 | 0.981 | 0.985 | 0.276 |

| CIC-IDS2017 | LR | 0.899 | 0.886 | 0.559 | 0.685 | 0.969 | 0.899 | 0.018 |

| CIC-IDS2017 | SVM | 0.920 | 0.857 | 0.711 | 0.777 | 0.962 | 0.893 | 0.029 |

| CIC-IDS2017 | GBT | 0.994 | 0.985 | 0.985 | 0.985 | 0.999 | 0.998 | 0.004 |



Recall measures attacks detected. FPR measures benign flows incorrectly sent for investigation. The same 10,000 stratified test records supply metrics within a dataset. Average precision (AP) is the stepwise precision-recall area.



The highest reference F1 was 0.985 for CIC-IDS2017 GBT. The largest benign false-positive rate was 42.2% for UNSW-NB15 SVM. Both depend on the split and class distribution.



## Background and training effects



For each reference detector we froze the inputs and background in E0. E1 resampled the background. E2 sampled the same number of background rows from one random bucket. E3 retrained the detector on a single bucket with the original background. The size control drew an equally sized fraction without hashing. Fewer rows and the identity of selected records both vary when the bucket count increases.



| Dataset | Model | K | E1 | E2 | E3 | Size | E3 − E1 | E3 SD | J10 | Tau-b | Rule |

|---|---|---|---|---|---|---|---|---|---|---|---|

| NSL-KDD | LR | 2 | 0.890 | 0.885 | 0.965 | 0.949 | 0.075 | 0.011 | 0.968 | 0.961 | 1.000 |

| NSL-KDD | LR | 4 | 0.890 | 0.869 | 0.929 | 0.921 | 0.039 | 0.018 | 0.917 | 0.935 | 1.000 |

| NSL-KDD | LR | 8 | 0.890 | 0.899 | 0.893 | 0.887 | 0.003 | 0.028 | 0.891 | 0.893 | 1.000 |

| NSL-KDD | SVM | 2 | 0.825 | 0.813 | 0.868 | 0.866 | 0.043 | 0.052 | 0.891 | 0.904 | 1.000 |

| NSL-KDD | SVM | 4 | 0.825 | 0.821 | 0.792 | 0.793 | -0.032 | 0.059 | 0.865 | 0.867 | 1.000 |

| NSL-KDD | SVM | 8 | 0.825 | 0.833 | 0.795 | 0.749 | -0.030 | 0.055 | 0.825 | 0.817 | 1.000 |

| NSL-KDD | GBT | 2 | 0.872 | 0.893 | 0.707 | 0.654 | -0.165 | 0.059 | 0.662 | 0.637 | 1.000 |

| NSL-KDD | GBT | 4 | 0.872 | 0.865 | 0.641 | 0.603 | -0.231 | 0.051 | 0.646 | 0.563 | 1.000 |

| NSL-KDD | GBT | 8 | 0.872 | 0.873 | 0.630 | 0.581 | -0.242 | 0.043 | 0.600 | 0.585 | 1.000 |

| UNSW-NB15 | LR | 2 | 0.892 | 0.888 | 0.982 | 0.989 | 0.090 | 0.009 | 0.961 | 0.974 | 1.000 |

| UNSW-NB15 | LR | 4 | 0.892 | 0.886 | 0.966 | 0.974 | 0.074 | 0.018 | 0.944 | 0.954 | 1.000 |

| UNSW-NB15 | LR | 8 | 0.892 | 0.929 | 0.957 | 0.949 | 0.066 | 0.018 | 0.921 | 0.930 | 1.000 |

| UNSW-NB15 | SVM | 2 | 0.911 | 0.901 | 0.911 | 0.880 | -0.000 | 0.057 | 0.881 | 0.858 | 1.000 |

| UNSW-NB15 | SVM | 4 | 0.911 | 0.881 | 0.885 | 0.905 | -0.026 | 0.054 | 0.874 | 0.866 | 1.000 |

| UNSW-NB15 | SVM | 8 | 0.911 | 0.915 | 0.851 | 0.885 | -0.060 | 0.061 | 0.854 | 0.835 | 1.000 |

| UNSW-NB15 | GBT | 2 | 0.795 | 0.796 | 0.580 | 0.598 | -0.215 | 0.087 | 0.576 | 0.606 | 1.000 |

| UNSW-NB15 | GBT | 4 | 0.795 | 0.808 | 0.501 | 0.550 | -0.294 | 0.075 | 0.525 | 0.564 | 1.000 |

| UNSW-NB15 | GBT | 8 | 0.795 | 0.824 | 0.432 | 0.530 | -0.363 | 0.078 | 0.466 | 0.451 | 1.000 |

| CIC-IDS2017 | LR | 2 | 0.781 | 0.792 | 0.977 | 0.977 | 0.196 | 0.012 | 0.988 | 0.989 | 1.000 |

| CIC-IDS2017 | LR | 4 | 0.781 | 0.830 | 0.912 | 0.964 | 0.131 | 0.059 | 0.983 | 0.976 | 1.000 |

| CIC-IDS2017 | LR | 8 | 0.781 | 0.773 | 0.836 | 0.914 | 0.055 | 0.121 | 0.920 | 0.946 | 1.000 |

| CIC-IDS2017 | LR | 16 | 0.781 | 0.798 | 0.783 | 0.770 | 0.002 | 0.140 | 0.871 | 0.921 | 1.000 |

| CIC-IDS2017 | SVM | 2 | 0.764 | 0.760 | 0.939 | 0.959 | 0.175 | 0.047 | 0.901 | 0.940 | 1.000 |

| CIC-IDS2017 | SVM | 4 | 0.764 | 0.751 | 0.929 | 0.921 | 0.165 | 0.046 | 0.887 | 0.932 | 1.000 |

| CIC-IDS2017 | SVM | 8 | 0.764 | 0.716 | 0.827 | 0.949 | 0.063 | 0.249 | 0.797 | 0.904 | 1.000 |

| CIC-IDS2017 | SVM | 16 | 0.764 | 0.745 | 0.705 | 0.723 | -0.060 | 0.281 | 0.727 | 0.887 | 1.000 |

| CIC-IDS2017 | GBT | 2 | 0.755 | 0.802 | 0.613 | 0.570 | -0.142 | 0.114 | 0.552 | 0.519 | 1.000 |

| CIC-IDS2017 | GBT | 4 | 0.755 | 0.753 | 0.543 | 0.554 | -0.212 | 0.098 | 0.572 | 0.559 | 1.000 |

| CIC-IDS2017 | GBT | 8 | 0.755 | 0.762 | 0.535 | 0.592 | -0.220 | 0.121 | 0.558 | 0.528 | 1.000 |

| CIC-IDS2017 | GBT | 16 | 0.755 | 0.774 | 0.469 | 0.454 | -0.286 | 0.123 | 0.513 | 0.454 | 1.000 |



At K=8, 5 of 9 comparisons had lower mean top-five Jaccard after local training than after background sampling alone. The smallest difference was -0.363 for UNSW-NB15 GBT. The median absolute gap between E2 and E1 was 0.009. The equivalent gap between E3 and the size control was 0.048.



J5 and J10 use intersection over union of each record’s top features after summing signed dummy contributions by field. Tau-b ranks absolute contributions on the first run’s 20 highest-importance features. Each comparison averages the fixed records, then all unordered run pairs. The SD describes pair dispersion. Pairs share seeds, so treating them as independent replicates would understate uncertainty. Rule stability averages active-feature Jaccard and mean interval intersection over union. Label agreement is reported separately.



![Background variation](E1-j5.png)



![Partition variation](E3-j5.png)



![Sampling and local fits](j5-bars.png)



![Rule and feature stability](rule_stability-bars.png)



![Box stability](E3-rule_stability.png)



## Do stable cards preserve decisions?



We split seeds into two consecutive groups of five. The first group discovers features using median normalized importance × selection frequency × per-record sign agreement. A feature needs at least three selections. We compare the result with equally sized mean-absolute and random selections. Each held-out model keeps the selected fields and averages the masked margin over its own reference rows. Coverage is the share of absolute grouped attribution retained. Analyst agreement counts overlap with each record’s own top k. This is an analyst proxy.



| Dataset | Model | Method | Fields | Half Jaccard | Fidelity | Coverage | Analyst agreement |

|---|---|---|---|---|---|---|---|

| NSL-KDD | LR | stable | 5 | 1.000 | 0.914 | 0.556 | 0.695 |

| NSL-KDD | LR | plain | 5 | 1.000 | 0.914 | 0.556 | 0.695 |

| NSL-KDD | LR | random | 5 | — | 0.782 | 0.274 | 0.418 |

| NSL-KDD | SVM | stable | 5 | 1.000 | 0.936 | 0.530 | 0.617 |

| NSL-KDD | SVM | plain | 5 | 1.000 | 0.936 | 0.530 | 0.617 |

| NSL-KDD | SVM | random | 5 | — | 0.727 | 0.226 | 0.316 |

| NSL-KDD | GBT | stable | 5 | 0.667 | 0.899 | 0.721 | 0.666 |

| NSL-KDD | GBT | plain | 5 | 0.667 | 0.899 | 0.721 | 0.666 |

| NSL-KDD | GBT | random | 5 | — | 0.057 | 0.020 | 0.007 |

| UNSW-NB15 | LR | stable | 5 | 1.000 | 0.995 | 0.579 | 0.765 |

| UNSW-NB15 | LR | plain | 5 | 1.000 | 0.995 | 0.579 | 0.765 |

| UNSW-NB15 | LR | random | 5 | — | 0.997 | 0.027 | 0.008 |

| UNSW-NB15 | SVM | stable | 5 | 1.000 | 0.998 | 0.710 | 0.830 |

| UNSW-NB15 | SVM | plain | 5 | 1.000 | 0.998 | 0.710 | 0.830 |

| UNSW-NB15 | SVM | random | 5 | — | 1.000 | 0.005 | 0.000 |

| UNSW-NB15 | GBT | stable | 4 | 0.600 | 0.971 | 0.569 | 0.502 |

| UNSW-NB15 | GBT | plain | 4 | 0.600 | 0.971 | 0.569 | 0.502 |

| UNSW-NB15 | GBT | random | 4 | — | 0.805 | 0.095 | 0.158 |

| CIC-IDS2017 | LR | stable | 5 | 1.000 | 0.617 | 0.383 | 0.539 |

| CIC-IDS2017 | LR | plain | 5 | 1.000 | 0.617 | 0.383 | 0.539 |

| CIC-IDS2017 | LR | random | 5 | — | 0.005 | 0.040 | 0.001 |

| CIC-IDS2017 | SVM | stable | 5 | 0.429 | 0.374 | 0.387 | 0.473 |

| CIC-IDS2017 | SVM | plain | 5 | 0.429 | 0.537 | 0.405 | 0.519 |

| CIC-IDS2017 | SVM | random | 5 | — | 0.008 | 0.048 | 0.026 |

| CIC-IDS2017 | GBT | stable | 5 | 1.000 | 0.517 | 0.586 | 0.549 |

| CIC-IDS2017 | GBT | plain | 5 | 1.000 | 0.517 | 0.586 | 0.549 |

| CIC-IDS2017 | GBT | random | 5 | — | 0.005 | 0.005 | 0.001 |



Stability weighting improved attack-card fidelity in 0 of 9 comparisons. The median change was +0.000. A blank half-overlap means there was no defined union.



![Held-out fidelity](fidelity-bars.png)



[Class cards, conditions, vote frequency and overlap](cards.md)



## CASTLE verification



MLlib predictions label each background. We select one cluster count per dataset by the largest normalized distance below the chord of the inertia curve from 2 through 40, using 3,000 training rows. Each cluster gets a majority label, a centroid and coordinate bounds. Every observation uses its nearest centroid. The global summariser drops conditions spanning at least 95% of the fit range, matches same-label boxes at 0.7 similarity and uses median bounds. Validation precision, frequency and incremental coverage rank up to five rules per label. Highest precision resolves conflicts. Coverage and agreement on covered records answer different questions.



We checked raw boxes separately from compressed rules. For the optional local stage, each of 100 probes receives 128 neighbours formed by interpolation with training donors. A weighted ridge fit uses inverse-one-plus-distance to every centroid. Interpolation can produce fractional indicator values. Pivot agreement measures the local fit at the probe, with no claim of causal meaning.



| Dataset | Model | Pivots | Purity | Box coverage | IoU | Q | Nearest fidelity | Surrogate fidelity |

|---|---|---|---|---|---|---|---|---|

| NSL-KDD | LR | 12 | 0.970 | 0.249 | 0.000 | 0.740 | 0.906 | 0.990 |

| NSL-KDD | SVM | 12 | 0.970 | 0.249 | 0.000 | 0.740 | 0.886 | 1.000 |

| NSL-KDD | GBT | 12 | 0.973 | 0.249 | 0.000 | 0.741 | 0.863 | 0.970 |

| UNSW-NB15 | LR | 13 | 0.968 | 0.289 | 0.000 | 0.752 | 0.927 | 1.000 |

| UNSW-NB15 | SVM | 13 | 0.999 | 0.289 | 0.000 | 0.763 | 0.939 | 1.000 |

| UNSW-NB15 | GBT | 13 | 0.961 | 0.289 | 0.000 | 0.750 | 0.861 | 0.940 |

| CIC-IDS2017 | LR | 15 | 0.989 | 0.407 | 0.000 | 0.799 | 0.957 | 0.960 |

| CIC-IDS2017 | SVM | 15 | 0.948 | 0.407 | 0.000 | 0.785 | 0.918 | 0.950 |

| CIC-IDS2017 | GBT | 15 | 0.912 | 0.407 | 0.000 | 0.773 | 0.886 | 0.870 |



| Dataset | Model | Feature J | Interval IoU | Same label | Covered | Covered fidelity | Conflict |

|---|---|---|---|---|---|---|---|

| NSL-KDD | LR | 1.000 | 1.000 | 1.000 | 0.250 | 0.992 | 0.000 |

| NSL-KDD | SVM | 1.000 | 1.000 | 1.000 | 0.250 | 0.992 | 0.000 |

| NSL-KDD | GBT | 1.000 | 1.000 | 1.000 | 0.250 | 0.992 | 0.000 |

| UNSW-NB15 | LR | 1.000 | 1.000 | 1.000 | 0.289 | 0.995 | 0.000 |

| UNSW-NB15 | SVM | 1.000 | 1.000 | 1.000 | 0.289 | 0.999 | 0.000 |

| UNSW-NB15 | GBT | 1.000 | 1.000 | 0.995 | 0.289 | 0.945 | 0.000 |

| CIC-IDS2017 | LR | 1.000 | 1.000 | 1.000 | 0.408 | 0.984 | 0.000 |

| CIC-IDS2017 | SVM | 1.000 | 1.000 | 1.000 | 0.408 | 0.927 | 0.000 |

| CIC-IDS2017 | GBT | 1.000 | 1.000 | 1.000 | 0.408 | 0.875 | 0.000 |



## Computation and reproducibility



Each empirical background has 50, 100, 500 or 1,000 actual training records. The exact linear margin attribution multiplies each coefficient by its departure from the background mean. For trees, each weighted Spark leaf is an indicator of split constraints. We enumerate the joint split pass patterns of the row and the empirical background. Shapley weights allocate the leaf value over features on which the two patterns differ, accounting for repeated splits. We check reconstruction before grouping and after grouping. No probability transformation enters the SHAP game.



![Measured runtime](E1-median_seconds.png)



The timing table gives explanation-only medians for ten seeds after loading the matrices. E0 provides the two-repeat check and E4 has three fits. Timings include CPU contention from concurrent local runs. They describe this computer.



[Measured runtimes and detection by seed](trials.csv) · [All paired stability measurements](stability.csv) · [Held-out summary comparisons](summaries.csv) · [Feature frequencies](selection.csv)



![NSL-KDD feature frequency](NSL-KDD-frequency.png)



![UNSW-NB15 feature frequency](UNSW-NB15-frequency.png)



![CIC-IDS2017 feature frequency](CIC-IDS2017-frequency.png)



## Scope and limitations



The public datasets use different traffic sources. A random CIC split can share repeated flows and collection-day artefacts across splits. Accuracy alone cannot show generalization to new campaigns. The two-class target merges different attack families. MLlib runs locally with Spark training and NumPy explanation on the driver. Sparse zero contributions can create tied rankings. The first-run rank reference and fixed tie order matter. The E3 experiment follows one hash bucket across ten different seeds. Only E4 changes Spark partition count while retaining the whole fit split.



The rule implementation follows the workflow definition of CASTLE. It uses a finite training background and explicit settings for cluster selection, neighbourhood sampling and surrogate regularization. The original authors’ exact software and the other team’s run manifest were unavailable.



## Evaluation sample and partition controls



| Dataset | Fit | Validation | Evaluated | Attacks | Columns | Distinct | Also in fit |

|---|---|---|---|---|---|---|---|

| NSL-KDD | 100778 | 25195 | 10000 | 5692 | 121 | 9989 | 231 |

| UNSW-NB15 | 140272 | 35069 | 10000 | 5506 | 192 | 8376 | 963 |

| CIC-IDS2017 | 1585216 | 396304 | 10000 | 1970 | 77 | 9773 | 1338 |



Record identity and feature equality differ. The last two columns count distinct transformed vectors among the alerts and alerts identical to at least one training vector. IDs were separated before scaling. Repeat vectors and random collection-day splits can make detection look easier.



The CIC fit uses the complete stratified training side after withholding validation. We reserved 70% of 2,830,743 records for training and validation together. The remaining 849,223 test records supplied the fixed evaluation sample. The explanation budget is separate. The UNSW mirror names the 175,341-row training side test.csv and the 82,332-row testing side train.csv. Official NSL train and test files supplied 125,973 and 22,544 rows.



### Where repartitioning matters



With a frozen scoring function the maximum absolute contribution difference was zero across 2, 4 and 8 Spark partitions. For the independent full-training NSL benchmark the flip count uses 2 as its reference. The final two columns aggregate the three pairwise comparisons per model.



| Estimator | Partitions | Changed decisions | Accuracy | ROC AUC | Mean J5 | Mean J10 |

|---|---|---|---|---|---|---|

| LR | 2 | 0 | 0.741 | 0.870 | 1.000 | 1.000 |

| LR | 4 | 0 | 0.741 | 0.870 | 1.000 | 1.000 |

| LR | 8 | 0 | 0.741 | 0.870 | 1.000 | 1.000 |

| SVM | 2 | 0 | 0.742 | 0.830 | 1.000 | 1.000 |

| SVM | 4 | 0 | 0.742 | 0.830 | 1.000 | 1.000 |

| SVM | 8 | 0 | 0.742 | 0.830 | 1.000 | 1.000 |

| GBT | 2 | 0 | 0.796 | 0.926 | 0.784 | 0.686 |

| GBT | 4 | 191 | 0.789 | 0.909 | 0.784 | 0.686 |

| GBT | 8 | 178 | 0.794 | 0.892 | 0.784 | 0.686 |



The control shows the effect of the execution layout after fitting again on all training rows. The same result cannot be inferred from a local fit on a smaller partition.



### Runtime checks



Times below are medians of three repetitions in seconds with B=100. Reference rows and alerts are loaded before timing. Reconstruction and the first score evaluation are included.



| Dataset | Model | 1,000 rows | 5,000 rows | 10,000 rows |

|---|---|---|---|---|

| cic | gbt | 2.105 | 4.070 | 8.667 |

| cic | lr | 0.001 | 0.005 | 0.009 |

| cic | svm | 0.001 | 0.006 | 0.012 |

| nsl | gbt | 2.005 | 4.830 | 9.042 |

| nsl | lr | 0.002 | 0.014 | 0.026 |

| nsl | svm | 0.001 | 0.011 | 0.018 |

| unsw | gbt | 1.979 | 3.411 | 6.314 |

| unsw | lr | 0.003 | 0.016 | 0.039 |

| unsw | svm | 0.003 | 0.019 | 0.034 |



### Variation across independent summary halves



| Selection | Feature-set overlap | Fidelity | Mass | Top-5 agreement |

|---|---|---|---|---|

| plain | 0.855 | 0.820 | 0.560 | 0.631 |

| random | — | 0.487 | 0.082 | 0.104 |

| stable | 0.855 | 0.802 | 0.558 | 0.626 |



This table macro-averages attack summaries with equal weight for each dataset and detector. When a stable summary uses fewer than five fields, baseline budgets follow it. Undefined half-overlaps are excluded.



### Detection after training on one eighth



| Dataset | Model | Mean F1 | Seed SD | Recall | FPR |

|---|---|---|---|---|---|

| CIC-IDS2017 | GBT | 0.988 | 0.003 | 0.986 | 0.003 |

| CIC-IDS2017 | LR | 0.699 | 0.038 | 0.577 | 0.018 |

| CIC-IDS2017 | SVM | 0.786 | 0.018 | 0.724 | 0.029 |

| NSL-KDD | GBT | 0.785 | 0.020 | 0.662 | 0.032 |

| NSL-KDD | LR | 0.733 | 0.005 | 0.612 | 0.076 |

| NSL-KDD | SVM | 0.732 | 0.008 | 0.611 | 0.077 |

| UNSW-NB15 | GBT | 0.889 | 0.004 | 0.981 | 0.276 |

| UNSW-NB15 | LR | 0.843 | 0.001 | 0.975 | 0.416 |

| UNSW-NB15 | SVM | 0.852 | 0.000 | 0.998 | 0.422 |



If the detector changes its class, changes to its explanation can be expected. Card membership uses the frozen reference class. Retrained model fidelity uses the corresponding held-out score.



## Verification record



Each three-model fit uses the same IDs, encoded columns and validation records. LR and SVM use 100 iterations and 0.01 regularization. GBT uses 50 depth-five trees with step size 0.1 and seed 42. Training is local Spark 3.5.5 on Java 17. Euclidean clustering, exact attribution, aggregation and the validation checks run on the driver. The fixed evaluation set is used once per run, with repeats paired by ID.



The exhaustive test uses six variable coordinates per fitted reference and 15 empirical donors, holding every other coordinate fixed. The six Shapley values are evaluated from all 64 coalitions, including independent masked-margin calculations. A separate audit checks every scorecard, record hashes, paired memberships and saved model parameters. The per-record additivity tolerance is 0.00001.



## Data sources



[NSL-KDD](https://www.unb.ca/cic/datasets/nsl.html) · [UNSW-NB15](https://research.unsw.edu.au/projects/unsw-nb15-dataset) · [CIC-IDS2017](https://www.unb.ca/cic/datasets/ids-2017.html). The frozen input inventory lists each mirror URL and SHA-256 digest.



## Literature



The base study explains Spark-based PSO clustering. Here we compare explanations for supervised intrusion classifiers across partition layouts, training subsets and resampled backgrounds. [Base study, 2024](https://journals.agh.edu.pl/csci/article/view/5891).



The CASTLE paper describes clustering, rule boxes, pivot proximity and surrogate regression. Our implementation follows these steps and documents the user-defined neighbourhood. [Published CASTLE methodology](https://link.springer.com/article/10.1007/s12559-024-10272-6).


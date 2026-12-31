# BD-21 measurements

## Spark full-training control on NSL-KDD

The same 10,000 held-out rows are compared across 2, 4 and 8 partitions. Prediction changes use 2 as the reference. Explanation similarity averages all three pairs after grouping one-hot columns.

| Model | Accuracy 2 / 4 / 8 | Changed predictions 4 / 8 | Jaccard 5 | Jaccard 10 |
|---|---|---|---:|---:|
| LR | 74.05% / 74.05% / 74.05% | 0 / 0 | 1.000 | 1.000 |
| SVM | 74.20% / 74.20% / 74.20% | 0 / 0 | 1.000 | 1.000 |
| GBT | 79.62% / 78.89% / 79.42% | 191 / 178 | 0.784 | 0.686 |

## Local paired experiments

Each completed condition uses the same 10,000 evaluation rows. E0 has one repeat pair. Other conditions have 45 pairs from ten seeds. These pairs share runs. Their spread describes variation and is unsuitable for independent-sample inference.

E1 draws a background of the indicated size. E2 draws 100 rows from hash bucket zero. E3 trains on that bucket with a frozen background. The size control samples an equally sized fraction without partitioning. The suffix is K for E2, E3 and size.

| Dataset | Model | Completed conditions | Accuracy | Attack recall |
|---|---|---:|---:|---:|
| nsl | lr | 14/14 | 74.97% | 61.81% |
| nsl | svm | 14/14 | 74.78% | 61.47% |
| nsl | gbt | 14/14 | 80.41% | 67.83% |
| unsw | lr | 14/14 | 81.10% | 97.37% |
| unsw | svm | 14/14 | 81.23% | 98.51% |
| unsw | gbt | 14/14 | 86.62% | 98.87% |
| cic | lr | 17/17 | 93.82% | 82.79% |
| cic | svm | 17/17 | 93.28% | 80.20% |
| cic | gbt | 17/17 | 99.74% | 99.44% |

The CSV gives pairwise mean Jaccard, population standard deviation, Kendall tau-b on the first run’s top 20, rule coverage, conflict and agreement on covered rows. The final three columns give held-out fidelity for the predicted attack class at budget five.

The local runs use scikit-learn, a fixed four-cluster box approximation, a five-seed discovery set and five evaluation seeds. Rule overlap describes feature sets only. Within each run the same background supplies both cluster training rows and SHAP reference rows.
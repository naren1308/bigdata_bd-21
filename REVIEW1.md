# BD-21 · Progress of project work for Review 1

We implemented a local PySpark feasibility check to study how data partitioning and background selection affect explanations. We generated 20,000 synthetic records with 40 features and trained logistic regression, linear SVM and gradient-boosted trees (50 trees, maximum depth 5). All measurements below come from this run on Linux with Python 3.12, Java 21 and two Spark threads.

| Check | Observed result |
|---|---:|
| Largest difference between reconstructed and Spark raw score, 40 features | 6.33 × 10⁻⁸ |
| Largest difference from exhaustive Shapley values, six features | 2.68 × 10⁻⁸ |
| Time to explain 1,000 rows with 100 and 500 background rows | 1.34 s and 5.92 s |
| Mean top-5 and top-10 Jaccard similarity across two backgrounds | 0.819 and 0.835 |
| Largest coefficient change from 2 to 32 partitions, LR and SVM | 1.94 × 10⁻¹³ and 5.55 × 10⁻¹⁶ |
| Largest absolute change in GBT feature importance | 0.0122 |
| Shared IDs in seeded 1% samples from 2 and 8 partitions | 1 shared ID out of samples of 232 and 194 |

The SHAP checks passed the 10⁻⁵ tolerance. Changing only the background changed which features appeared among the strongest explanations. A fixed random seed also yielded almost entirely different samples after repartitioning. Future comparisons should therefore keep evaluation IDs fixed and measure background variation separately. The GBT importance change alone cannot establish that local explanations changed.

We also verified NSL-KDD preprocessing. The official training split retained 125,973 unique row IDs (67,343 normal and 58,630 attacks). The test split retained 22,544 (9,711 normal and 12,833 attacks). Both produced 125 input columns after training-only encoding. These counts verify data preparation only. No intrusion detection accuracy or real-data explanation results are claimed.

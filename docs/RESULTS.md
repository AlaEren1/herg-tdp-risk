# Generated results

_Every table here is produced by `python -m src.report_tables` from the CSVs in `results/tables/`. Nothing is typed by hand._

## Run provenance


- ChEMBL release: `ChEMBL_37`
  (retrieved 2026-09-13T07:41:44+00:00)
- Raw activity rows: 22866
- Compounds modelled: 7888
- Seed: 20260913 · runtime 1588.8 s
- Git commit: `e4e94ecfef44e23bbc7ffbb67003aa281ad97d9e`


## Curation waterfall

| Step                    | Why                                                                                                   |   Rows in |   Rows out |   Dropped |
|:------------------------|:------------------------------------------------------------------------------------------------------|----------:|-----------:|----------:|
| raw_download            | everything ChEMBL returned for the target                                                             |     22866 |      22866 |         0 |
| target_exact            | guard against aggregate/ortholog targets in the response                                              |     22866 |      22866 |         0 |
| has_structure_and_value | a record without a structure or a number is unusable                                                  |     22866 |      19895 |      2971 |
| no_validity_comment     | ChEMBL flags these itself (outside typical range, transcription error)                                |     19895 |      19502 |       393 |
| assay_type_B_or_F       | binding or functional; excludes ADMET/toxicity summaries                                              |     19502 |      16938 |      2564 |
| convertible_units       | nM/uM/mM/M/pM converted; mass-based units dropped                                                     |     16938 |      16927 |        11 |
| positive_concentration  | log of a non-positive concentration is undefined                                                      |     16927 |      16927 |         0 |
| pic50_in_window         | outside [3.0, 10.5] is almost always a unit error                                                     |     16927 |      16927 |         0 |
| standardized            | RDKit parent structure: desalt, disconnect metals, neutralise                                         |     16927 |      16927 |         0 |
| drug_like_size          | MW 100.0-900.0, <= 70 heavy atoms                                                                     |     16927 |      16908 |        19 |
| endpoint_is_IC50        | Ki/Kd measure binding, not block; pooling them would add systematic bias                              |     16908 |      14274 |      2634 |
| exact_relation_only     | '>' records carry real information (inactive) but no number; kept separately                          |     14274 |      10168 |      4106 |
| aggregate_replicates    | median across papers; one row per inchikey_skeleton                                                   |     10168 |       7939 |      2229 |
| drop_conflicting        | robust spread (IQR, or range if <4 measurements) >2.0 log units means the papers cannot both be right |      7939 |       7888 |        51 |

## Negative control: shuffled labels

| Split    |   R² (shuffled labels) |   RMSE (shuffled) |   R² (real labels) |   RMSE (real) |
|:---------|-----------------------:|------------------:|-------------------:|--------------:|
| random   |                 -0.013 |             0.93  |              0.624 |         0.566 |
| scaffold |                 -0.024 |             0.853 |              0.427 |         0.638 |
| temporal |                 -0.013 |             0.896 |             -0.123 |         0.944 |

## How hard is each split?

| Protocol   |   Train |   Calib |   Test |   Median NN Tanimoto (test→train) |   Fraction with a neighbour > 0.7 |   Compound overlap (must be 0) |
|:-----------|--------:|--------:|-------:|----------------------------------:|----------------------------------:|-------------------------------:|
| random     |    5522 |     789 |   1577 |                             0.766 |                             0.708 |                              0 |
| scaffold   |    5521 |     789 |   1578 |                             0.669 |                             0.425 |                              0 |
| temporal   |    3896 |     760 |   3218 |                             0.297 |                             0.024 |                              0 |

## Headline: regression performance

| Model                                | RMSE (random)   | RMSE (scaffold)   |   RMSE (temporal) | Spearman (random)   | Spearman (scaffold)   | Spearman (temporal)   |
|:-------------------------------------|:----------------|:------------------|------------------:|:--------------------|:----------------------|:----------------------|
| Global mean (R² = 0 anchor)          | 0.925 ± 0.017   | 0.849 ± 0.018     |             0.891 | n/a                 | n/a                   | n/a                   |
| Ridge on physicochemical descriptors | 0.869 ± 0.013   | 0.800 ± 0.017     |             0.879 | 0.379               | 0.334                 | 0.309                 |
| Tanimoto k-NN (k=5)                  | 0.604 ± 0.015   | 0.725 ± 0.007     |             0.993 | 0.657               | 0.498                 | 0.195                 |
| Random forest                        | 0.586 ± 0.007   | 0.646 ± 0.015     |             0.866 | 0.717               | 0.599                 | 0.333                 |
| Histogram gradient boosting          | 0.566 ± 0.013   | 0.638 ± 0.015     |             0.944 | 0.706               | 0.589                 | 0.327                 |
| PyTorch MLP on fingerprints          | 0.566 ± 0.006   | 0.652 ± 0.006     |             0.943 | 0.702               | 0.554                 | 0.255                 |

**Experimental noise floor: 0.519 pIC50 units.** No model trained on this data can beat it, because independent measurements of the same compound disagree by that much.

## Is the difference real? Paired bootstrap vs the k-NN baseline

| Split    | Model          | Baseline     | Δ RMSE (95% CI), mean over seeds   | Difference resolvable          |
|:---------|:---------------|:-------------|:-----------------------------------|:-------------------------------|
| random   | global_mean    | knn_tanimoto | +0.322 (+0.272, +0.373)            | 3/3 seeds                      |
| random   | hist_gb        | knn_tanimoto | -0.037 (-0.061, -0.012)            | 2/3 seeds  ← not in every seed |
| random   | mlp            | knn_tanimoto | -0.038 (-0.063, -0.013)            | 2/3 seeds  ← not in every seed |
| random   | physchem_ridge | knn_tanimoto | +0.265 (+0.217, +0.316)            | 3/3 seeds                      |
| random   | random_forest  | knn_tanimoto | -0.017 (-0.040, +0.006)            | 1/3 seeds  ← not in every seed |
| scaffold | global_mean    | knn_tanimoto | +0.124 (+0.077, +0.169)            | 3/3 seeds                      |
| scaffold | hist_gb        | knn_tanimoto | -0.087 (-0.121, -0.054)            | 3/3 seeds                      |
| scaffold | mlp            | knn_tanimoto | -0.073 (-0.105, -0.042)            | 3/3 seeds                      |
| scaffold | physchem_ridge | knn_tanimoto | +0.075 (+0.030, +0.119)            | 3/3 seeds                      |
| scaffold | random_forest  | knn_tanimoto | -0.079 (-0.112, -0.047)            | 3/3 seeds                      |
| temporal | global_mean    | knn_tanimoto | -0.102 (-0.121, -0.083)            | 1/1 seeds                      |
| temporal | hist_gb        | knn_tanimoto | -0.049 (-0.074, -0.025)            | 1/1 seeds                      |
| temporal | mlp            | knn_tanimoto | -0.051 (-0.070, -0.031)            | 1/1 seeds                      |
| temporal | physchem_ridge | knn_tanimoto | -0.114 (-0.134, -0.093)            | 1/1 seeds                      |
| temporal | random_forest  | knn_tanimoto | -0.127 (-0.145, -0.107)            | 1/1 seeds                      |

## Do the 90% prediction intervals cover 90%?

| Split    | Method          |   Nominal |   Empirical coverage |   Mean interval width (pIC50) |
|:---------|:----------------|----------:|---------------------:|------------------------------:|
| random   | mondrian        |       0.9 |                0.896 |                         2.067 |
| random   | split_conformal |       0.9 |                0.902 |                         2.09  |
| scaffold | mondrian        |       0.9 |                0.902 |                         2.228 |
| scaffold | split_conformal |       0.9 |                0.902 |                         2.234 |
| temporal | mondrian        |       0.9 |                0.891 |                         3.356 |
| temporal | split_conformal |       0.9 |                0.882 |                         2.531 |

## Applicability domain: error vs similarity to training data

Model: `hist_gb`, scaffold split.

| Tanimoto to nearest training molecule   |    n |   RMSE |   Mean 90% interval width |
|:----------------------------------------|-----:|-------:|--------------------------:|
| 0.00-0.30                               |  386 |  0.759 |                     2.328 |
| 0.30-0.40                               |  505 |  0.75  |                     2.314 |
| 0.40-0.50                               |  350 |  0.723 |                     2.649 |
| 0.50-0.70                               | 1481 |  0.628 |                     1.942 |
| 0.70-1.00                               | 2012 |  0.569 |                     1.723 |

## Classification view, with the threshold sweep

Model: `random_forest`, scaffold split. Threshold sweep; 10 µM is the pre-registered primary cut.

|   Cut (µM) |   Prevalence (actives) |   Average precision |   ROC-AUC |   Sensitivity |   Specificity |   PPV |   MCC |   Accuracy (not a headline) |   Enrichment @10% |   Brier |   ECE |
|-----------:|-----------------------:|--------------------:|----------:|--------------:|--------------:|------:|------:|----------------------------:|------------------:|--------:|------:|
|      1     |                  0.19  |               0.645 |     0.848 |         0.286 |         0.985 | 0.816 | 0.426 |                       0.852 |             3.98  |   0.109 | 0.052 |
|     10     |                  0.653 |               0.867 |     0.777 |         0.969 |         0.193 | 0.694 | 0.274 |                       0.7   |             1.489 |   0.186 | 0.066 |
|     31.623 |                  0.902 |               0.962 |     0.749 |         1     |         0.009 | 0.902 | 0.078 |                       0.902 |             1.105 |   0.081 | 0.018 |

## The clinical question: does the prediction rank TdP risk?

| Score                                            |   Analogue exclusion radius |   Drugs | Spearman vs risk (95% CI)   | AUC high vs rest (95% CI)   |   Kruskal-Wallis p |   Training compounds left |
|:-------------------------------------------------|----------------------------:|--------:|:----------------------------|:----------------------------|-------------------:|--------------------------:|
| Predicted hERG potency (pIC50)                   |                         1   |      28 | +0.137 (-0.271, +0.521)     | 0.487 (0.219, 0.760)        |             0.3515 |                      6288 |
| Predicted safety margin, log10(IC50 / free Cmax) |                         1   |      28 | +0.134 (-0.268, +0.489)     | 0.681 (0.444, 0.891)        |             0.2128 |                      6288 |
| Predicted hERG potency (pIC50)                   |                         0.8 |      28 | +0.137 (-0.271, +0.521)     | 0.487 (0.219, 0.760)        |             0.3515 |                      6288 |
| Predicted safety margin, log10(IC50 / free Cmax) |                         0.8 |      28 | +0.134 (-0.268, +0.489)     | 0.681 (0.444, 0.891)        |             0.2128 |                      6288 |
| Predicted hERG potency (pIC50)                   |                         0.6 |      28 | +0.079 (-0.309, +0.457)     | 0.487 (0.251, 0.739)        |             0.6659 |                      6282 |
| Predicted safety margin, log10(IC50 / free Cmax) |                         0.6 |      28 | +0.207 (-0.227, +0.588)     | 0.744 (0.533, 0.920)        |             0.0814 |                      6282 |
| Predicted hERG potency (pIC50)                   |                         0.4 |      28 | +0.109 (-0.320, +0.501)     | 0.469 (0.217, 0.735)        |             0.3598 |                      6203 |
| Predicted safety margin, log10(IC50 / free Cmax) |                         0.4 |      28 | +0.231 (-0.184, +0.594)     | 0.731 (0.476, 0.939)        |             0.1366 |                      6203 |

## Per-drug CiPA predictions

| Drug           | CiPA set   | Clinical TdP risk   |   Predicted pIC50 |   log10(IC50 / free Cmax) |   Tanimoto to nearest training molecule |
|:---------------|:-----------|:--------------------|------------------:|--------------------------:|----------------------------------------:|
| quinidine      | training   | high                |             5.376 |                     0.114 |                                   0.446 |
| bepridil       | training   | high                |             5.901 |                     1.581 |                                   0.326 |
| dofetilide     | training   | high                |             5.78  |                     2.919 |                                   0.544 |
| sotalol        | training   | high                |             4.624 |                     0.209 |                                   0.368 |
| ibutilide      | validation | high                |             5.391 |                     1.609 |                                   0.412 |
| vandetanib     | validation | high                |             6.07  |                     0.523 |                                   0.402 |
| azimilide      | validation | high                |             5.464 |                     1.691 |                                   0.3   |
| disopyramide   | validation | high                |             5.003 |                     1.127 |                                   0.283 |
| cisapride      | training   | intermediate        |             5.437 |                     3.148 |                                   0.595 |
| terfenadine    | training   | intermediate        |             5.414 |                     2.984 |                                   0.361 |
| ondansetron    | training   | intermediate        |             4.915 |                     1.942 |                                   0.3   |
| chlorpromazine | training   | intermediate        |             5.826 |                     1.594 |                                   0.257 |
| domperidone    | validation | intermediate        |             5.448 |                     2.274 |                                   0.562 |
| droperidol     | validation | intermediate        |             5.508 |                     2.69  |                                   0.362 |
| pimozide       | validation | intermediate        |             6.663 |                     2.702 |                                   0.591 |
| astemizole     | validation | intermediate        |             6.98  |                     2.605 |                                   0.485 |
| clozapine      | validation | intermediate        |             5.799 |                     1.35  |                                   0.333 |
| clarithromycin | validation | intermediate        |             4.525 |                     1.394 |                                   0.519 |
| risperidone    | validation | intermediate        |             5.497 |                     3.245 |                                   0.494 |
| verapamil      | training   | low                 |             6.14  |                     0.952 |                                   0.356 |
| ranolazine     | training   | low                 |             5.653 |                     0.057 |                                   0.426 |
| mexiletine     | training   | low                 |             4.587 |                     0.798 |                                   0.245 |
| diltiazem      | training   | low                 |             5.081 |                     1.833 |                                   0.288 |
| loratadine     | validation | low                 |             5.524 |                     3.823 |                                   0.378 |
| tamoxifen      | validation | low                 |             5.806 |                     1.872 |                                   0.381 |
| nitrendipine   | validation | low                 |             5.323 |                     3.197 |                                   0.519 |
| nifedipine     | validation | low                 |             4.881 |                     3.233 |                                   0.346 |
| metoprolol     | validation | low                 |             5.008 |                     0.737 |                                   0.414 |


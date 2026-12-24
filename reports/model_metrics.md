# Candidate-pair model results

Class-weighted estimators were fit on training candidates only. Hyperparameters and decision thresholds were selected using validation F0.5. The final model is selected by validation F0.5. Blocking misses are included in false negatives.

Final model: **random_forest**.

Rule baseline threshold selected on validation: 0.830079.

## Train and validation metrics

| Model | Split | Predictions | True pairs | TP | FP | FN | Blocking misses | Classifier misses | Precision | Recall | F1 | F0.5 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| logistic_regression | train | 829 | 927 | 516 | 313 | 411 | 18 | 393 | 0.6224 | 0.5566 | 0.5877 | 0.6081 |
| logistic_regression | validation | 140 | 176 | 91 | 49 | 85 | 5 | 80 | 0.6500 | 0.5170 | 0.5759 | 0.6182 |
| random_forest | train | 860 | 927 | 665 | 195 | 262 | 18 | 244 | 0.7733 | 0.7174 | 0.7443 | 0.7614 |
| random_forest | validation | 124 | 176 | 88 | 36 | 88 | 5 | 83 | 0.7097 | 0.5000 | 0.5867 | 0.6548 |
| rule baseline | train | 667 | 927 | 322 | 345 | 605 | 18 | 587 | 0.4828 | 0.3474 | 0.4040 | 0.4478 |
| rule baseline | validation | 111 | 176 | 61 | 50 | 115 | 5 | 110 | 0.5495 | 0.3466 | 0.4251 | 0.4919 |

## Settings and overfitting check

| Model | Selected settings | Validation threshold | Train F0.5 | Validation F0.5 | Train-validation gap |
|---|---|---:|---:|---:|---:|
| logistic_regression | `{'C': 1.0}` | 0.871949 | 0.6081 | 0.6182 | -0.0101 |
| random_forest | `{'max_depth': None, 'min_samples_leaf': 5}` | 0.832858 | 0.7614 | 0.6548 | 0.1066 |

## Logistic regression coefficients

| Feature | coefficient |
|---|---:|
| name_tfidf_cosine | 6.354274 |
| name_token_set | 4.663323 |
| price_difference | -4.393835 |
| name_jaro_winkler | -3.833627 |
| price_currency_mismatch | -2.033053 |
| price_missing | -0.943720 |
| manufacturer_match | -0.761497 |
| manufacturer_missing | -0.747583 |

## Random forest feature importances

| Feature | importance |
|---|---:|
| name_token_set | 0.362817 |
| name_tfidf_cosine | 0.334436 |
| price_difference | 0.178758 |
| name_jaro_winkler | 0.110129 |
| price_missing | 0.005837 |
| price_currency_mismatch | 0.002873 |
| manufacturer_missing | 0.002835 |
| manufacturer_match | 0.002317 |

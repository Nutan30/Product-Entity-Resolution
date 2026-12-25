# Candidate-pair model results

Class-weighted estimators were fit on training candidates only. Hyperparameters and decision thresholds were selected using validation F0.5. The final model is selected by validation F0.5. Blocking misses are included in false negatives.

Final model: **lightgbm**.

Rule baseline threshold selected on validation: 0.830079.

## Train and validation metrics

| Model | Split | Predictions | True pairs | TP | FP | FN | Blocking misses | Classifier misses | Precision | Recall | F1 | F0.5 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| logistic_regression | train | 740 | 927 | 493 | 247 | 434 | 18 | 416 | 0.6662 | 0.5318 | 0.5915 | 0.6342 |
| logistic_regression | validation | 132 | 176 | 93 | 39 | 83 | 5 | 78 | 0.7045 | 0.5284 | 0.6039 | 0.6605 |
| random_forest | train | 712 | 927 | 587 | 125 | 340 | 18 | 322 | 0.8244 | 0.6332 | 0.7163 | 0.7775 |
| random_forest | validation | 104 | 176 | 79 | 25 | 97 | 5 | 92 | 0.7596 | 0.4489 | 0.5643 | 0.6672 |
| lightgbm | train | 970 | 927 | 728 | 242 | 199 | 18 | 181 | 0.7505 | 0.7853 | 0.7675 | 0.7572 |
| lightgbm | validation | 157 | 176 | 110 | 47 | 66 | 5 | 61 | 0.7006 | 0.6250 | 0.6607 | 0.6841 |
| rule baseline | train | 667 | 927 | 322 | 345 | 605 | 18 | 587 | 0.4828 | 0.3474 | 0.4040 | 0.4478 |
| rule baseline | validation | 111 | 176 | 61 | 50 | 115 | 5 | 110 | 0.5495 | 0.3466 | 0.4251 | 0.4919 |

## Settings and overfitting check

| Model | Selected settings | Validation threshold | Train F0.5 | Validation F0.5 | Train-validation gap |
|---|---|---:|---:|---:|---:|
| logistic_regression | `{'C': 10.0}` | 0.902662 | 0.6342 | 0.6605 | -0.0263 |
| random_forest | `{'max_depth': None, 'min_samples_leaf': 5}` | 0.873479 | 0.7775 | 0.6672 | 0.1103 |
| lightgbm | `{'max_depth': 6, 'num_leaves': 31, 'learning_rate': 0.05}` | 0.843491 | 0.7572 | 0.6841 | 0.0731 |

## Logistic regression coefficients

| Feature | coefficient |
|---|---:|
| name_tfidf_cosine | 6.936714 |
| price_difference | -4.468355 |
| name_jaro_winkler | -4.152853 |
| name_token_set | 3.964937 |
| price_currency_mismatch | -2.197598 |
| number_conflict | -1.322417 |
| manufacturer_match | -0.909487 |
| price_missing | -0.844270 |
| manufacturer_missing | -0.711903 |
| brand_missing | -0.680099 |
| model_code_match | -0.612597 |
| number_jaccard | 0.585823 |
| brand_match | 0.040541 |

## Random forest feature importances

| Feature | importance |
|---|---:|
| name_token_set | 0.320126 |
| name_tfidf_cosine | 0.272400 |
| price_difference | 0.160017 |
| name_jaro_winkler | 0.110441 |
| number_conflict | 0.041053 |
| brand_match | 0.036871 |
| number_jaccard | 0.030088 |
| brand_missing | 0.012474 |
| model_code_match | 0.007072 |
| price_missing | 0.004619 |
| manufacturer_missing | 0.002093 |
| price_currency_mismatch | 0.001640 |
| manufacturer_match | 0.001105 |

## LightGBM feature importances

| Feature | importance |
|---|---:|
| name_tfidf_cosine | 1262.000000 |
| name_jaro_winkler | 1208.000000 |
| price_difference | 1173.000000 |
| name_token_set | 1152.000000 |
| number_jaccard | 294.000000 |
| brand_match | 167.000000 |
| model_code_match | 165.000000 |
| brand_missing | 161.000000 |
| number_conflict | 144.000000 |
| price_currency_mismatch | 40.000000 |
| price_missing | 39.000000 |
| manufacturer_match | 38.000000 |
| manufacturer_missing | 23.000000 |

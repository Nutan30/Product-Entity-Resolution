# Baseline results

Rule score threshold 0.8301 was selected using validation F0.5 only. No test results are included.

The exact-name baseline compares each split's Amazon records with all Google records. The rule-based matcher scores the split Amazon records' full-catalog k=10 candidates; false negatives include true matches absent from those candidates.

## Candidate counts and positives

| Split | Amazon records | Candidate pairs | Positive candidates | Min candidates/Amazon | Mean candidates/Amazon | Max candidates/Amazon | Amazon records under 10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| train | 962 | 9620 | 909 | 10 | 10.00 | 10 | 0 |
| validation | 194 | 1940 | 171 | 10 | 10.00 | 10 | 0 |

## Old vs corrected metrics

Old values are from the prior same-split Google filter. Corrected values use all Google candidates. No test metrics are calculated.

| Matcher | Split | Old precision | New precision | Old recall | New recall | Old F1 | New F1 | Old F0.5 | New F0.5 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| exact-name | train | 0.5673 | 0.5130 | 0.0636 | 0.0636 | 0.1145 | 0.1132 | 0.2197 | 0.2127 |
| exact-name | validation | 0.9333 | 0.4828 | 0.0795 | 0.0795 | 0.1466 | 0.1366 | 0.2966 | 0.2397 |
| rule-based | train | 0.3799 | 0.4828 | 0.7098 | 0.3474 | 0.4949 | 0.4040 | 0.4188 | 0.4478 |
| rule-based | validation | 0.7697 | 0.5495 | 0.6648 | 0.3466 | 0.7134 | 0.4251 | 0.7462 | 0.4919 |

## Exact-name baseline

| Split | Predictions | True pairs | TP | FP | FN | Precision | Recall | F1 | F0.5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| train | 115 | 927 | 59 | 56 | 868 | 0.5130 | 0.0636 | 0.1132 | 0.2127 |
| validation | 29 | 176 | 14 | 15 | 162 | 0.4828 | 0.0795 | 0.1366 | 0.2397 |

## Rule-based matcher

| Split | Threshold | Predictions | True pairs | TP | FP | FN | Blocking misses | Classifier misses | Precision | Recall | F1 | F0.5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| train | 0.8301 | 667 | 927 | 322 | 345 | 605 | 18 | 587 | 0.4828 | 0.3474 | 0.4040 | 0.4478 |
| validation | 0.8301 | 111 | 176 | 61 | 50 | 115 | 5 | 110 | 0.5495 | 0.3466 | 0.4251 | 0.4919 |

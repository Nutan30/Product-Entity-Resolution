# Baseline results

> These metrics are from the previous same-split Google filter. The corrected full-Google candidate results are pending a notebook rerun.

Rule score threshold 0.7036 was selected using validation F0.5 only. No test results are included.

The exact-name baseline compares all cross-catalog pairs within each split and is not restricted to blocked candidates. The rule-based matcher scores k=10 candidates; false negatives include all true matches absent from those candidates.

## Exact-name baseline

| Split | Predictions | True pairs | TP | FP | FN | Precision | Recall | F1 | F0.5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| train | 104 | 927 | 59 | 45 | 868 | 0.5673 | 0.0636 | 0.1145 | 0.2197 |
| validation | 15 | 176 | 14 | 1 | 162 | 0.9333 | 0.0795 | 0.1466 | 0.2966 |

## Rule-based matcher

| Split | Threshold | Predictions | True pairs | TP | FP | FN | Blocking misses | Classifier misses | Precision | Recall | F1 | F0.5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| train | 0.7036 | 1732 | 927 | 658 | 1074 | 269 | 18 | 251 | 0.3799 | 0.7098 | 0.4949 | 0.4188 |
| validation | 0.7036 | 152 | 176 | 117 | 35 | 59 | 5 | 54 | 0.7697 | 0.6648 | 0.7134 | 0.7462 |

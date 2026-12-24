# Product Entity Resolution: Amazon vs Google

An end-to-end machine learning pipeline that finds which product records in two catalogs (Amazon and Google) refer to the same real-world product, even though the records share no common ID and differ in naming, formatting and completeness.

> **Status:** Core matching pipeline and local demo implemented. The held-out test evaluation was run once, but its report was not saved because report generation failed; no test metrics are published here.

---

## Problem

Product data arrives from independent sources. The same product can appear as:

- `adobe photoshop cs3 for windows` in one catalog
- `photoshop cs3 win (adobe systems)` in another

Without a shared identifier, matching these records is **Entity Resolution (ER)**. Unlinked or duplicated records hurt price comparison, search quality and analytics.

**Task:** given an Amazon table and a Google table, predict the set of matching record pairs.

## Why this is hard

- Inconsistent names, abbreviations and word order
- Missing fields (the manufacturer is often absent)
- Long, noisy product descriptions
- One record can match several records, or none
- Comparing every pair is too slow (about 1,300 x 3,200 = 4M+ pairs for this small dataset, and it grows quadratically)

## Dataset

[Amazon-Google Products](https://dbs.uni-leipzig.de/research/projects/benchmark-datasets-for-entity-resolution) from the Database Group, University of Leipzig.

| File | Description |
|---|---|
| `Amazon.csv` | Amazon product records |
| `GoogleProducts.csv` | Google product records |
| `Amzon_GoogleProducts_perfectMapping.csv` | Ground-truth matching pairs |

Raw data is not committed to this repo. See [`data/raw/README.md`](data/raw/README.md) for download instructions.

## Approach

```
Raw data -> Cleaning -> Normalization -> Blocking -> Pair features -> Model -> Threshold tuning -> Matches
```

1. **Cleaning:** remove HTML, punctuation and extra whitespace, fix encoding, handle missing values.
2. **Normalization:** standardize abbreviations, extract brands, model numbers and versions.
3. **Blocking:** TF-IDF character n-gram nearest neighbours to generate a small set of candidate pairs.
4. **Pair features:** Jaro-Winkler, token-set ratio, TF-IDF cosine, manufacturer agreement, and price difference/missing/currency indicators.
5. **Models:** class-weighted logistic regression and random forest, compared with an interpretable weighted rule baseline.
6. **Threshold tuning:** select model settings and decision thresholds using validation F0.5; keep test data out of model selection.

## Evaluation

The metric is **F0.5**, which weights precision twice as much as recall, because wrongly merging two different products is worse than missing a link.

```
F0.5 = (1.25 x Precision x Recall) / (0.25 x Precision + Recall)
```

Blocking is evaluated separately with **recall** (how many true matches survive) and **reduction ratio** (how many comparisons are avoided).

## Results

The smallest blocking size meeting at least 95% completeness on both train and validation is **k=10**: 13,630 candidates from 4,397,038 possible pairs (99.69% reduction) with 98.08% overall pair completeness. Metrics below are train/validation only; candidate-classifier false negatives include matches missed by blocking.

| Method | Split | Precision | Recall | F1 | F0.5 |
|---|---|---:|---:|---:|---:|
| Exact-name | Train | 0.5130 | 0.0636 | 0.1132 | 0.2127 |
| Exact-name | Validation | 0.4828 | 0.0795 | 0.1366 | 0.2397 |
| Rule baseline (threshold 0.830079) | Train | 0.4828 | 0.3474 | 0.4040 | 0.4478 |
| Rule baseline (threshold 0.830079) | Validation | 0.5495 | 0.3466 | 0.4251 | 0.4919 |
| Logistic regression (threshold 0.871949) | Train | 0.6224 | 0.5566 | 0.5877 | 0.6081 |
| Logistic regression (threshold 0.871949) | Validation | 0.6500 | 0.5170 | 0.5759 | 0.6182 |
| Random forest (threshold 0.832858) | Train | 0.7733 | 0.7174 | 0.7443 | 0.7614 |
| Random forest (threshold 0.832858) | Validation | 0.7097 | 0.5000 | 0.5867 | 0.6548 |

The random forest (`max_depth=None`, `min_samples_leaf=5`, 150 trees) was selected by validation F0.5. The one-shot test evaluation reached metric calculation but failed while writing the error report; the report-generation code is fixed, but test evaluation was not rerun. **Held-out test metrics are therefore unavailable and are intentionally not reported.** Detailed available results: [`reports/blocking_metrics.md`](reports/blocking_metrics.md), [`reports/baseline_metrics.md`](reports/baseline_metrics.md), and [`reports/model_metrics.md`](reports/model_metrics.md).

## Project structure

```
product-entity-resolution/
├── data/
│   ├── raw/            # original files (not committed)
│   ├── interim/        # cleaned data
│   └── processed/      # candidate pairs and features
├── notebooks/          # exploration and experiments
├── src/                # reusable pipeline code
├── models/             # trained models (not committed)
├── reports/figures/    # charts used in this README
├── app/                # Streamlit demo
├── requirements.txt
└── README.md
```

## Setup

```bash
git clone <https://github.com/Nutan30/Product-Entity-Resolution>
cd product-entity-resolution

python -m venv venv
venv\Scripts\activate        # Windows (cmd)
# source venv/bin/activate   # macOS / Linux

pip install -r requirements.txt
```

Download the dataset and place the three files in `data/raw/`.

Open Jupyter with `jupyter notebook`, then execute `notebooks/cleaning.ipynb`, `notebooks/normalization.ipynb`, `notebooks/splitting_features.ipynb`, and `notebooks/baseline.ipynb` in that order to prepare processed catalogs and features. Run the tests with:

```bash
venv\Scripts\python.exe -m unittest discover -s tests -v
```

Launch the local demo from the repository root with:

```bash
streamlit run app/app.py
```

The demo generates top-10 candidates and scores them with the frozen Phase 4 random forest or rule baseline. Its threshold slider changes predictions without retraining; displayed quality metrics use the validation split. The explanation view shows pair feature values and either rule-score contributions or global random-forest feature importance (not pair-specific causal attribution).

## Roadmap

- [x] Step 1: Project setup and problem definition
- [x] Step 2: Data understanding and EDA
- [x] Step 3: Data cleaning
- [x] Step 4: Normalization and feature extraction
- [x] Step 5: Blocking (candidate generation)
- [x] Step 6: Pair feature engineering
- [x] Step 7: Model training
- [x] Step 8: Validation threshold tuning and error analysis (held-out test report unavailable)
- [x] Step 9: Pipeline packaging
- [x] Step 10: Streamlit demo
- [x] Step 11: Tests, dependencies and documentation
- [ ] Extension: add the Febrl dataset for address normalization and matching

## Tech stack

Python, pandas, NumPy, scikit-learn, RapidFuzz, Matplotlib / Seaborn, Jupyter, Streamlit

## Author

**Nutan Shewale**

## License

MIT
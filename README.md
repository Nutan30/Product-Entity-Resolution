# Product Entity Resolution: Amazon vs Google

An end-to-end machine learning pipeline that finds which product records in two catalogs (Amazon and Google) refer to the same real-world product, even though the records share no common ID and differ in naming, formatting and completeness.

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

![Missing values across Amazon and Google](reports/figures/missing_values.png)
![Matches per Amazon record](reports/figures/amazon_matches.png)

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
4. **Pair features (13):** Jaro-Winkler, token-set ratio, TF-IDF cosine, manufacturer agreement, extracted brand agreement (`brand_key` vs `brand_final`), extracted number Jaccard & conflict, alphanumeric model-code match, and price difference/missing/currency indicators.
5. **Models:** class-weighted logistic regression, random forest, and LightGBM, compared with an interpretable weighted rule baseline.
6. **Threshold tuning:** select model settings and decision thresholds using validation F0.5; keep test data out of model selection.

## Evaluation

The metric is **F0.5**, which weights precision twice as much as recall, because wrongly merging two different products is worse than missing a link.

```
F0.5 = (1.25 x Precision x Recall) / (0.25 x Precision + Recall)
```

Blocking is evaluated separately with **recall** (how many true matches survive) and **reduction ratio** (how many comparisons are avoided).

## Results

The smallest blocking size meeting at least 95% completeness on both train and validation is **k=10**: 13,630 candidates from 4,397,038 possible pairs (99.69% reduction) with 98.08% overall pair completeness. Candidate-classifier false negatives include matches missed by blocking (18 in train, 5 in validation, 2 in test).

| Method | Split | Precision | Recall | F1 | F0.5 |
|---|---|---:|---:|---:|---:|
| Exact-name | Train | 0.5130 | 0.0636 | 0.1132 | 0.2127 |
| Exact-name | Validation | 0.4828 | 0.0795 | 0.1366 | 0.2397 |
| Exact-name | Test | 0.2500 | 0.0254 | 0.0461 | 0.0903 |
| Rule baseline (threshold 0.830079) | Train | 0.4828 | 0.3474 | 0.4040 | 0.4478 |
| Rule baseline (threshold 0.830079) | Validation | 0.5495 | 0.3466 | 0.4251 | 0.4919 |
| Rule baseline (threshold 0.830079) | Test | 0.4083 | 0.2487 | 0.3091 | 0.3619 |
| Logistic regression (threshold 0.902662) | Train | 0.6662 | 0.5318 | 0.5915 | 0.6342 |
| Logistic regression (threshold 0.902662) | Validation | 0.7045 | 0.5284 | 0.6039 | 0.6605 |
| Logistic regression (threshold 0.902662) | Test | 0.6296 | 0.5178 | 0.5682 | 0.6036 |
| Random forest (threshold 0.873479) | Train | 0.8244 | 0.6332 | 0.7163 | 0.7775 |
| Random forest (threshold 0.873479) | Validation | 0.7596 | 0.4489 | 0.5643 | 0.6672 |
| Random forest (threshold 0.873479) | Test | 0.6691 | 0.4619 | 0.5465 | 0.6140 |
| LightGBM (threshold 0.843491) | Train | 0.7505 | 0.7853 | 0.7675 | 0.7572 |
| LightGBM (threshold 0.843491) | Validation | 0.7006 | 0.6250 | 0.6607 | 0.6841 |
| LightGBM (threshold 0.843491) | Test | 0.6243 | 0.5990 | 0.6114 | 0.6191 |

LightGBM (`max_depth=6`, `num_leaves=31`, `learning_rate=0.05`, 200 trees) was selected by validation F0.5 (`0.6841`) and achieved **Test Precision `0.6243`, Recall `0.5990`, F1 `0.6114`, F0.5 `0.6191`** on the held-out test split. Detailed reports: [`reports/blocking_metrics.md`](reports/blocking_metrics.md), [`reports/baseline_metrics.md`](reports/baseline_metrics.md), [`reports/model_metrics.md`](reports/model_metrics.md), and [`reports/test_evaluation.md`](reports/test_evaluation.md).

### Test Error Analysis

- **False positives (71 for LightGBM):** Mostly near-duplicate products that differ by edition, version, or bundle (e.g., `punch! 5 in 1 home design` matching multiple `punch software 20100` variants).
- **False negatives (79 for LightGBM: 2 blocking misses, 77 classifier misses):** Often caused by heavy abbreviation or missing brand tokens (e.g., `upg sgms 1000 incremental node` vs `sonicwall gms 1000 upgrade`, or `extensis smartscale` vs `onone software pxe-11433 pxl smartscale`).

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
git clone https://github.com/Nutan30/Product-Entity-Resolution.git
cd Product-Entity-Resolution

python -m venv venv
venv\Scripts\activate        # Windows (cmd)
# source venv/bin/activate   # macOS / Linux

pip install -r requirements.txt
# Optional: for running Jupyter notebooks locally
# pip install -r requirements-dev.txt
```

Download the dataset and place the three files in `data/raw/`.

Run the full end-to-end pipeline from the repository root with one command:

```bash
python -m src.pipeline
```

Or open Jupyter with `jupyter notebook`, then execute `notebooks/cleaning.ipynb` and `notebooks/normalization.ipynb` in order, run `python -m src.blocking`, and execute `notebooks/splitting_features.ipynb`, `notebooks/baseline.ipynb`, `notebooks/models.ipynb`, and `notebooks/evaluation.ipynb` in order. Run the tests with:

```bash
venv\Scripts\python.exe -m unittest discover -s tests -v
```

Launch the local demo from the repository root with:

```bash
streamlit run app/app.py
```

The demo generates top-10 candidates and loads the saved Phase 4 model (`models/lightgbm.joblib` or `models/random_forest.joblib`) or rule baseline. Its threshold slider changes predictions without retraining; displayed quality metrics use the validation split. The explanation view shows pair feature values and either rule-score contributions or global model feature importance (not pair-specific causal attribution). For Streamlit Community Cloud deployment (where `data/` and `models/` are gitignored), upload a `.zip` of `data/` and `models/` to a GitHub Release and set `DEMO_BUNDLE_URL` in Streamlit Secrets so the app downloads them on startup.

## Roadmap

- [x] Step 1: Project setup and problem definition
- [x] Step 2: Data understanding and EDA
- [x] Step 3: Data cleaning
- [x] Step 4: Normalization and feature extraction
- [x] Step 5: Blocking (candidate generation)
- [x] Step 6: Pair feature engineering
- [x] Step 7: Model training
- [x] Step 8: Validation threshold tuning, held-out test evaluation, and error analysis
- [x] Step 9: Pipeline packaging
- [x] Step 10: Streamlit demo
- [x] Step 11: Tests, dependencies and documentation

## Future Work

- Extend entity resolution to the Febrl dataset for address normalization and matching

## Tech stack

Python, pandas, NumPy, scikit-learn, LightGBM, RapidFuzz, Matplotlib / Seaborn, Jupyter, Streamlit

## Author

**Nutan Shewale**

## License

MIT
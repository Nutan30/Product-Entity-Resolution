# Entity Resolution Implementation Plan

## PART 1: ANALYSIS

### Folder Structure and Data Flow

```
product-entity-resolution/
├── data/
│   ├── raw/                        # Not committed - download from Leipzig dataset
│   │   ├── Amazon.csv              # 1,363 records: id, title, description, manufacturer, price
│   │   ├── GoogleProducts.csv      # 3,226 records: id, name, description, manufacturer, price
│   │   └── Amzon_GoogleProducts_perfectMapping.csv  # 1,300 ground-truth pairs: idAmazon, idGoogleBase
│   ├── interim/                    # Preprocessed (from notebooks)
│   │   ├── amazon_clean.csv        # 1,363×9: cleaned + clean price columns
│   │   ├── google_clean.csv        # 3,226×9: cleaned + clean price columns
│   │   ├── amazon_norm.csv         # 1,363×11: + brand_key, name_norm
│   │   └── google_norm.csv         # 3,226×12: + brand_found, brand_final, name_norm
├── src/
│   ├── cleaning.py                 # clean_text(), clean_price(), clean_amazon(), clean_google()
│   └── normalization.py            # get_numbers(), get_model_codes(), normalize_text(), brand utilities
├── notebooks/
│   ├── cleaning.ipynb              # Steps 1-11: cleaning pipeline (generates data/interim/)
│   ├── eda.ipynb                   # EDA and feature exploration
│   └── normalization.ipynb         # Brand extraction, normalization testing
├── app/                            # Empty - for Streamlit demo
├── models/                         # Empty - for trained models
├── reports/figures/                # Some charts
└── requirements.txt                # Dependencies (RapidFuzz, LightGBM, scikit-learn, etc.)
```

**Data flow:** Raw CSVs → `cleaning.py` (clean_text, clean_price) → `data/interim/cleaned CSVs` → `normalization.py` (brand extraction, normalize_text) → `data/interim/norm CSVs` → Blocking → Pair features → Model → Matches

### Status: Complete vs Partial vs Missing

| Component | Status | Details |
|---|---|---|
| **Data cleaning** (src/cleaning.py) | ✅ Complete | clean_text(), clean_price(), clean_amazon(), clean_google() all implemented. Generates data/interim/ files. |
| **Normalization** (src/normalization.py) | ✅ Complete (partial) | Utility functions exist (fix_versions, drop_dot_zero, fix_roman, normalize_text, brand extraction) but brand-finding functions are notebook-only, not in src/. |
| **Blocking** | ❌ Missing | Notebooks mention "TF-IDF character n-gram nearest neighbours" but no code exists. Critical for reducing 4.4M pairs. |
| **Pair features** | ❌ Missing | README lists: Jaccard, Jaro-Winkler, token-set ratio, TF-IDF cosine, model-number match, brand match, price difference. No implementation. |
| **Model training** | ❌ Missing | README says: logistic regression baseline, then LightGBM. No code. |
| **Evaluation** | ❌ Missing | README says: precision, recall, F1, threshold tuning, error analysis, F0.5 metric. No code. |
| **Pipeline orchestration** | ❌ Missing | No main script to run end-to-end. |
| **Streamlit demo** | ❌ Missing | app/ directory empty. |
| **Requirements** | ⚠️ Partially verified | requirements.txt exists with many packages; RapidFuzz, LightGBM, scikit-learn confirmed present. |

### Bugs, Data Leakage, Hardcoded Paths, Duplicate Code, Reproducibility

| # | Issue | File | Line | Impact |
|---|---|---|---|---|
| 1 | `text.replace("'", "")` removes apostrophes without adding space, potentially merging words (e.g., "you've" → "youve") | `src/cleaning.py` | 14 | Minor - intentional design choice documented, but could affect similarity |
| 2 | Regex lookbehind/lookahead may not work in older Python/pandas environments | `src/cleaning.py` | 18 | Moderate - could cause runtime errors |
| 3 | Hardcoded relative paths (`../data/raw/...`) in notebooks | `notebooks/*.ipynb` | Throughout | Reproducibility - notebooks won't run from different working directory |
| 4 | Brand extraction functions exist only in notebooks, not in `src/normalization.py` | `src/normalization.py` | N/A | Duplication - same logic in notebooks and would need re-implementation |
| 5 | No `__main__.py` or run script to execute pipeline from scratch | repo root | N/A | Reproducibility - cannot regenerate data/interim from raw without notebooks |
| 6 | `clean_price` treats price 0 as missing, but original `price` column still has 0s | `src/cleaning.py` | 37-38 | Could cause confusion if both columns used together |
| 7 | No random seed set anywhere | repo-wide | N/A | Reproducibility - results may vary between runs |

### Blocking Analysis

- **Full comparison:** 1,363 × 3,226 ≈ 4.4 million pairs - too slow for interactive use
- **Goal of blocking:** Reduce candidate pairs while keeping true matches (recall)
- **Current state:** No blocking code exists; cannot verify recall or reduction ratio
- **Expected:** TF-IDF character n-gram blocking (as per README) should reduce pairs by ~90%+ while keeping >90% of true matches
- **Ground truth structure:** 1,113 Amazon records have ≥1 match; 144 Amazon records have 2-5 matches - blocking must preserve enough candidates for multi-matching records

**Verification status:** Cannot run code to get numbers - blocking not implemented. Numbers unverified.

---

## PART 2: IMPLEMENTATION PLAN

### Phase 1: Fixes needed in existing code + blocking recall

**Goal:** Fix bugs in cleaning/normalization, implement basic TF-IDF blocking, and measure blocking recall (share of 1,300 true matches that survive blocking).

**Files to create/modify:**
- `src/cleaning.py` - fix apostrophe handling, add reproducibility seed
- `src/normalization.py` - export brand-finding functions, add seed support
- `src/blocking.py` - **NEW** TF-IDF character n-gram blocking
- `data/interim/amazon_clean.csv` and `google_clean.csv` - regenerate if fixes applied

**Tasks:**
1. Fix `clean_text` apostrophe handling in `src/cleaning.py` (replace `'` with space)
2. Add `random_state` / `seed` parameters to normalization functions
3. Create `src/blocking.py` with TF-IDF character n-gram blocking using `sklearn.feature_extraction.text.TfidfVectorizer` and `sklearn.neighbors.NearestNeighbors` (or RapidFuzz for speed)
4. Block Amazon→Google pairs: for each Amazon record, find top-N Google records by TF-IDJ cosine similarity on `name_clean`
5. Measure blocking recall: intersect candidate pairs with ground truth (1,300 true pairs)
6. Measure reduction ratio: candidates / 4,400,000 total pairs

**How it works:**
- Vectorize all `name_clean` texts with TF-IDF character n-grams (range (1,3) typical)
- For each Amazon record, find k nearest Google records (k=5-10 to cover multi-matches)
- Output candidate pairs as DataFrame with `amz_id`, `ggl_id`, `tfidf_score`

**What you'll understand to explain in interview:**
- Why blocking is necessary (4.4M → manageable candidates)
- How TF-IDF character n-grams handle different wordings (e.g., "adobe photoshop" vs "photoshop adobe")
- Trade-off: recall vs reduction ratio (more candidates = higher recall but more comparisons)
- How to choose k based on ground truth (up to 5 matches per Amazon record)

**Success criteria:**
- Blocking recall ≥ 85% (at least 1,105 of 1,300 true matches survive blocking)
- Reduction ratio ≥ 90% (≤ 440K candidate pairs vs 4.4M full comparisons)
- Candidate pair count manageable for feature engineering (e.g., < 500K)

---

### Phase 2: Pair features (name similarity, TF-IDF cosine, price difference, manufacturer, with missing values handled)

**Goal:** Engineer features for each candidate pair from Phase 1, creating a feature matrix suitable for ML.

**Files to create/modify:**
- `src/features.py` - **NEW** pair feature engineering
- `src/blocking.py` - extend to output feature-ready format

**Tasks:**
1. Create `src/features.py` with functions that take a candidate pair (Amazon record + Google record) and return a feature dict/vector
2. **Name similarity features:**
   - TF-IDF cosine similarity (already from blocking, reuse or compute separately)
   - Jaccard similarity on word sets
   - Jaro-Winkler similarity (via RapidFuzz or sklearn)
   - Token-set ratio (via RapidFuzz)
3. **Price features:**
   - Absolute price difference
   - Relative price difference (|p1-p2|/max(p1,p2), with missing-price flag)
   - Price ratio (p1/p2 or p2/p1, clipped to avoid division by zero)
4. **Brand/features:**
   - Brand match (1/0) - extract from name or use `brand_found`/`brand_final` from normalized data
   - Manufacturer match (1/0) from `manu_clean` columns
5. **Model-code features:**
   - Model number presence flag (1 if model code found in name)
   - Model number match (1/0 if both have codes and they match)
6. **Missing value handling:**
   - All features must handle missing prices gracefully (use -1 or separate flag)
   - Brand presence flag when manufacturer missing (92.8% of Google records)

**How it works (example):**
For candidate pair (Amazon ID=b000jz4hqo, Google ID=some_id):
- `name_tfidf_cos` = 0.42 (from blocking or recomputed)
- `name_jaccard` = 0.15
- `name_jaro_winkler` = 0.67
- `price_rel_diff` = 0.35 (or -1 if either price missing, with `price_missing_flag`=1)
- `brand_match` = 0 (Amazon: "broderbund", Google name doesn't contain it)
- `model_present_amz` = 1 (model code found in title)
- `model_present_ggl` = 0
- `model_match` = -1 (no model code in Google, or flag)

**What you'll understand to explain in interview:**
- Why relative price difference (not absolute) - prices vary by region/currency
- Why missing-price flag is important - 136 of 1,300 true matches have price 0
- How brand match helps when Google manufacturer is 92.8% missing - extract from name instead
- Why multiple similarity measures (Jaccard, Jaro-Winkler, token-set) complement each other

**Success criteria:**
- Feature matrix shape: (N_candidates, N_features) where N_candidates from Phase 1
- All features have no NaN rows (handled missing values)
- Features are numeric or easily encoded (one-hops, flags)
- Feature correlations are reasonable (not perfectly collinear)

---

### Phase 3: Simple rule-based or similarity baseline

**Goal:** Establish baseline performance before ML, using simple rules on pair features.

**Files to create/modify:**
- `src/baseline.py` - **NEW** rule-based baseline
- `src/features.py` - expand as needed

**Tasks:**
1. Create `src/baseline.py` with two models:
   - **Rule-based:** thresholds on features (e.g., "match if Jaro-Winkler > 0.85 OR (brand match AND price rel_diff < 0.3)")
   - **Similarity baseline:** logistic regression on pair features (no train/test split needed yet; just fit on all candidate pairs and evaluate on ground truth within candidates)
2. Evaluate baseline using precision, recall, F0.5 on the candidate pairs from Phase 1
3. Compare against "exact name match" baseline (44/1300 = 3.4% precision from notebook findings)

**How it works:**
- Rule-based: simple if/else conditions on features
  - Example rule: "predict match if jw_score > 0.8 OR (brand_match == 1 AND price_rel_diff < 0.5)"
  - Tune thresholds to maximize F0.5 on a validation portion
- Logistic regression baseline: train on candidate pairs with ground truth labels, predict probability of match
  - Use same train/test split strategy as Phase 5 (but simpler - just test on pairs within candidates)

**What you'll understand to explain in interview:**
- Why a simple baseline is needed before investing in ML
- How rule-based systems are interpretable but brittle
- How logistic regression provides probabilities for threshold tuning
- F0.5 metric: precision weighted 2x vs recall (merging wrong products is worse than missing links)

**Success criteria:**
- Baseline F0.5 score > 0 (better than random; random F0.5 would be very low since only 1,300/4.4M ≈ 0.03% base rate)
- Rule-based system provides interpretable decisions ("why this pair was predicted match")
- Logistic regression baseline establishes feature importance ordering

---

### Phase 4: ML models (logistic regression, then random forest or gradient boosting)

**Goal:** Train discriminative models to predict matching probability for candidate pairs.

**Files to create/modify:**
- `src/models.py` - **NEW** model training and evaluation
- `src/features.py` - ensure all features are available

**Tasks:**
1. **Logistic regression baseline:**
   - Split candidate pairs into train/test ensuring same Amazon product doesn't appear in both
   - Train `LogisticRegression` from scikit-learn on training features + labels (from ground truth; non-matches labeled 0)
   - Predict probabilities on test set
   - Evaluate: precision, recall, F0.5 at different thresholds
   - Extract feature coefficients to understand importance

2. **Random Forest / Gradient Boosting:**
   - Train `RandomForestClassifier` or `LGBMClassifier` (LightGBM from requirements)
   - Same train/test split strategy
   - Compare performance vs logistic regression
   - Extract feature importances

3. **Handling "no match" class:**
   - 250 Amazon records have no Google match (from EDA)
   - Must include negative pairs (no true match) in training
   - Ensure same Amazon product doesn't leak between train and test

**Train/test split strategy (critical):**
- Group by Amazon ID - use `GroupShuffleSplit` or leave-one-amazon-out
- All pairs involving the same Amazon ID go into either train OR test, never both
- This prevents leakage: if "Adobe Photoshop CS3" matches Google "A" and "B", both pairs can't be in train simultaneously if we want to test generalization

**How it works:**
- Input: feature matrix from Phase 2, labels (1 = true match from ground truth, 0 = no match or different product)
- Output: trained model, threshold, precision/recall/F0.5 scores

**What you'll understand to explain in interview:**
- Why group splitting prevents data leakage in entity resolution
- How feature coefficients/importances reveal which signals matter most (e.g., "brand match is 3x more important than price difference")
- Trade-offs: logistic regression = interpretable, linear decision boundary; Random Forest = captures non-linearities, handles mixed feature types
- How F0.5 optimization differs from F1 (precision weighted more heavily)

**Success criteria:**
- Logistic regression F0.5 > rule-based baseline from Phase 3
- Random Forest / LightGBM F0.5 > logistic regression
- Feature importance shows brand/name features dominate over price
- No Amazon ID appears in both train and test sets

---

### Phase 5: Evaluation: precision, recall, F1, threshold tuning, error analysis

**Goal:** Rigorous evaluation with proper train/test split, accounting for blocking misses.

**Files to create/modify:**
- `eval/` directory or `eval.py` script
- May use existing `reports/` folder

**Tasks:**
1. **Train/test split with no leakage:**
   - Use `GroupShuffleSplit` grouping by Amazon ID
   - E.g., 5-fold group CV or 80/20 group split
   - Verify: no Amazon ID in both train and test

2. **Evaluate on test set:**
   - Precision = TP / (TP + FP) - of predicted matches, how many are true?
   - Recall = TP / (TP + FN) - of true matches, how many did we find?
   - FN includes: (a) pairs below threshold, and (b) true matches blocked out in Phase 1
   - F0.5 = (1.25 × precision × recall) / (0.25 × precision + recall)

3. **Account for blocking misses:**
   - Measure blocking recall separately (from Phase 1)
   - Report: "Of 1,300 true matches, X survived blocking, of those Y were predicted matches"
   - Or: adjust recall calculation to include blocked misses as false negatives with note

4. **Error analysis:**
   - False positives: pairs predicted match but are different products
     - Analyze which features caused FP (e.g., price similarity on different products)
   - False negatives: true matches predicted non-match
     - Analyze which features missed them (e.g., brand mismatch due to name formatting)
   - Per-Amazon-record analysis: which products are hardest to match?

5. **Threshold tuning:**
   - Find threshold that maximizes F0.5 on validation set
   - Report precision/recall at that threshold
   - Also report at fixed thresholds (e.g., 0.5 probability, or JW > 0.8)

6. **Generate reports:**
   - Confusion matrix
   - Precision-recall curve
   - Feature importance plot
   - Error analysis table

**How it works:**
- Load candidate pairs + features from Phase 1-4
- Split by Amazon ID groups
- Train model (or load trained model from Phase 4)
- Predict probabilities
- Compute metrics at multiple thresholds
- Analyze errors

**What you'll understand to explain in interview:**
- Why train/test split must group by product, not by pair
- How F0.5 differs from F1 (2x weight on precision because wrong merges are worse)
- What error analysis reveals about model weaknesses
- How blocking recall impacts overall system recall (the "missing matches" problem)

**Success criteria:**
- Complete evaluation pipeline that can be run after any phase
- Reported metrics: precision, recall, F0.5 at optimal threshold
- Error analysis with at least 3 insights about model failures
- Threshold tuning documented with F0.5 scores

---

### Phase 6: A small demo, tests, requirements.txt and README

**Goal:** Package the working pipeline into a runnable demo, add tests, and update documentation.

**Files to create/modify:**
- `app/app.py` - **NEW** Streamlit demo
- `tests/` directory - **NEW** unit tests
- `requirements.txt` - update/verify
- `README.md` - update status and results

**Tasks:**
1. **Streamlit demo (`app/app.py`):**
   - Load data from `data/interim/` or raw (if downloaded)
   - Run blocking (Phase 1)
   - Compute pair features (Phase 2)
   - Load trained model (Phase 4) or use baseline
   - Allow user to adjust threshold via slider
   - Show: predicted matches, F0.5 score, example pairs above/below threshold
   - Include "explain" button showing which features contributed for a pair

2. **Tests (`tests/` directory):**
   - Test cleaning functions: `clean_text` returns expected output for sample inputs
   - Test normalization: brand extraction works correctly
   - Test blocking: candidate pair count is reasonable (e.g., between 100K-500K)
   - Test features: no NaN values in output, all features numeric
   - Test train/test split: no Amazon ID appears in both splits

3. **Update `requirements.txt`:**
   - Verify all used packages are listed
   - Add any new packages (e.g., `streamlit`, `scikit-learn` already there, `rapidfuzz` already there)
   - Remove unused packages if any

4. **Update `README.md`:**
   - Add results table with Phase 1-5 metrics
   - Update roadmap checklist
   - Add "how to run" section
   - Document blocking recall, reduction ratio, final F0.5

**What you'll understand to explain in interview:**
- How to run the complete pipeline end-to-end
- What the demo shows and how it helps stakeholders
- What tests ensure correctness and prevent regression
- How the project is structured for reproducibility

**Success criteria:**
- Streamlit app runs locally: `streamlit run app/app.py`
- All tests pass (pytest or simple unittest)
- requirements.txt has all needed packages
- README is updated with current status and how to reproduce results

---

## OVERALL PHASE ORDER

1. **Fixes + Blocking** - Fix bugs, implement TF-IDF blocking, measure recall/reduction
2. **Pair Features** - Engineer name/price/brand features for candidate pairs
3. **Rule-based Baseline** - Simple thresholds + logistic regression on features
4. **ML Models** - Logistic regression, then Random Forest/LightGBM with group split
5. **Evaluation** - Precision/recall/F0.5, threshold tuning, error analysis, blocking accounting
6. **Demo, Tests, Docs** - Streamlit app, unit tests, updated requirements and README

Each phase must be approved before moving to the next. Phase 1 must produce measurable blocking recall and reduction ratio before Phase 2 begins.
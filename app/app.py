"""Streamlit demo for the Amazon/Google product entity-resolution pipeline."""

import os
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import joblib
import pandas as pd
import streamlit as st
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier

from src.baseline import evaluate_predictions, rule_scores
from src.blocking import AMAZON_PATH, GOOGLE_PATH, OUTPUT_DIR, RAW_GOOGLE_PATH, ROOT, TRUTH_PATH
from src.features import FEATURE_COLUMNS, create_pair_features, fit_name_vectorizer


FROZEN_LIGHTGBM_SETTINGS = {
    "class_weight": "balanced",
    "max_depth": 6,
    "num_leaves": 31,
    "learning_rate": 0.05,
    "n_estimators": 200,
    "n_jobs": -1,
    "random_state": 42,
    "verbose": -1,
}
FROZEN_FOREST_SETTINGS = {
    "class_weight": "balanced",
    "max_depth": None,
    "min_samples_leaf": 5,
    "n_estimators": 150,
    "n_jobs": -1,
    "random_state": 42,
}
FROZEN_THRESHOLDS = {
    "LightGBM": 0.843491,
    "Random forest": 0.873479,
    "Rule baseline": 0.830079,
}
FEATURE_DESCRIPTIONS = {
    "name_jaro_winkler": "Character-level name similarity.",
    "name_token_set": "Token-set name similarity.",
    "name_tfidf_cosine": "Character n-gram TF-IDF cosine similarity.",
    "manufacturer_match": "Whether both manufacturer values are present and equal.",
    "manufacturer_missing": "Whether either manufacturer value is missing.",
    "brand_match": "Whether extracted/normalized brands are present and equal.",
    "brand_missing": "Whether either extracted brand is missing.",
    "number_jaccard": "Jaccard similarity of numbers extracted from normalized names.",
    "number_conflict": "Whether both names have numbers with zero overlap.",
    "model_code_match": "Whether both names share an alphanumeric model code.",
    "price_difference": "Relative price difference when prices are comparable.",
    "price_missing": "Whether either price is missing.",
    "price_currency_mismatch": "Whether the Google price has a known non-USD currency.",
}


def _get_bundle_url():
    url = os.environ.get("DEMO_BUNDLE_URL", "").strip()
    if url:
        return url
    try:
        return str(st.secrets.get("DEMO_BUNDLE_URL", "")).strip()
    except Exception:
        return ""


def ensure_demo_assets(required_paths):
    """Download and extract demo data/models zip when DEMO_BUNDLE_URL is configured."""
    if all(path.exists() for path in required_paths):
        return
    bundle_url = _get_bundle_url()
    if not bundle_url:
        return

    root_resolved = ROOT.resolve()
    with tempfile.NamedTemporaryFile(suffix=".zip", delete=False) as tmp_file:
        tmp_path = Path(tmp_file.name)
    try:
        urllib.request.urlretrieve(bundle_url, tmp_path)
        with zipfile.ZipFile(tmp_path) as archive:
            for member in archive.infolist():
                target = (root_resolved / member.filename).resolve()
                if not str(target).startswith(str(root_resolved)):
                    raise ValueError(f"Unsafe zip member path: {member.filename}")
            archive.extractall(root_resolved)
    finally:
        tmp_path.unlink(missing_ok=True)


@st.cache_data(show_spinner="Loading catalogs and building candidate features...")
def load_demo_data():
    assignments_path = OUTPUT_DIR / "split_assignments.csv"
    train_features_path = OUTPUT_DIR / "pair_features_k10_train.csv"
    required_paths = (
        AMAZON_PATH,
        GOOGLE_PATH,
        RAW_GOOGLE_PATH,
        TRUTH_PATH,
        assignments_path,
        train_features_path,
    )
    ensure_demo_assets(required_paths)

    missing_paths = [str(path) for path in required_paths if not path.exists()]
    if missing_paths:
        raise FileNotFoundError(
            "Required data files are missing. Run `python -m src.pipeline` locally "
            "or set `DEMO_BUNDLE_URL` (in environment or Streamlit Secrets) to a zip "
            "containing `data/` and `models/`. Missing: " + ", ".join(missing_paths)
        )

    amazon = pd.read_csv(AMAZON_PATH, dtype={"id": str})
    google = pd.read_csv(GOOGLE_PATH, dtype={"id": str})
    raw_google = pd.read_csv(
        RAW_GOOGLE_PATH,
        dtype={"id": str, "price": str},
        encoding="latin-1",
    )
    currency_by_id = raw_google.set_index("id")["price"].str.upper().str.extract(
        r"\b(USD|EUR|GBP|JPY|CNY|CAD|AUD|INR)\b",
        expand=False,
    )
    google["price_currency"] = google["id"].map(currency_by_id).fillna("")
    truth = pd.read_csv(TRUTH_PATH, dtype=str)

    assignments = pd.read_csv(assignments_path, dtype={"record_id": str})
    train_features = pd.read_csv(
        train_features_path,
        dtype={"idAmazon": str, "idGoogleBase": str},
    )
    if not train_features["split"].eq("train").all():
        raise ValueError("Saved model training data contains non-training rows")

    from src.blocking import generate_candidates

    candidates = generate_candidates(amazon, google, k_values=(10,))[10]
    vectorizer = fit_name_vectorizer(amazon, google, assignments)
    pair_features = create_pair_features(
        candidates,
        amazon,
        google,
        assignments,
        vectorizer,
    )
    return amazon, google, truth, assignments, train_features, pair_features


@st.cache_resource
def load_model(matcher, train_features):
    if matcher == "Rule baseline":
        return None
    filename = "lightgbm.joblib" if matcher == "LightGBM" else "random_forest.joblib"
    model_path = ROOT / "models" / filename
    if model_path.exists():
        return joblib.load(model_path)
    estimator = (
        LGBMClassifier(**FROZEN_LIGHTGBM_SETTINGS)
        if matcher == "LightGBM"
        else RandomForestClassifier(**FROZEN_FOREST_SETTINGS)
    )
    estimator.fit(train_features[FEATURE_COLUMNS], train_features["is_match"].astype(int))
    return estimator


def validation_truth(truth, assignments):
    split_by_record = {
        (row.source, str(row.record_id)): row.split
        for row in assignments.itertuples(index=False)
    }
    mask = [
        split_by_record.get(("amazon", str(amazon_id))) == "validation"
        for amazon_id in truth["idAmazon"]
    ]
    return truth.loc[mask, ["idAmazon", "idGoogleBase"]].copy()


def get_scores(matcher, features, forest):
    if matcher == "Rule baseline":
        return rule_scores(features).to_numpy()
    return forest.predict_proba(features[FEATURE_COLUMNS])[:, 1]


def explain_pair(matcher, pair_features, score, threshold, forest):
    feature_rows = []
    for column in FEATURE_COLUMNS:
        row = {
            "Feature": column,
            "Value": float(pair_features[column]),
            "Meaning": FEATURE_DESCRIPTIONS[column],
        }
        if matcher == "Rule baseline":
            rule_weights = {
                "name_jaro_winkler": 0.45,
                "name_token_set": 0.30,
                "name_tfidf_cosine": 0.20,
                "manufacturer_match": 0.05,
            }
            row["Rule score contribution"] = (
                float(pair_features[column]) * rule_weights[column]
                if column in rule_weights else 0.0
            )
        else:
            row["Model global importance"] = float(
                forest.feature_importances_[FEATURE_COLUMNS.index(column)]
            )
        feature_rows.append(row)

    st.write(
        f"Model score: **{score:.4f}** — "
        f"{'above' if score >= threshold else 'below'} threshold **{threshold:.4f}**."
    )
    if matcher == "LightGBM":
        st.caption(
            "Feature importance is global to the LightGBM model, not a local causal "
            "attribution for this individual pair."
        )
    elif matcher == "Random forest":
        st.caption(
            "Feature importance is global to the forest, not a local causal "
            "attribution for this individual pair."
        )
    display_columns = ["Feature", "Value", "Meaning"]
    display_columns.append(
        "Rule score contribution" if matcher == "Rule baseline"
        else "Model global importance"
    )
    st.dataframe(
        pd.DataFrame(feature_rows)[display_columns],
        hide_index=True,
        use_container_width=True,
    )


def main():
    st.set_page_config(page_title="Product Entity Resolution", layout="wide")
    st.title("Amazon ↔ Google Product Matching")
    st.write(
        "Generate full-catalog top-10 candidates, score them with the frozen "
        "Phase 4 random forest or the rule baseline, and inspect candidate pairs."
    )

    try:
        amazon, google, truth, assignments, train_features, pair_features = load_demo_data()
    except (FileNotFoundError, ValueError) as error:
        st.error(str(error))
        st.stop()

    matcher = st.selectbox("Scoring method", list(FROZEN_THRESHOLDS))
    threshold = st.slider(
        "Match threshold",
        min_value=0.0,
        max_value=1.0,
        value=FROZEN_THRESHOLDS[matcher],
        step=0.001,
        format="%.3f",
    )
    model = load_model(matcher, train_features)
    scores = get_scores(matcher, pair_features, model)
    scored_pairs = pair_features[["idAmazon", "idGoogleBase", "split"]].copy()
    scored_pairs["score"] = scores
    scored_pairs["predicted_match"] = scored_pairs["score"] >= threshold

    validation_features = pair_features.loc[
        pair_features["split"].eq("validation")
    ].reset_index(drop=True)
    validation_scores = scores[pair_features["split"].eq("validation").to_numpy()]
    validation_predictions = validation_features.loc[
        validation_scores >= threshold,
        ["idAmazon", "idGoogleBase"],
    ]
    validation_candidates = validation_features[["idAmazon", "idGoogleBase"]]
    validation_metrics = evaluate_predictions(
        validation_predictions,
        validation_truth(truth, assignments),
        assignments,
        "validation",
        candidate_pairs=validation_candidates,
    )

    metric_columns = st.columns(4)
    metric_columns[0].metric("Validation precision", f"{validation_metrics['precision']:.3f}")
    metric_columns[1].metric("Validation recall", f"{validation_metrics['recall']:.3f}")
    metric_columns[2].metric("Validation F0.5", f"{validation_metrics['f0_5']:.3f}")
    metric_columns[3].metric(
        "Blocking misses",
        str(validation_metrics["blocking_misses"]),
    )
    st.caption(
        "Metrics use validation labels only. The slider changes the operating "
        "threshold; it does not retrain the model or alter Phase 4 settings."
    )

    positives = scored_pairs.loc[scored_pairs["predicted_match"]].sort_values(
        "score", ascending=False
    )
    st.subheader(f"Predicted matches ({len(positives):,})")
    display_pairs = positives.head(100).copy()
    amazon_titles = amazon.set_index("id")["title"].fillna("").astype(str)
    google_titles = google.set_index("id")["name"].fillna("").astype(str)
    display_pairs["Amazon title"] = display_pairs["idAmazon"].map(amazon_titles)
    display_pairs["Google title"] = display_pairs["idGoogleBase"].map(google_titles)
    st.dataframe(
        display_pairs[
            ["split", "idAmazon", "Amazon title", "idGoogleBase", "Google title", "score"]
        ],
        hide_index=True,
        use_container_width=True,
    )
    st.caption("Showing up to 100 highest-scoring predicted pairs.")

    st.subheader("Example pairs around the threshold")
    above, below = st.columns(2)
    above.write("Closest predicted match")
    above_pairs = scored_pairs.loc[scored_pairs["score"] >= threshold].sort_values(
        "score"
    )
    if above_pairs.empty:
        above.info("No candidate currently meets the threshold.")
    else:
        above.dataframe(above_pairs.head(5), hide_index=True, use_container_width=True)
    below.write("Closest rejected candidates")
    below_pairs = scored_pairs.loc[scored_pairs["score"] < threshold].sort_values(
        "score", ascending=False
    )
    if below_pairs.empty:
        below.info("All candidates meet the threshold.")
    else:
        below.dataframe(below_pairs.head(5), hide_index=True, use_container_width=True)

    if not scored_pairs.empty:
        scored_pairs["pair_key"] = (
            scored_pairs["idAmazon"] + " :: " + scored_pairs["idGoogleBase"]
        )
        selected_key = st.selectbox(
            "Choose a candidate pair to explain",
            scored_pairs["pair_key"].tolist(),
        )
        if st.button("Explain selected pair"):
            selected_index = scored_pairs.index[
                scored_pairs["pair_key"].eq(selected_key)
            ][0]
            explain_pair(
                matcher,
                pair_features.loc[selected_index],
                scores[selected_index],
                threshold,
                model,
            )


if __name__ == "__main__":
    main()

"""End-to-end CLI pipeline for Amazon-Google product entity resolution."""

import argparse
from pathlib import Path

import joblib
import pandas as pd

from src.baseline import (
    evaluate_predictions,
    evaluate_rule_split,
    exact_name_pairs,
    rule_scores,
    tune_rule_threshold,
)
from src.blocking import (
    OUTPUT_DIR,
    RAW_GOOGLE_PATH,
    ROOT,
    TRUTH_PATH,
    _write_report as _write_blocking_report,
    generate_candidates,
    inspect_google_prices,
    measure_candidates,
)
from src.cleaning import clean_amazon, clean_google
from src.features import FEATURE_COLUMNS, add_match_labels, create_pair_features, fit_name_vectorizer
from src.model import train_and_select_models
from src.normalization import normalize_catalogs
from src.splitting import (
    assign_splits,
    filter_candidates_by_split,
    measure_split_completeness,
    select_smallest_k,
)


def run_pipeline(eval_test=True, random_state=42):
    """Execute cleaning, normalization, blocking, splitting, training, and evaluation."""
    raw_dir = ROOT / "data" / "raw"
    interim_dir = ROOT / "data" / "interim"
    models_dir = ROOT / "models"
    reports_dir = ROOT / "reports"
    interim_dir.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    raw_amazon = pd.read_csv(raw_dir / "Amazon.csv", dtype={"id": str}, encoding="latin-1")
    raw_google = pd.read_csv(RAW_GOOGLE_PATH, dtype={"id": str, "price": str}, encoding="latin-1")
    truth = pd.read_csv(TRUTH_PATH, dtype=str)

    amazon_clean = clean_amazon(raw_amazon)
    google_clean = clean_google(raw_google)
    amazon_clean.to_csv(interim_dir / "amazon_clean.csv", index=False)
    google_clean.to_csv(interim_dir / "google_clean.csv", index=False)

    amazon_norm, google_norm = normalize_catalogs(amazon_clean, google_clean)
    amazon_norm.to_csv(interim_dir / "amazon_norm.csv", index=False)
    google_norm.to_csv(interim_dir / "google_norm.csv", index=False)

    currency_by_id = raw_google.set_index("id")["price"].str.upper().str.extract(
        r"\b(USD|EUR|GBP|JPY|CNY|CAD|AUD|INR)\b",
        expand=False,
    )
    google_norm["price_currency"] = google_norm["id"].map(currency_by_id).fillna("")

    candidates = generate_candidates(amazon_norm, google_norm)
    blocking_metrics = measure_candidates(candidates, truth, len(amazon_norm), len(google_norm))
    price_audit = inspect_google_prices(raw_google)
    for k, frame in candidates.items():
        frame.to_csv(OUTPUT_DIR / f"candidates_k{k}.csv", index=False)
    _write_blocking_report(blocking_metrics, price_audit, len(amazon_norm), len(google_norm))

    assignments = assign_splits(amazon_norm, google_norm, truth, random_state=random_state)
    assignments.to_csv(OUTPUT_DIR / "split_assignments.csv", index=False)

    split_candidates = filter_candidates_by_split(candidates, assignments)
    for k, by_split in split_candidates.items():
        for split, frame in by_split.items():
            frame.to_csv(OUTPUT_DIR / f"candidates_k{k}_{split}.csv", index=False)

    split_metrics = measure_split_completeness(split_candidates, truth, assignments)
    pd.DataFrame(split_metrics).to_csv(OUTPUT_DIR / "blocking_split_metrics.csv", index=False)
    selected_k = select_smallest_k(split_metrics)
    if selected_k is None:
        raise RuntimeError("No k reaches 95% pair completeness on both train and validation")

    vectorizer = fit_name_vectorizer(amazon_norm, google_norm, assignments)
    feature_frames = {}
    for split in ("train", "validation", "test"):
        pairs = split_candidates[selected_k][split]
        features = create_pair_features(pairs, amazon_norm, google_norm, assignments, vectorizer)
        features = add_match_labels(features, truth)
        feature_frames[split] = features
        features.to_csv(OUTPUT_DIR / f"pair_features_k{selected_k}_{split}.csv", index=False)

    selection = train_and_select_models(
        feature_frames["train"],
        feature_frames["validation"],
        truth,
        assignments,
    )
    rule_threshold = tune_rule_threshold(feature_frames["validation"], truth, assignments)
    rule_metrics = {
        split: evaluate_rule_split(
            feature_frames[split], truth, assignments, split, rule_threshold["threshold"]
        )
        for split in ("train", "validation")
    }

    selected_name = selection["selected_model"]
    model_path = models_dir / f"{selected_name}.joblib"
    joblib.dump(selection["selected"]["estimator"], model_path)

    print(f"Selected k={selected_k}; selected model={selected_name} (val F0.5={selection['selected']['validation_metrics']['f0_5']:.4f})")
    print(f"Saved model to {model_path.relative_to(ROOT)}")

    if eval_test:
        test_features = feature_frames["test"].drop(columns=["is_match"])
        test_candidates = test_features[["idAmazon", "idGoogleBase"]].reset_index(drop=True)
        preds = {
            "exact-name": exact_name_pairs(amazon_norm, google_norm, assignments, "test"),
            "rule baseline": test_candidates.loc[
                rule_scores(test_features) >= rule_threshold["threshold"]
            ].reset_index(drop=True),
        }
        for model_name, model_res in selection["models"].items():
            probs = model_res["estimator"].predict_proba(test_features[FEATURE_COLUMNS])[:, 1]
            preds[model_name] = test_candidates.loc[
                probs >= model_res["threshold"]
            ].reset_index(drop=True)

        for name, pred_df in preds.items():
            m = evaluate_predictions(
                pred_df,
                truth,
                assignments,
                "test",
                candidate_pairs=(None if name == "exact-name" else test_candidates),
            )
            print(f"Test {name}: P={m['precision']:.4f} R={m['recall']:.4f} F0.5={m['f0_5']:.4f}")

    return selection, rule_threshold, rule_metrics


def main():
    parser = argparse.ArgumentParser(description="Run the product entity resolution pipeline.")
    parser.add_argument("--skip-test", action="store_true", help="Skip final held-out test evaluation.")
    parser.add_argument("--random-state", type=int, default=42, help="Seed for connected-component splitting.")
    args = parser.parse_args()
    run_pipeline(eval_test=not args.skip_test, random_state=args.random_state)


if __name__ == "__main__":
    main()

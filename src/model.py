"""Train and select candidate-pair classifiers using train and validation data."""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from src.baseline import evaluate_predictions
from src.features import FEATURE_COLUMNS


MODEL_CONFIGS = {
    "logistic_regression": [{"C": value} for value in (0.1, 1.0, 10.0)],
    "random_forest": [
        {"max_depth": depth, "min_samples_leaf": leaf}
        for depth, leaf in ((4, 1), (8, 1), (None, 5))
    ],
}


def _validate_features(frame, expected_split):
    required = ["idAmazon", "idGoogleBase", "split", "is_match", *FEATURE_COLUMNS]
    missing = set(required) - set(frame.columns)
    if missing:
        raise ValueError(f"{expected_split} features are missing columns: {sorted(missing)}")
    if frame.empty:
        raise ValueError(f"{expected_split} features are empty")
    if not frame["split"].eq(expected_split).all():
        raise ValueError(f"Expected {expected_split} features only")
    labels = frame["is_match"]
    if not labels.isin([0, 1]).all():
        raise ValueError("Match labels must be binary")
    values = frame[FEATURE_COLUMNS].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Model features must be finite")
    return values, labels.to_numpy(dtype=int)


def _make_estimator(model_name, parameters):
    if model_name == "logistic_regression":
        return LogisticRegression(
            class_weight="balanced",
            max_iter=2000,
            random_state=42,
            **parameters,
        )
    if model_name == "random_forest":
        return RandomForestClassifier(
            class_weight="balanced",
            n_estimators=150,
            n_jobs=-1,
            random_state=42,
            **parameters,
        )
    raise ValueError(f"Unknown model: {model_name}")


def tune_model_threshold(probabilities, validation_features, truth, assignments):
    if not validation_features["split"].eq("validation").all():
        raise ValueError("Model threshold must be tuned on validation features only")
    probabilities = np.asarray(probabilities, dtype=float)
    if len(probabilities) != len(validation_features) or not np.isfinite(probabilities).all():
        raise ValueError("Validation probabilities must be finite and aligned with features")

    candidates = validation_features[["idAmazon", "idGoogleBase"]]
    thresholds = np.unique(np.concatenate((
        [0.0, np.nextafter(probabilities.max(), np.inf)],
        probabilities,
    )))
    results = []
    for threshold in thresholds:
        predictions = candidates.loc[probabilities >= threshold]
        metrics = evaluate_predictions(
            predictions,
            truth,
            assignments,
            "validation",
            candidate_pairs=candidates,
        )
        results.append({
            "threshold": float(threshold),
            "f0_5": metrics["f0_5"],
            "precision": metrics["precision"],
        })
    return max(results, key=lambda row: (row["f0_5"], row["precision"], row["threshold"]))


def _evaluate_model(estimator, threshold, features, truth, assignments, split):
    probabilities = estimator.predict_proba(features[FEATURE_COLUMNS])[:, 1]
    predictions = features.loc[
        probabilities >= threshold,
        ["idAmazon", "idGoogleBase"],
    ]
    return evaluate_predictions(
        predictions,
        truth,
        assignments,
        split,
        candidate_pairs=features[["idAmazon", "idGoogleBase"]],
    )


def _explanations(model_name, estimator):
    if model_name == "logistic_regression":
        return pd.DataFrame({
            "feature": FEATURE_COLUMNS,
            "coefficient": estimator.coef_[0],
        }).assign(absolute_coefficient=lambda table: table["coefficient"].abs()).sort_values(
            "absolute_coefficient", ascending=False
        ).reset_index(drop=True)
    return pd.DataFrame({
        "feature": FEATURE_COLUMNS,
        "importance": estimator.feature_importances_,
    }).sort_values("importance", ascending=False).reset_index(drop=True)


def train_and_select_models(train_features, validation_features, truth, assignments):
    _validate_features(train_features, "train")
    _validate_features(validation_features, "validation")
    train_x = train_features[FEATURE_COLUMNS]
    validation_x = validation_features[FEATURE_COLUMNS]
    train_y = train_features["is_match"].to_numpy(dtype=int)
    if len(np.unique(train_y)) != 2:
        raise ValueError("Training data must contain both match classes")

    model_results = {}
    for model_name, configurations in MODEL_CONFIGS.items():
        best = None
        for parameters in configurations:
            estimator = _make_estimator(model_name, parameters)
            estimator.fit(train_x, train_y)
            probabilities = estimator.predict_proba(validation_x)[:, 1]
            threshold_result = tune_model_threshold(
                probabilities,
                validation_features,
                truth,
                assignments,
            )
            rank = (
                threshold_result["f0_5"],
                threshold_result["precision"],
                threshold_result["threshold"],
            )
            if best is None or rank > best["rank"]:
                best = {
                    "estimator": estimator,
                    "parameters": parameters,
                    "threshold": threshold_result["threshold"],
                    "validation_f0_5": threshold_result["f0_5"],
                    "rank": rank,
                }

        model_results[model_name] = {
            "estimator": best["estimator"],
            "parameters": best["parameters"],
            "threshold": best["threshold"],
            "train_metrics": _evaluate_model(
                best["estimator"], best["threshold"], train_features,
                truth, assignments, "train",
            ),
            "validation_metrics": _evaluate_model(
                best["estimator"], best["threshold"], validation_features,
                truth, assignments, "validation",
            ),
            "explanations": _explanations(model_name, best["estimator"]),
        }

    selected_model = max(
        model_results,
        key=lambda name: (
            model_results[name]["validation_metrics"]["f0_5"],
            model_results[name]["validation_metrics"]["precision"],
            name,
        ),
    )
    return {
        "models": model_results,
        "selected_model": selected_model,
        "selected": model_results[selected_model],
    }

"""Train and select candidate-pair classifiers using train and validation data."""

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from src.baseline import _gold_pairs_for_split, _record_splits, evaluate_predictions
from src.features import FEATURE_COLUMNS


MODEL_CONFIGS = {
    "logistic_regression": [{"C": value} for value in (0.1, 1.0, 10.0)],
    "random_forest": [
        {"max_depth": depth, "min_samples_leaf": leaf}
        for depth, leaf in ((4, 1), (8, 1), (None, 5))
    ],
    "lightgbm": [
        {"max_depth": 4, "num_leaves": 15, "learning_rate": 0.05},
        {"max_depth": 6, "num_leaves": 31, "learning_rate": 0.05},
        {"max_depth": -1, "num_leaves": 15, "learning_rate": 0.1},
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
    if model_name == "lightgbm":
        return LGBMClassifier(
            class_weight="balanced",
            n_estimators=200,
            n_jobs=-1,
            random_state=42,
            verbose=-1,
            **parameters,
        )
    raise ValueError(f"Unknown model: {model_name}")


def tune_model_threshold(probabilities, validation_features, truth, assignments):
    if not validation_features["split"].eq("validation").all():
        raise ValueError("Model threshold must be tuned on validation features only")
    probabilities = np.asarray(probabilities, dtype=float)
    if len(probabilities) != len(validation_features) or not np.isfinite(probabilities).all():
        raise ValueError("Validation probabilities must be finite and aligned with features")

    record_splits = _record_splits(assignments)
    gold_pairs = _gold_pairs_for_split(truth, assignments, "validation")
    pair_max_prob = {}
    for amazon_id, google_id, prob in zip(
        validation_features["idAmazon"].astype(str),
        validation_features["idGoogleBase"].astype(str),
        probabilities,
    ):
        if record_splits.get(("amazon", amazon_id)) != "validation":
            raise ValueError("Candidates must use Amazon records from the requested split")
        if ("google", google_id) not in record_splits:
            raise ValueError("Candidates contain a Google record without a split assignment")
        pair = (amazon_id, google_id)
        if pair not in pair_max_prob or prob > pair_max_prob[pair]:
            pair_max_prob[pair] = float(prob)

    thresholds = np.unique(np.concatenate((
        [0.0, np.nextafter(probabilities.max(), np.inf)],
        probabilities,
    )))
    if not pair_max_prob or not gold_pairs:
        return {"threshold": float(thresholds.max()), "f0_5": 0.0, "precision": 0.0}

    pair_probs = np.fromiter(pair_max_prob.values(), dtype=float)
    pair_is_true = np.fromiter(
        (pair in gold_pairs for pair in pair_max_prob), dtype=np.int64
    )
    order = np.argsort(pair_probs, kind="mergesort")
    sorted_probs = pair_probs[order]
    sorted_true = pair_is_true[order]
    suffix_true = np.cumsum(sorted_true[::-1])[::-1]
    suffix_total = np.arange(len(sorted_probs), 0, -1)

    start_indices = np.searchsorted(sorted_probs, thresholds, side="left")
    tp = np.where(start_indices < len(sorted_probs), suffix_true[np.minimum(start_indices, len(sorted_probs) - 1)], 0)
    pred_count = np.where(start_indices < len(sorted_probs), suffix_total[np.minimum(start_indices, len(sorted_probs) - 1)], 0)

    precision = np.divide(tp, pred_count, out=np.zeros_like(tp, dtype=float), where=pred_count > 0)
    recall = tp / len(gold_pairs)
    denom = 0.25 * precision + recall
    f0_5 = np.divide(1.25 * precision * recall, denom, out=np.zeros_like(denom, dtype=float), where=denom > 0)

    best_idx = max(range(len(thresholds)), key=lambda i: (float(f0_5[i]), float(precision[i]), float(thresholds[i])))
    return {
        "threshold": float(thresholds[best_idx]),
        "f0_5": float(f0_5[best_idx]),
        "precision": float(precision[best_idx]),
    }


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

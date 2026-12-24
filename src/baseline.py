import pandas as pd


def _check_columns(frame, required, name):
    missing = set(required) - set(frame.columns)
    if missing:
        raise ValueError(f"{name} is missing required columns: {sorted(missing)}")


def _record_splits(assignments):
    _check_columns(assignments, ["source", "record_id", "split"], "Split assignments")
    return {
        (row.source, str(row.record_id)): row.split
        for row in assignments.itertuples(index=False)
    }


def _gold_pairs_for_split(truth, assignments, split):
    _check_columns(truth, ["idAmazon", "idGoogleBase"], "Ground truth")
    record_splits = _record_splits(assignments)
    gold_pairs = set()
    for amazon_id, google_id in zip(
        truth["idAmazon"].astype(str),
        truth["idGoogleBase"].astype(str),
    ):
        amazon_split = record_splits.get(("amazon", amazon_id))
        google_split = record_splits.get(("google", google_id))
        if amazon_split is None or google_split is None:
            raise ValueError("Ground truth contains a record without a split")
        if amazon_split != google_split:
            raise ValueError("A true match crosses split boundaries")
        if amazon_split == split:
            gold_pairs.add((amazon_id, google_id))
    return gold_pairs


def _pair_set(pairs, name):
    _check_columns(pairs, ["idAmazon", "idGoogleBase"], name)
    return set(zip(
        pairs["idAmazon"].astype(str),
        pairs["idGoogleBase"].astype(str),
    ))


def exact_name_pairs(amazon, google, assignments, split):
    _check_columns(amazon, ["id", "name_norm"], "Amazon data")
    _check_columns(google, ["id", "name_norm"], "Google data")
    record_splits = _record_splits(assignments)
    amazon_records = amazon[["id", "name_norm"]].copy()
    google_records = google[["id", "name_norm"]].copy()
    amazon_records["id"] = amazon_records["id"].astype(str)
    google_records["id"] = google_records["id"].astype(str)
    amazon_records = amazon_records.loc[
        amazon_records["id"].map(
            lambda record_id: record_splits.get(("amazon", record_id))
        ) == split
    ]
    amazon_records = amazon_records.loc[
        amazon_records["name_norm"].notna()
        & amazon_records["name_norm"].astype(str).str.strip().ne("")
    ]
    google_records = google_records.loc[
        google_records["name_norm"].notna()
        & google_records["name_norm"].astype(str).str.strip().ne("")
    ]
    amazon_records["name_norm"] = amazon_records["name_norm"].astype(str)
    google_records["name_norm"] = google_records["name_norm"].astype(str)

    return amazon_records.merge(
        google_records,
        on="name_norm",
        how="inner",
        suffixes=("Amazon", "Google"),
    ).rename(columns={"idGoogle": "idGoogleBase"})[
        ["idAmazon", "idGoogleBase", "name_norm"]
    ].sort_values(["idAmazon", "idGoogleBase"]).reset_index(drop=True)


def missed_true_pairs(truth, candidates, assignments, split):
    gold_pairs = _gold_pairs_for_split(truth, assignments, split)
    candidate_pairs = _pair_set(candidates, "Candidate pairs")
    misses = sorted(gold_pairs - candidate_pairs)
    return pd.DataFrame(misses, columns=["idAmazon", "idGoogleBase"])


def evaluate_predictions(
    predictions,
    truth,
    assignments,
    split,
    candidate_pairs=None,
):
    predicted_pairs = _pair_set(predictions, "Predictions")
    record_splits = _record_splits(assignments)
    for amazon_id, google_id in predicted_pairs:
        if record_splits.get(("amazon", amazon_id)) != split:
            raise ValueError("Predictions must use Amazon records from the requested split")
        if ("google", google_id) not in record_splits:
            raise ValueError("Predictions contain a Google record without a split assignment")
    gold_pairs = _gold_pairs_for_split(truth, assignments, split)
    true_positives = len(predicted_pairs & gold_pairs)
    false_positives = len(predicted_pairs - gold_pairs)
    false_negatives = len(gold_pairs - predicted_pairs)
    precision = (
        true_positives / len(predicted_pairs) if predicted_pairs else 0.0
    )
    recall = true_positives / len(gold_pairs) if gold_pairs else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )
    f0_5 = (
        1.25 * precision * recall / (0.25 * precision + recall)
        if 0.25 * precision + recall else 0.0
    )

    candidate_set = (
        _pair_set(candidate_pairs, "Candidate pairs")
        if candidate_pairs is not None else None
    )
    if candidate_set is not None:
        for amazon_id, google_id in candidate_set:
            if record_splits.get(("amazon", amazon_id)) != split:
                raise ValueError("Candidates must use Amazon records from the requested split")
            if ("google", google_id) not in record_splits:
                raise ValueError("Candidates contain a Google record without a split assignment")
    blocking_misses = (
        len(gold_pairs - candidate_set) if candidate_set is not None else 0
    )
    classifier_misses = (
        len((gold_pairs & candidate_set) - predicted_pairs)
        if candidate_set is not None else false_negatives
    )
    return {
        "split": split,
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "blocking_misses": blocking_misses,
        "classifier_misses": classifier_misses,
        "true_pairs": len(gold_pairs),
        "predicted_pairs": len(predicted_pairs),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "f0_5": f0_5,
    }


def rule_scores(features):
    _check_columns(
        features,
        [
            "name_jaro_winkler",
            "name_token_set",
            "name_tfidf_cosine",
            "manufacturer_match",
        ],
        "Pair features",
    )
    return (
        0.45 * features["name_jaro_winkler"]
        + 0.30 * features["name_token_set"]
        + 0.20 * features["name_tfidf_cosine"]
        + 0.05 * features["manufacturer_match"]
    )


def tune_rule_threshold(validation_features, truth, assignments):
    _check_columns(validation_features, ["split"], "Validation features")
    if not validation_features["split"].eq("validation").all():
        raise ValueError("Rule threshold must be tuned on validation features only")

    scores = rule_scores(validation_features)
    thresholds = sorted(set([0.0, 1.01] + scores.tolist()))
    candidates = validation_features[["idAmazon", "idGoogleBase"]]
    results = []
    for threshold in thresholds:
        predictions = candidates.loc[scores >= threshold]
        metrics = evaluate_predictions(
            predictions,
            truth,
            assignments,
            "validation",
            candidate_pairs=candidates,
        )
        results.append({
            "threshold": threshold,
            "f0_5": metrics["f0_5"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
        })
    return max(
        results,
        key=lambda result: (
            result["f0_5"],
            result["precision"],
            result["threshold"],
        ),
    )


def evaluate_rule_split(features, truth, assignments, split, threshold):
    _check_columns(features, ["split"], "Pair features")
    split_features = features.loc[features["split"] == split]
    scores = rule_scores(split_features)
    predictions = split_features.loc[
        scores >= threshold,
        ["idAmazon", "idGoogleBase"],
    ]
    candidates = split_features[["idAmazon", "idGoogleBase"]]
    return evaluate_predictions(
        predictions,
        truth,
        assignments,
        split,
        candidate_pairs=candidates,
    )

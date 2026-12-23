import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


SPLITS = ("train", "validation", "test")


def _check_columns(frame, required, name):
    missing = set(required) - set(frame.columns)
    if missing:
        raise ValueError(f"{name} is missing required columns: {sorted(missing)}")


def assign_splits(
    amazon,
    google,
    truth,
    validation_size=0.15,
    test_size=0.15,
    random_state=42,
):
    _check_columns(amazon, ["id"], "Amazon data")
    _check_columns(google, ["id"], "Google data")
    _check_columns(truth, ["idAmazon", "idGoogleBase"], "Ground truth")
    if validation_size <= 0 or test_size <= 0 or validation_size + test_size >= 1:
        raise ValueError("Validation and test sizes must be positive and sum to less than 1")
    if amazon["id"].duplicated().any() or google["id"].duplicated().any():
        raise ValueError("Amazon and Google record IDs must be unique")

    records = [
        ("amazon", record_id)
        for record_id in amazon["id"].astype(str)
    ] + [
        ("google", record_id)
        for record_id in google["id"].astype(str)
    ]
    parent = {record: record for record in records}
    record_set = set(records)

    def find(record):
        while parent[record] != record:
            parent[record] = parent[parent[record]]
            record = parent[record]
        return record

    for amazon_id, google_id in zip(
        truth["idAmazon"].astype(str),
        truth["idGoogleBase"].astype(str),
    ):
        amazon_record = ("amazon", amazon_id)
        google_record = ("google", google_id)
        if amazon_record not in record_set or google_record not in record_set:
            raise ValueError("Ground truth contains a record absent from its catalog")
        amazon_root = find(amazon_record)
        google_root = find(google_record)
        if amazon_root != google_root:
            first, second = sorted((amazon_root, google_root))
            parent[second] = first

    roots = [find(record) for record in records]
    root_ids = {
        root: component_id
        for component_id, root in enumerate(sorted(set(roots)))
    }
    assignments = pd.DataFrame({
        "source": [record[0] for record in records],
        "record_id": [record[1] for record in records],
        "component_id": [root_ids[root] for root in roots],
    })

    first_split = GroupShuffleSplit(
        n_splits=1,
        test_size=test_size,
        random_state=random_state,
    )
    train_validation_index, test_index = next(
        first_split.split(assignments, groups=assignments["component_id"])
    )
    train_validation = assignments.iloc[train_validation_index].copy()
    test_records = assignments.iloc[test_index].copy()

    validation_fraction = validation_size / (1 - test_size)
    second_split = GroupShuffleSplit(
        n_splits=1,
        test_size=validation_fraction,
        random_state=random_state + 1,
    )
    train_index, validation_index = next(
        second_split.split(
            train_validation,
            groups=train_validation["component_id"],
        )
    )
    train_records = train_validation.iloc[train_index].copy()
    validation_records = train_validation.iloc[validation_index].copy()

    train_records["split"] = "train"
    validation_records["split"] = "validation"
    test_records["split"] = "test"
    return pd.concat(
        [train_records, validation_records, test_records],
        ignore_index=True,
    ).sort_values(["source", "record_id"]).reset_index(drop=True)


def filter_candidates_by_split(candidates, assignments):
    _check_columns(assignments, ["source", "record_id", "split"], "Split assignments")
    assignment_map = {
        (row.source, str(row.record_id)): row.split
        for row in assignments.itertuples(index=False)
    }
    amazon_splits = {
        record_id: split
        for (source, record_id), split in assignment_map.items()
        if source == "amazon"
    }
    google_splits = {
        record_id: split
        for (source, record_id), split in assignment_map.items()
        if source == "google"
    }

    split_candidates = {}
    for k, frame in candidates.items():
        _check_columns(frame, ["idAmazon", "idGoogleBase"], f"k={k} candidates")
        pairs = frame.copy()
        pairs["amazon_split"] = pairs["idAmazon"].astype(str).map(amazon_splits)
        pairs["google_split"] = pairs["idGoogleBase"].astype(str).map(google_splits)
        if pairs[["amazon_split", "google_split"]].isna().any().any():
            raise ValueError("Candidate pairs contain records without split assignments")
        split_candidates[k] = {
            split: pairs.loc[
                (pairs["amazon_split"] == split)
                & (pairs["google_split"] == split),
                frame.columns,
            ].reset_index(drop=True)
            for split in SPLITS
        }
    return split_candidates


def measure_split_completeness(split_candidates, truth, assignments):
    _check_columns(truth, ["idAmazon", "idGoogleBase"], "Ground truth")
    _check_columns(assignments, ["source", "record_id", "split"], "Split assignments")
    record_splits = {
        (row.source, str(row.record_id)): row.split
        for row in assignments.itertuples(index=False)
    }
    gold_by_split = {split: set() for split in ("train", "validation")}
    for amazon_id, google_id in zip(
        truth["idAmazon"].astype(str),
        truth["idGoogleBase"].astype(str),
    ):
        amazon_split = record_splits.get(("amazon", amazon_id))
        google_split = record_splits.get(("google", google_id))
        if amazon_split is None or google_split is None:
            raise ValueError("Ground truth contains a record without a split assignment")
        if amazon_split != google_split:
            raise ValueError("A true match crosses split boundaries")
        if amazon_split in gold_by_split:
            gold_by_split[amazon_split].add((amazon_id, google_id))

    results = []
    for k, candidates_by_split in split_candidates.items():
        for split in ("train", "validation"):
            candidate_pairs = set(zip(
                candidates_by_split[split]["idAmazon"].astype(str),
                candidates_by_split[split]["idGoogleBase"].astype(str),
            ))
            gold_pairs = gold_by_split[split]
            retained = len(candidate_pairs & gold_pairs)
            results.append({
                "k": k,
                "split": split,
                "true_pairs_retained": retained,
                "true_pairs_total": len(gold_pairs),
                "pair_completeness": retained / len(gold_pairs) if gold_pairs else 0.0,
            })
    return results


def select_smallest_k(metrics, target=0.95):
    results_by_k = {}
    for result in metrics:
        results_by_k.setdefault(result["k"], {})[result["split"]] = result[
            "pair_completeness"
        ]
    eligible = [
        k for k, split_scores in results_by_k.items()
        if all(
            split_scores.get(split, 0.0) >= target
            for split in ("train", "validation")
        )
    ]
    return min(eligible) if eligible else None

import numpy as np
import pandas as pd
from rapidfuzz import fuzz
from rapidfuzz.distance import JaroWinkler
from sklearn.feature_extraction.text import TfidfVectorizer

from src.normalization import get_model_codes, get_numbers


FEATURE_COLUMNS = [
    "name_jaro_winkler",
    "name_token_set",
    "name_tfidf_cosine",
    "manufacturer_match",
    "manufacturer_missing",
    "brand_match",
    "brand_missing",
    "number_jaccard",
    "number_conflict",
    "model_code_match",
    "price_difference",
    "price_missing",
    "price_currency_mismatch",
]


def _check_columns(frame, required, name):
    missing = set(required) - set(frame.columns)
    if missing:
        raise ValueError(f"{name} is missing required columns: {sorted(missing)}")


def fit_name_vectorizer(amazon, google, assignments):
    _check_columns(amazon, ["id", "name_norm"], "Amazon data")
    _check_columns(google, ["id", "name_norm"], "Google data")
    _check_columns(assignments, ["source", "record_id", "split"], "Split assignments")

    train_ids = {
        source: set(assignments.loc[
            (assignments["source"] == source) & (assignments["split"] == "train"),
            "record_id",
        ].astype(str))
        for source in ("amazon", "google")
    }
    amazon_names = amazon.loc[
        amazon["id"].astype(str).isin(train_ids["amazon"]), "name_norm"
    ].fillna("").astype(str)
    google_names = google.loc[
        google["id"].astype(str).isin(train_ids["google"]), "name_norm"
    ].fillna("").astype(str)
    train_names = pd.concat([amazon_names, google_names], ignore_index=True)
    if train_names.empty:
        raise ValueError("Training split has no product names for TF-IDF")

    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 4))
    vectorizer.fit(train_names)
    return vectorizer


def create_pair_features(candidates, amazon, google, assignments, vectorizer):
    _check_columns(
        candidates,
        ["idAmazon", "idGoogleBase"],
        "Candidate pairs",
    )
    _check_columns(
        amazon,
        ["id", "name_norm", "manu_clean", "price_clean"],
        "Amazon data",
    )
    _check_columns(
        google,
        ["id", "name_norm", "manu_clean", "price_clean"],
        "Google data",
    )
    _check_columns(assignments, ["source", "record_id", "split"], "Split assignments")

    amazon_records = amazon.copy()
    google_records = google.copy()
    amazon_records["id"] = amazon_records["id"].astype(str)
    google_records["id"] = google_records["id"].astype(str)
    amazon_records = amazon_records.set_index("id")
    google_records = google_records.set_index("id")
    pairs = candidates[["idAmazon", "idGoogleBase"]].copy()
    pairs["idAmazon"] = pairs["idAmazon"].astype(str)
    pairs["idGoogleBase"] = pairs["idGoogleBase"].astype(str)
    if not pairs["idAmazon"].isin(amazon_records.index).all():
        raise ValueError("Candidate pairs contain an unknown Amazon ID")
    if not pairs["idGoogleBase"].isin(google_records.index).all():
        raise ValueError("Candidate pairs contain an unknown Google ID")

    record_splits = {
        (row.source, str(row.record_id)): row.split
        for row in assignments.itertuples(index=False)
    }
    pairs["split"] = pairs["idAmazon"].map(
        lambda record_id: record_splits.get(("amazon", record_id))
    )
    google_splits = pairs["idGoogleBase"].map(
        lambda record_id: record_splits.get(("google", record_id))
    )
    if pairs["split"].isna().any() or google_splits.isna().any():
        raise ValueError("Candidate pairs contain a record without a split")

    amazon_names = pairs["idAmazon"].map(amazon_records["name_norm"]).fillna("").astype(str)
    google_names = pairs["idGoogleBase"].map(google_records["name_norm"]).fillna("").astype(str)
    amazon_manufacturers = (
        pairs["idAmazon"].map(amazon_records["manu_clean"]).fillna("").astype(str).str.lower().str.strip()
    )
    google_manufacturers = (
        pairs["idGoogleBase"].map(google_records["manu_clean"]).fillna("").astype(str).str.lower().str.strip()
    )
    amazon_prices = pd.to_numeric(
        pairs["idAmazon"].map(amazon_records["price_clean"]),
        errors="coerce",
    )
    google_prices = pd.to_numeric(
        pairs["idGoogleBase"].map(google_records["price_clean"]),
        errors="coerce",
    )
    google_currencies = (
        pairs["idGoogleBase"].map(google_records["price_currency"])
        .fillna("")
        .astype(str)
        .str.upper()
        if "price_currency" in google_records.columns
        else pd.Series("", index=pairs.index)
    )

    price_missing = amazon_prices.isna() | google_prices.isna()
    currency_mismatch = google_currencies.ne("") & google_currencies.ne("USD")
    price_difference = []
    for amazon_price, google_price, missing, mismatch in zip(
        amazon_prices,
        google_prices,
        price_missing,
        currency_mismatch,
    ):
        if missing or mismatch:
            price_difference.append(0.0)
        else:
            price_difference.append(
                abs(amazon_price - google_price)
                / max(abs(amazon_price), abs(google_price), 1.0)
            )

    if pairs.empty:
        features = pd.DataFrame(columns=FEATURE_COLUMNS, index=pairs.index)
    else:
        amazon_vectors = vectorizer.transform(amazon_names)
        google_vectors = vectorizer.transform(google_names)
        tfidf_cosine = np.asarray(
            amazon_vectors.multiply(google_vectors).sum(axis=1)
        ).ravel()
        name_jaro_winkler = [
            JaroWinkler.normalized_similarity(left, right)
            if left and right else 0.0
            for left, right in zip(amazon_names, google_names)
        ]
        name_token_set = [
            fuzz.token_set_ratio(left, right) / 100
            if left and right else 0.0
            for left, right in zip(amazon_names, google_names)
        ]
        manufacturer_missing = (
            amazon_manufacturers.eq("") | google_manufacturers.eq("")
        )
        manufacturer_match = (
            amazon_manufacturers.eq(google_manufacturers) & ~manufacturer_missing
        )
        amazon_brands = (
            pairs["idAmazon"].map(amazon_records["brand_key"]).fillna("").astype(str).str.lower().str.strip()
            if "brand_key" in amazon_records.columns
            else amazon_manufacturers
        )
        google_brands = (
            pairs["idGoogleBase"].map(google_records["brand_final"]).fillna("").astype(str).str.lower().str.strip()
            if "brand_final" in google_records.columns
            else google_manufacturers
        )
        brand_missing = amazon_brands.eq("") | google_brands.eq("")
        brand_match = amazon_brands.eq(google_brands) & ~brand_missing

        number_jaccard = []
        number_conflict = []
        model_code_match = []
        for left, right in zip(amazon_names, google_names):
            left_nums = set(get_numbers(left))
            right_nums = set(get_numbers(right))
            if left_nums and right_nums:
                union = left_nums | right_nums
                inter = left_nums & right_nums
                number_jaccard.append(len(inter) / len(union))
                number_conflict.append(int(len(inter) == 0))
            else:
                number_jaccard.append(0.0)
                number_conflict.append(0)
            left_codes = set(get_model_codes(left))
            right_codes = set(get_model_codes(right))
            model_code_match.append(int(bool(left_codes & right_codes)))

        features = pd.DataFrame({
            "name_jaro_winkler": name_jaro_winkler,
            "name_token_set": name_token_set,
            "name_tfidf_cosine": tfidf_cosine,
            "manufacturer_match": manufacturer_match.astype(int),
            "manufacturer_missing": manufacturer_missing.astype(int),
            "brand_match": brand_match.astype(int),
            "brand_missing": brand_missing.astype(int),
            "number_jaccard": number_jaccard,
            "number_conflict": number_conflict,
            "model_code_match": model_code_match,
            "price_difference": price_difference,
            "price_missing": price_missing.astype(int),
            "price_currency_mismatch": currency_mismatch.astype(int),
        }, index=pairs.index)

    return pd.concat([pairs, features], axis=1)


def add_match_labels(pair_features, truth):
    _check_columns(truth, ["idAmazon", "idGoogleBase"], "Ground truth")
    true_pairs = set(zip(
        truth["idAmazon"].astype(str),
        truth["idGoogleBase"].astype(str),
    ))
    result = pair_features.copy()
    result["is_match"] = [
        int((amazon_id, google_id) in true_pairs)
        for amazon_id, google_id in zip(result["idAmazon"], result["idGoogleBase"])
    ]
    return result

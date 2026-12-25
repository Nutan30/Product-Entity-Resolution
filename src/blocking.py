"""Generate and measure name-based candidate pairs for entity resolution."""

from pathlib import Path
import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from src.cleaning import clean_price


ROOT = Path(__file__).resolve().parent.parent
AMAZON_PATH = ROOT / "data" / "interim" / "amazon_norm.csv"
GOOGLE_PATH = ROOT / "data" / "interim" / "google_norm.csv"
TRUTH_PATH = ROOT / "data" / "raw" / "Amzon_GoogleProducts_perfectMapping.csv"
RAW_GOOGLE_PATH = ROOT / "data" / "raw" / "GoogleProducts.csv"
OUTPUT_DIR = ROOT / "data" / "processed"
REPORT_PATH = ROOT / "reports" / "blocking_metrics.md"
K_VALUES = (5, 10, 20, 50)


def _check_columns(frame, required, name):
    missing = set(required) - set(frame.columns)
    if missing:
        raise ValueError(f"{name} is missing required columns: {sorted(missing)}")


def _get_full_similarity(amazon_names, google_names):
    # Unsupervised character n-gram TF-IDF across catalog names prior to split assignment.
    all_names = list(amazon_names) + list(google_names)
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 4))
    try:
        all_vectors = vectorizer.fit_transform(all_names)
    except ValueError as error:
        if "empty vocabulary" not in str(error).lower():
            raise
        return None

    amazon_vectors = all_vectors[:len(amazon_names)]
    google_vectors = all_vectors[len(amazon_names):]
    return (amazon_vectors @ google_vectors.T).tocsr()


def generate_candidates(amazon, google, k_values=K_VALUES):
    _check_columns(amazon, ["id", "name_norm"], "Amazon data")
    _check_columns(google, ["id", "name_norm"], "Google data")
    if amazon["id"].duplicated().any() or google["id"].duplicated().any():
        raise ValueError("Amazon and Google record IDs must be unique")

    ks = tuple(sorted(set(k_values)))
    if not ks or any(not isinstance(k, int) or k <= 0 for k in ks):
        raise ValueError("k_values must contain positive integers")

    amazon_ids = amazon["id"].astype(str).tolist()
    google_ids = google["id"].astype(str).tolist()
    google_names = google["name_norm"].fillna("").astype(str).tolist()
    amazon_names = amazon["name_norm"].fillna("").astype(str).tolist()
    max_k = min(max(ks), len(google_ids))
    similarities = _get_full_similarity(amazon_names, google_names)

    pairs_by_k = {k: [] for k in ks}
    google_id_order = sorted(range(len(google_ids)), key=lambda i: google_ids[i])
    for amazon_index, amazon_name in enumerate(amazon_names):
        if not amazon_name.strip() or max_k == 0:
            continue

        if similarities is None:
            nonzero_indices = np.array([], dtype=int)
            nonzero_scores = np.array([], dtype=float)
        else:
            row = similarities.getrow(amazon_index)
            nonzero_indices = row.indices
            nonzero_scores = row.data

        scores = dict(zip(nonzero_indices.tolist(), nonzero_scores.tolist()))
        ranked_nonzero = sorted(scores, key=lambda index: (-scores[index], google_ids[index]))
        ranked = ranked_nonzero + [
            index for index in google_id_order if index not in scores
        ]
        for k in ks:
            for google_index in ranked[:min(k, len(google_ids))]:
                score = float(scores.get(google_index, 0.0))
                pairs_by_k[k].append({
                    "idAmazon": amazon_ids[amazon_index],
                    "idGoogleBase": google_ids[google_index],
                    "similarity": score,
                })

    return {
        k: pd.DataFrame(pairs, columns=["idAmazon", "idGoogleBase", "similarity"])
        for k, pairs in pairs_by_k.items()
    }


def measure_candidates(candidates, truth, amazon_count, google_count):
    _check_columns(truth, ["idAmazon", "idGoogleBase"], "Ground truth")
    gold_pairs = set(zip(
        truth["idAmazon"].astype(str),
        truth["idGoogleBase"].astype(str),
    ))
    possible_pairs = amazon_count * google_count
    results = []
    for k, frame in candidates.items():
        candidate_pairs = set(zip(frame["idAmazon"], frame["idGoogleBase"]))
        retained = len(candidate_pairs & gold_pairs)
        results.append({
            "k": k,
            "candidate_pairs": len(candidate_pairs),
            "true_pairs_retained": retained,
            "true_pairs_total": len(gold_pairs),
            "pair_completeness": retained / len(gold_pairs) if gold_pairs else 0.0,
            "reduction_ratio": (
                1.0 - len(candidate_pairs) / possible_pairs if possible_pairs else 0.0
            ),
        })
    return results


def inspect_google_prices(raw_google):
    _check_columns(raw_google, ["price"], "Raw Google data")
    prices = raw_google["price"].dropna().astype(str)
    currency_codes = {}
    for code in ("USD", "EUR", "GBP", "JPY", "CNY", "CAD", "AUD", "INR"):
        count = prices.str.contains(rf"\b{code}\b", case=False).sum()
        if count:
            currency_codes[code] = int(count)

    marker_pattern = re.compile(
        r"[$€£¥₹]|\b(?:USD|EUR|GBP|JPY|CNY|CAD|AUD|INR)\b", re.IGNORECASE
    )
    marked = prices[prices.str.contains(marker_pattern)]
    examples = []
    for price in marked.drop_duplicates().head(5):
        examples.append((price, clean_price(price)))
    return {
        "rows": len(raw_google),
        "non_missing_prices": len(prices),
        "currency_marked_prices": len(marked),
        "currency_codes": currency_codes,
        "currency_examples": examples,
    }


def _write_report(metrics, price_audit, amazon_count, google_count):
    currency_code_summary = ", ".join(
        f"{code}: {count:,}" for code, count in price_audit["currency_codes"].items()
    )
    lines = [
        "# Blocking measurements",
        "",
        f"Catalog sizes: {amazon_count:,} Amazon records × {google_count:,} Google records "
        f"= {amazon_count * google_count:,} possible pairs.",
        "",
        "TF-IDF character n-gram cosine similarity over `name_norm`; candidates are the "
        "top k Google records per non-empty Amazon name. Ties are ordered by Google ID. "
        "Completeness uses the full ground-truth pair set; reduction ratio uses the full "
        "cross-catalog comparison universe.",
        "",
        "| k | Candidate pairs | True pairs retained | True pairs total | Pair completeness | Reduction ratio | 95% target |",
        "|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for result in metrics:
        lines.append(
            f"| {result['k']} | {result['candidate_pairs']:,} | "
            f"{result['true_pairs_retained']:,} | {result['true_pairs_total']:,} | "
            f"{result['pair_completeness']:.2%} | {result['reduction_ratio']:.2%} | "
            f"{'met' if result['pair_completeness'] >= 0.95 else 'not met'} |"
        )

    lines.extend([
        "",
        "## Google price handling",
        "",
        f"Currency codes found: {currency_code_summary or 'none'}.",
        "",
        f"The raw Google file contains {price_audit['rows']:,} rows and "
        f"{price_audit['non_missing_prices']:,} non-missing price values. "
        f"{price_audit['currency_marked_prices']:,} values contain a recognized "
        "currency symbol or code.",
        "",
        "`src.cleaning.clean_price` strips every character except digits and periods; "
        "it does not identify currencies or convert amounts. Currency markers are "
        "therefore discarded. A comma-decimal value such as `12,50 €` would be read "
        "as `1250.0`, not converted to USD. Plain numeric values contain no evidence "
        "from which to infer a currency.",
    ])
    if price_audit["currency_examples"]:
        lines.extend(["", "Examples (raw value → current cleaner output):"])
        lines.extend(
            f"- `{original}` → `{cleaned}`"
            for original, cleaned in price_audit["currency_examples"]
        )
    else:
        lines.extend([
            "",
            "No recognized currency markers were found in the raw price column; "
            "the dataset's numeric prices do not state a currency.",
        ])
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run():
    amazon = pd.read_csv(AMAZON_PATH, dtype={"id": str})
    google = pd.read_csv(GOOGLE_PATH, dtype={"id": str})
    truth = pd.read_csv(TRUTH_PATH, dtype=str)
    raw_google = pd.read_csv(RAW_GOOGLE_PATH, dtype={"price": str}, encoding="latin-1")
    _check_columns(amazon, ["id", "name_norm"], "Amazon data")
    _check_columns(google, ["id", "name_norm"], "Google data")
    _check_columns(truth, ["idAmazon", "idGoogleBase"], "Ground truth")
    amazon_ids = set(amazon["id"].astype(str))
    google_ids = set(google["id"].astype(str))
    unknown_truth = [
        (a_id, g_id) for a_id, g_id in zip(
            truth["idAmazon"].astype(str), truth["idGoogleBase"].astype(str)
        ) if a_id not in amazon_ids or g_id not in google_ids
    ]
    if unknown_truth:
        raise ValueError(
            f"{len(unknown_truth)} ground-truth pairs reference records absent "
            "from the normalized catalogs"
        )

    candidates = generate_candidates(amazon, google)
    metrics = measure_candidates(candidates, truth, len(amazon), len(google))
    price_audit = inspect_google_prices(raw_google)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for k, frame in candidates.items():
        frame.to_csv(OUTPUT_DIR / f"candidates_k{k}.csv", index=False)
    _write_report(metrics, price_audit, len(amazon), len(google))

    print(f"Amazon records: {len(amazon):,}; Google records: {len(google):,}")
    print(f"Ground-truth pairs: {metrics[0]['true_pairs_total']:,}")
    for result in metrics:
        print(
            f"k={result['k']:>2}: candidates={result['candidate_pairs']:,}, "
            f"pair completeness={result['pair_completeness']:.2%}, "
            f"reduction ratio={result['reduction_ratio']:.2%}"
        )
    print(
        "Google price audit: "
        f"{price_audit['non_missing_prices']:,} non-missing values; "
        f"{price_audit['currency_marked_prices']:,} with recognized currency markers"
    )
    print(f"Report: {REPORT_PATH.relative_to(ROOT)}")
    print(f"Candidate files: {OUTPUT_DIR.relative_to(ROOT)}")


if __name__ == "__main__":
    run()

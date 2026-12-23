# Blocking measurements

Catalog sizes: 1,363 Amazon records × 3,226 Google records = 4,397,038 possible pairs.

TF-IDF character n-gram cosine similarity over `name_norm`; candidates are the top k Google records per non-empty Amazon name. Ties are ordered by Google ID. Completeness uses the full ground-truth pair set; reduction ratio uses the full cross-catalog comparison universe.

| k | Candidate pairs | True pairs retained | True pairs total | Pair completeness | Reduction ratio | 95% target |
|---:|---:|---:|---:|---:|---:|:---:|
| 5 | 6,815 | 1,216 | 1,300 | 93.54% | 99.85% | not met |
| 10 | 13,630 | 1,275 | 1,300 | 98.08% | 99.69% | met |
| 20 | 27,260 | 1,285 | 1,300 | 98.85% | 99.38% | met |
| 50 | 68,150 | 1,290 | 1,300 | 99.23% | 98.45% | met |

## Google price handling

Currency codes found: GBP: 62.

The raw Google file contains 3,226 rows and 3,226 non-missing price values. 62 values contain a recognized currency symbol or code.

`src.cleaning.clean_price` strips every character except digits and periods; it does not identify currencies or convert amounts. Currency markers are therefore discarded. A comma-decimal value such as `12,50 €` would be read as `1250.0`, not converted to USD. Plain numeric values contain no evidence from which to infer a currency.

Examples (raw value → current cleaner output):
- `69.71 gbp` → `69.71`
- `236.18 gbp` → `236.18`
- `47.8 gbp` → `47.8`
- `63.65 gbp` → `63.65`
- `226.65 gbp` → `226.65`

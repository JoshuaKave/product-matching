# BetterBasket Product Matching

I modeled the assessment as a high-precision entity-resolution problem. Because the raw CSV schema contains sparse placeholder columns, the pipeline first reconstructs a canonical product schema from nested fields like `item_info` and `sizing_comp`. It then performs deterministic exact/near-exact matching, high-recall structured and lexical blocking, product-aware candidate scoring, optional GPT-5.4 nano listwise reranking for ambiguous cases, and final hard-constraint validation.

Candidate generation is recall-oriented. Final acceptance is precision-oriented because incorrect matches would corrupt downstream price indexing.

I initially tried sending all LLM-eligible ambiguous rankings through the model. That worked conceptually, but it was far too slow for this dataset because the ambiguous set can contain tens of thousands of Store A products. The pipeline now treats deterministic scoring as the primary ranking path and uses the LLM only as an optional reviewer for the hardest ambiguous cases, with a configurable cap on how many products are sent to the model.

## Install

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Data currently lives at:

- `data/raw/grocery_store_a_items_final.csv`
- `data/raw/grocery_store_b_items_final.csv`

## Run

Deterministic baseline, no API costs:

```bash
.venv/bin/python -m src.main \
  --store-a data/raw/grocery_store_a_items_final.csv \
  --store-b data/raw/grocery_store_b_items_final.csv \
  --output outputs/matches.csv \
  --debug-output outputs/debug_matches.csv \
  --use-llm false
```

Optional capped LLM validation for ambiguous cases:

```bash
.venv/bin/python -m src.main \
  --use-llm true \
  --llm-limit 500 \
  --llm-timeout-seconds 30
```

`--llm-limit` controls how many ambiguous Store A products are sent to the LLM. The default is `500`; use a smaller value such as `50` for smoke tests. Use `--llm-limit 0` to process every eligible ambiguous product, but that can take many hours because requests are made sequentially and cached in `outputs/llm_cache.jsonl`.

## Outputs

- `outputs/matches.csv`: grocery store a and grocery store b pairs.
- `outputs/debug_matches.csv`: accepted matches with score, source, confidence, product fields, feature values, and hard-constraint flags.
- `outputs/review_sample.csv`: deterministic sample of accepted matches for manual review.

## Architecture

1. Load Store A and Store B raw CSVs.
2. Drop/quarantine malformed rows, including Store A rows with non-numeric shifted `item_id` values.
3. Parse nested/stringified fields with tolerant JSON/Python-literal parsing.
4. Build canonical product fields:
   - normalized name and brand
   - nested category hierarchy
   - size text, numeric size, unit, unit dimension, and pack count
   - private-label status
   - weak item type/form signals
   - compact search text
5. Generate candidates from structured blocks and character n-gram TF-IDF retrieval.
6. Score candidates with product-aware deterministic features.
7. Reject hard mismatches, then accept only high-confidence matches.
8. Optionally rerank a capped number of ambiguous candidate lists with GPT-5.4 nano. The model cannot override hard validation.

## Data Caveat

Several flat columns are 100% missing and are not used directly. For Store A, this includes `size_raw`, `name_clean`, `category`, `department`, `item_type`, `subcategory`, and `is_private_label`. For Store B, this includes `size_raw`, `name_clean`, `category`, `department`, `is_organic`, and `subcategory`.

Useful attributes are reconstructed from nested fields:

- `item_info.category_0`, `category_1`, `category_2`, `category_3`
- `sizing_comp.size_user_friendly`
- `tags`, selected item metadata, and compact product text

Store A often has missing structured size data, so the pipeline extracts size and pack-count signals from product names as a fallback.

## Matching Strategy

Exact UPC matching is supported when reliable structured UPC-like fields exist. In this data, EDA did not reveal reliable UPC keys, so the deterministic baseline mainly uses product attributes.

National-brand products require compatible brands, sizes, pack counts, and product type. Private-label products may match across store brands, such as `Great Value` to `Wegmans`, only when customer-facing attributes align.

Hard validation rejects material mismatches such as:

- 8 oz vs 15 oz
- 4 pack vs single or 8 pack
- different flavors
- frozen vs fresh/canned form conflicts
- different national brands
- private-label to national-brand matches
- tomato sauce vs tomato paste

The deterministic acceptance threshold is tuned to `0.924` for this dataset. This is stricter than the initial `0.90` floor and keeps the default output in the assessment's preferred high-confidence range rather than accepting every plausible candidate.

The optional LLM stage is intentionally bounded by `--llm-limit`. Full LLM ranking across every ambiguous product was too slow in practice, so the useful pattern is to run the deterministic baseline first, then send only a configurable slice of unresolved ambiguous cases to the model for review.

## Limitations

The deterministic baseline is intentionally conservative. It may miss valid matches when Store A has sparse brands/categories or when the customer-equivalent relationship requires nuanced judgment. GPT-5.4 nano reranking is constrained to ambiguous top candidates and is optional; future improvements could add learned reranking, a category crosswalk, stronger size extraction, and calibrated review labels.

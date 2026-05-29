"""CLI entrypoint for the BetterBasket matching pipeline."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from .candidate_generation import generate_candidates
from .config import DEFAULT_CONFIG, MatchConfig
from .io_utils import load_raw_csv, write_debug, write_matches
from .llm_rerank import rerank_ambiguous_matches
from .normalize import build_canonical_schema
from .scoring import choose_deterministic_matches, score_candidates


DEFAULT_STORE_A = "data/raw/grocery_store_a_items_final.csv"
DEFAULT_STORE_B = "data/raw/grocery_store_b_items_final.csv"


def _log(message: str = "") -> None:
    print(message, flush=True)


def parse_bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    normalized = value.strip().casefold()
    if normalized in {"true", "1", "yes", "y"}:
        return True
    if normalized in {"false", "0", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected true/false, got {value!r}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="BetterBasket product entity-resolution pipeline")
    parser.add_argument("--store-a", default=DEFAULT_STORE_A)
    parser.add_argument("--store-b", default=DEFAULT_STORE_B)
    parser.add_argument("--output", default="outputs/matches.csv")
    parser.add_argument("--debug-output", default="outputs/debug_matches.csv")
    parser.add_argument("--review-output", default="outputs/review_sample.csv")
    parser.add_argument("--use-llm", type=parse_bool, default=False)
    parser.add_argument("--deterministic-threshold", type=float, default=DEFAULT_CONFIG.deterministic_accept_threshold)
    parser.add_argument("--tfidf-min-similarity", type=float, default=DEFAULT_CONFIG.tfidf_min_similarity)
    parser.add_argument("--tfidf-top-k", type=int, default=DEFAULT_CONFIG.tfidf_top_k)
    parser.add_argument(
        "--llm-limit",
        type=int,
        default=DEFAULT_CONFIG.llm_max_reviews,
        help="Maximum ambiguous Store A products to send to the LLM. Use 0 for no limit.",
    )
    parser.add_argument(
        "--llm-timeout-seconds",
        type=float,
        default=DEFAULT_CONFIG.llm_timeout_seconds,
        help="Per-request OpenAI timeout for LLM reranking.",
    )
    return parser.parse_args()


def _sort_matches(matches: pd.DataFrame) -> pd.DataFrame:
    if matches.empty:
        return matches
    sorted_matches = matches.copy()
    sorted_matches["_item_id_A_num"] = pd.to_numeric(sorted_matches["item_id_A"], errors="coerce")
    sorted_matches = sorted_matches.sort_values(
        ["_item_id_A_num", "item_id_A"], ascending=[True, True], kind="mergesort"
    ).drop(columns=["_item_id_A_num"])
    return sorted_matches.reset_index(drop=True)


def _debug_columns(matches: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "item_id_A",
        "item_id_B",
        "score",
        "match_source",
        "match_type",
        "confidence",
        "reason",
        "name_A",
        "name_B",
        "brand_A",
        "brand_B",
        "size_A",
        "size_B",
        "category_A",
        "category_B",
        "hard_constraint_flags",
        "candidate_source",
        "retrieval_score",
        "name_similarity",
        "char_tfidf_similarity",
        "brand_compatibility",
        "size_compatibility",
        "pack_count_compatibility",
        "category_compatibility",
        "item_type_compatibility",
        "tag_attribute_compatibility",
        "private_label_A",
        "private_label_B",
    ]
    present = [column for column in columns if column in matches.columns]
    return matches[present].copy()


def _print_risk_examples(scored: pd.DataFrame) -> None:
    checks = {
        "high name similarity but size mismatch": "size_mismatch",
        "high name similarity but flavor mismatch": "flavor_mismatch",
        "high name similarity but brand mismatch": "national_brand_mismatch",
        "high name similarity but product type mismatch": "product_type_mismatch",
    }
    for label, flag in checks.items():
        risky = scored[
            (scored["name_similarity"] >= 0.80)
            & scored["hard_constraint_flags"].fillna("").str.contains(flag, regex=False)
        ].sort_values("name_similarity", ascending=False)
        _log(f"\n{label}: {len(risky):,}")
        if not risky.empty:
            _log(
                risky[["item_id_A", "item_id_B", "name_A", "name_B", "score", "hard_constraint_flags"]]
                .head(5)
                .to_string(index=False, max_colwidth=80)
            )


def run_pipeline(args: argparse.Namespace) -> pd.DataFrame:
    load_dotenv()
    if args.llm_limit < 0:
        raise ValueError("--llm-limit must be 0 or a positive integer")
    if args.llm_timeout_seconds <= 0:
        raise ValueError("--llm-timeout-seconds must be positive")

    config: MatchConfig = replace(
        DEFAULT_CONFIG,
        deterministic_accept_threshold=args.deterministic_threshold,
        tfidf_min_similarity=args.tfidf_min_similarity,
        tfidf_top_k=args.tfidf_top_k,
        llm_max_reviews=None if args.llm_limit == 0 else args.llm_limit,
        llm_timeout_seconds=args.llm_timeout_seconds,
    )

    _log("Loading raw CSVs")
    raw_a = load_raw_csv(args.store_a)
    raw_b = load_raw_csv(args.store_b)
    _log(f"Store A raw: {raw_a.shape[0]:,} rows x {raw_a.shape[1]:,} columns")
    _log(f"Store B raw: {raw_b.shape[0]:,} rows x {raw_b.shape[1]:,} columns")

    _log("\nReconstructing canonical schemas")
    store_a, quarantine_a = build_canonical_schema(raw_a, "A", config)
    store_b, quarantine_b = build_canonical_schema(raw_b, "B", config)
    _log(f"Store A canonical: {len(store_a):,}; quarantined malformed rows: {len(quarantine_a):,}")
    _log(f"Store B canonical: {len(store_b):,}; quarantined malformed rows: {len(quarantine_b):,}")

    _log("\nGenerating candidates")
    candidates = generate_candidates(store_a, store_b, config)
    _log(f"Candidate pairs: {len(candidates):,}")

    _log("\nScoring candidates")
    scored = score_candidates(candidates, store_a, store_b, config)
    _log(f"Scored pairs: {len(scored):,}")
    _log(f"Hard-constraint rejections among candidates: {scored['violates_hard_constraints'].sum():,}")

    deterministic = choose_deterministic_matches(scored, config)
    _log(f"Deterministic accepted matches: {len(deterministic):,}")

    llm_matches = pd.DataFrame()
    if args.use_llm:
        _log("\nRunning optional LLM reranking for ambiguous cases")
        llm_matches = rerank_ambiguous_matches(scored, store_a, store_b, deterministic, config)
        _log(f"LLM accepted matches: {len(llm_matches):,}")

    accepted = pd.concat([deterministic, llm_matches], ignore_index=True) if not llm_matches.empty else deterministic
    if not accepted.empty:
        accepted = accepted.sort_values(["item_id_A", "score"], ascending=[True, False], kind="mergesort")
        accepted = accepted.drop_duplicates(subset=["item_id_A"], keep="first")
    accepted = _sort_matches(accepted)

    matches = accepted[["item_id_A", "item_id_B"]].copy()
    debug = _debug_columns(accepted)

    write_matches(matches, args.output)
    write_debug(debug, args.debug_output)
    if len(debug) > 0:
        sample_n = min(config.review_sample_size, len(debug))
        review = debug.sample(sample_n, random_state=config.random_seed).sort_values("item_id_A")
        write_debug(review, args.review_output)

    _log(f"\nWrote {len(matches):,} matches to {args.output}")
    _log(f"Wrote debug matches to {args.debug_output}")
    if "match_source" in accepted:
        _log("\nMatches by source")
        _log(accepted["match_source"].value_counts().to_string())
    _print_risk_examples(scored)
    return matches


def main() -> None:
    run_pipeline(parse_args())


if __name__ == "__main__":
    main()

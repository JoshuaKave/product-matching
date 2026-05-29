"""Deterministic product-aware scoring."""

from __future__ import annotations

from difflib import SequenceMatcher
from typing import Any

import numpy as np
import pandas as pd
from tqdm import tqdm

from .config import DEFAULT_CONFIG, MatchConfig
from .validation import hard_constraint_flags, packs_compatible, sizes_compatible

try:
    from rapidfuzz import fuzz
except Exception:  # pragma: no cover - used only when dependency is unavailable.
    fuzz = None


def _token_set(value: Any) -> set[str]:
    if value is None:
        return set()
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return set()
    return set(text.split())


def _ratio(left: str, right: str) -> float:
    if not left or not right:
        return 0.0
    if fuzz is not None:
        return max(fuzz.token_set_ratio(left, right), fuzz.token_sort_ratio(left, right)) / 100.0
    return SequenceMatcher(None, left, right).ratio()


def _char_ratio(left: str, right: str) -> float:
    if not left or not right:
        return 0.0
    if fuzz is not None:
        return fuzz.QRatio(left, right) / 100.0
    return SequenceMatcher(None, left, right).ratio()


def _brand_compatibility(a: dict[str, Any], b: dict[str, Any]) -> float:
    brand_a = a["canonical_brand"]
    brand_b = b["canonical_brand"]
    private_a = a["canonical_private_label"] == "true"
    private_b = b["canonical_private_label"] == "true"
    brand_in_name = _brand_matches(a, b)
    if brand_a and brand_b and brand_a == brand_b:
        return 1.0
    if brand_in_name and not (private_a != private_b):
        return 0.9
    if private_a and private_b:
        return 0.9
    if brand_a and brand_b and not private_a and not private_b:
        return 0.0
    if private_a != private_b and (brand_a or brand_b):
        return 0.1
    if not brand_a or not brand_b:
        return 0.55
    return 0.4


def _brand_matches(a: dict[str, Any], b: dict[str, Any]) -> bool:
    brand_a = a.get("canonical_brand") or ""
    brand_b = b.get("canonical_brand") or ""
    name_a = f" {a.get('canonical_name') or ''} "
    name_b = f" {b.get('canonical_name') or ''} "
    if brand_a and brand_b and brand_a == brand_b:
        return True
    if brand_a and len(brand_a) > 2 and f" {brand_a} " in name_b:
        return True
    if brand_b and len(brand_b) > 2 and f" {brand_b} " in name_a:
        return True
    return False


def _size_compatibility(a: dict[str, Any], b: dict[str, Any]) -> float:
    dim_a = a.get("canonical_size_dimension") or ""
    dim_b = b.get("canonical_size_dimension") or ""
    val_a = a.get("canonical_size_base_value")
    val_b = b.get("canonical_size_base_value")
    if not dim_a or not dim_b or pd.isna(val_a) or pd.isna(val_b):
        return 0.70
    if not sizes_compatible(a, b):
        return 0.0
    diff = abs(float(val_a) - float(val_b))
    denom = max(float(val_a), float(val_b), 1.0)
    return max(0.85, 1.0 - diff / denom)


def _pack_compatibility(a: dict[str, Any], b: dict[str, Any]) -> float:
    pack_a = a.get("canonical_pack_count")
    pack_b = b.get("canonical_pack_count")
    if pd.isna(pack_a) or pd.isna(pack_b) or pack_a is None or pack_b is None:
        return 0.90
    return 1.0 if packs_compatible(a, b) else 0.0


def _category_compatibility(a: dict[str, Any], b: dict[str, Any]) -> float:
    pairs = [
        ("canonical_subcategory", 1.0),
        ("canonical_category", 0.9),
        ("canonical_category_3", 0.85),
        ("canonical_department", 0.55),
    ]
    for column, score in pairs:
        left = a.get(column) or ""
        right = b.get(column) or ""
        if left and right and left == right:
            return score
    product_a = _token_set(a.get("product_type_terms"))
    product_b = _token_set(b.get("product_type_terms"))
    if product_a and product_b and product_a & product_b:
        return 0.85
    a_tokens = _token_set(" ".join(str(a.get(col) or "") for col, _ in pairs))
    b_tokens = _token_set(" ".join(str(b.get(col) or "") for col, _ in pairs))
    if not a_tokens or not b_tokens:
        return 0.45
    overlap = len(a_tokens & b_tokens) / len(a_tokens | b_tokens)
    if overlap >= 0.4:
        return 0.75
    if overlap >= 0.2:
        return 0.6
    return 0.3


def _item_type_compatibility(a: dict[str, Any], b: dict[str, Any]) -> float:
    a_tokens = _token_set(a.get("canonical_item_type"))
    b_tokens = _token_set(b.get("canonical_item_type"))
    if not a_tokens or not b_tokens:
        return 0.75
    if a_tokens & b_tokens:
        return 1.0
    return 0.35


def _tag_attribute_compatibility(a: dict[str, Any], b: dict[str, Any]) -> float:
    attrs_a = _token_set(a.get("attribute_terms"))
    attrs_b = _token_set(b.get("attribute_terms"))
    if not attrs_a and not attrs_b:
        return 0.85
    if attrs_a == attrs_b:
        return 1.0
    if attrs_a and attrs_b:
        return len(attrs_a & attrs_b) / len(attrs_a | attrs_b)
    return 0.25


def _record_arrays(df: pd.DataFrame) -> list[dict[str, Any]]:
    return df.to_dict(orient="records")


def score_candidates(
    candidates: pd.DataFrame,
    store_a: pd.DataFrame,
    store_b: pd.DataFrame,
    config: MatchConfig = DEFAULT_CONFIG,
) -> pd.DataFrame:
    if candidates.empty:
        return candidates.copy()

    a_records = _record_arrays(store_a)
    b_records = _record_arrays(store_b)
    output: list[dict[str, Any]] = []

    for row in tqdm(candidates.itertuples(index=False), total=len(candidates), desc="scoring candidates"):
        a = a_records[int(row.a_idx)]
        b = b_records[int(row.b_idx)]
        name_similarity = _ratio(a["canonical_name"], b["canonical_name"])
        char_similarity = max(float(row.retrieval_score or 0.0), _char_ratio(a["canonical_name"], b["canonical_name"]))
        size_compatibility = _size_compatibility(a, b)
        brand_compatibility = _brand_compatibility(a, b)
        category_compatibility = _category_compatibility(a, b)
        pack_count_compatibility = _pack_compatibility(a, b)
        item_type_compatibility = _item_type_compatibility(a, b)
        tag_attribute_compatibility = _tag_attribute_compatibility(a, b)

        score = (
            0.25 * name_similarity
            + 0.20 * size_compatibility
            + 0.15 * brand_compatibility
            + 0.15 * category_compatibility
            + 0.10 * pack_count_compatibility
            + 0.05 * item_type_compatibility
            + 0.05 * tag_attribute_compatibility
            + 0.05 * char_similarity
        )
        flags = hard_constraint_flags(a, b)
        if not flags:
            brand_matches = _brand_matches(a, b)
            both_private = (
                a["canonical_private_label"] == "true"
                and b["canonical_private_label"] == "true"
            )
            type_overlap = bool(_token_set(a.get("product_type_terms")) & _token_set(b.get("product_type_terms")))
            strong_size = size_compatibility >= 0.85
            if brand_matches and strong_size and name_similarity >= 0.86:
                score = max(score, 0.92)
            elif brand_matches and name_similarity >= 0.92 and size_compatibility >= 0.70:
                score = max(score, 0.91)
            elif both_private and strong_size and name_similarity >= 0.82 and (type_overlap or category_compatibility >= 0.6):
                score = max(score, 0.90)
            elif not a["canonical_brand"] and not b["canonical_brand"] and strong_size and name_similarity >= 0.94:
                score = max(score, 0.90)
        if flags:
            score = min(score, 0.69)

        output.append(
            {
                "a_idx": int(row.a_idx),
                "b_idx": int(row.b_idx),
                "item_id_A": a["item_id"],
                "item_id_B": b["item_id"],
                "candidate_source": row.candidate_source,
                "retrieval_score": float(row.retrieval_score or 0.0),
                "score": float(np.clip(score, 0.0, 1.0)),
                "name_similarity": name_similarity,
                "char_tfidf_similarity": char_similarity,
                "brand_compatibility": brand_compatibility,
                "size_compatibility": size_compatibility,
                "pack_count_compatibility": pack_count_compatibility,
                "category_compatibility": category_compatibility,
                "item_type_compatibility": item_type_compatibility,
                "tag_attribute_compatibility": tag_attribute_compatibility,
                "hard_constraint_flags": "|".join(flags),
                "violates_hard_constraints": bool(flags),
                "name_A": a["name_raw"],
                "name_B": b["name_raw"],
                "brand_A": a["brand_raw"],
                "brand_B": b["brand_raw"],
                "size_A": a["canonical_size_text"],
                "size_B": b["canonical_size_text"],
                "category_A": a["canonical_category"],
                "category_B": b["canonical_category"],
                "private_label_A": a["canonical_private_label"],
                "private_label_B": b["canonical_private_label"],
            }
        )

    return pd.DataFrame(output)


def choose_deterministic_matches(
    scored: pd.DataFrame,
    config: MatchConfig = DEFAULT_CONFIG,
) -> pd.DataFrame:
    if scored.empty:
        return scored.copy()
    eligible = scored[
        (scored["score"] >= config.deterministic_accept_threshold)
        & ~scored["violates_hard_constraints"]
    ].copy()
    if eligible.empty:
        return eligible
    eligible["match_source"] = np.where(
        eligible["candidate_source"].str.contains("upc_exact", regex=False),
        "upc_exact",
        "deterministic_high_confidence",
    )
    eligible["match_type"] = np.where(
        eligible["candidate_source"].str.contains("upc_exact", regex=False),
        "exact",
        "exact_or_equivalent",
    )
    eligible["confidence"] = eligible["score"]
    eligible["reason"] = "deterministic score met threshold and hard validation passed"
    eligible = eligible.sort_values(["item_id_A", "score"], ascending=[True, False], kind="mergesort")
    return eligible.drop_duplicates(subset=["item_id_A"], keep="first").reset_index(drop=True)

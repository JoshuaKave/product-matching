"""Candidate generation for Store A to Store B matching."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import pandas as pd
from tqdm import tqdm

from .config import DEFAULT_CONFIG, MatchConfig


@dataclass(frozen=True)
class CandidateIndexes:
    brand_size: dict[tuple[str, str], list[int]]
    category_size: dict[tuple[str, str], list[int]]
    subcategory_size: dict[tuple[str, str], list[int]]
    private_category_size: dict[tuple[str, str], list[int]]
    upc: dict[str, list[int]]


def _size_key(row: pd.Series) -> str:
    dimension = str(row.get("canonical_size_dimension") or "")
    value = row.get("canonical_size_base_value")
    unit = str(row.get("canonical_size_unit") or "")
    if not dimension or pd.isna(value):
        return ""
    return f"{dimension}:{unit}:{round(float(value), 2)}"


def _upc_values(value: str) -> list[str]:
    if not value:
        return []
    return [part for part in str(value).split("|") if part]


def build_candidate_indexes(store_b: pd.DataFrame) -> CandidateIndexes:
    indexes = CandidateIndexes(
        brand_size=defaultdict(list),
        category_size=defaultdict(list),
        subcategory_size=defaultdict(list),
        private_category_size=defaultdict(list),
        upc=defaultdict(list),
    )
    for idx, row in store_b.iterrows():
        size = _size_key(row)
        brand = row["canonical_brand"]
        category = row["canonical_category"]
        subcategory = row["canonical_subcategory"]
        if brand and size:
            indexes.brand_size[(brand, size)].append(idx)
        if category and size:
            indexes.category_size[(category, size)].append(idx)
        if subcategory and size:
            indexes.subcategory_size[(subcategory, size)].append(idx)
        if row["canonical_private_label"] == "true" and category and size:
            indexes.private_category_size[(category, size)].append(idx)
        for upc in _upc_values(row.get("upc_candidates", "")):
            indexes.upc[upc].append(idx)
    return indexes


def _append_limited(
    a_idx: int,
    b_indices: list[int],
    source: str,
    pairs: list[tuple[int, int, str, float]],
    limit: int,
) -> None:
    for b_idx in b_indices[:limit]:
        pairs.append((a_idx, b_idx, source, 0.0))


def generate_structured_candidates(
    store_a: pd.DataFrame,
    store_b: pd.DataFrame,
    config: MatchConfig = DEFAULT_CONFIG,
) -> pd.DataFrame:
    indexes = build_candidate_indexes(store_b)
    pairs: list[tuple[int, int, str, float]] = []

    iterator = store_a.iterrows()
    for a_idx, row in tqdm(iterator, total=len(store_a), desc="structured candidates"):
        size = _size_key(row)
        brand = row["canonical_brand"]
        category = row["canonical_category"]
        subcategory = row["canonical_subcategory"]

        for upc in _upc_values(row.get("upc_candidates", "")):
            _append_limited(
                a_idx,
                indexes.upc.get(upc, []),
                "upc_exact",
                pairs,
                config.structured_candidates_per_key,
            )

        if brand and size:
            _append_limited(
                a_idx,
                indexes.brand_size.get((brand, size), []),
                "brand_size",
                pairs,
                config.structured_candidates_per_key,
            )
        if subcategory and size:
            _append_limited(
                a_idx,
                indexes.subcategory_size.get((subcategory, size), []),
                "subcategory_size",
                pairs,
                config.structured_candidates_per_key,
            )
        if category and size:
            _append_limited(
                a_idx,
                indexes.category_size.get((category, size), []),
                "category_size",
                pairs,
                config.structured_candidates_per_key,
            )
        if row["canonical_private_label"] == "true" and category and size:
            _append_limited(
                a_idx,
                indexes.private_category_size.get((category, size), []),
                "private_category_size",
                pairs,
                config.structured_candidates_per_key,
            )

    if not pairs:
        return pd.DataFrame(columns=["a_idx", "b_idx", "candidate_source", "retrieval_score"])
    return pd.DataFrame(pairs, columns=["a_idx", "b_idx", "candidate_source", "retrieval_score"])


def generate_lexical_candidates(
    store_a: pd.DataFrame,
    store_b: pd.DataFrame,
    config: MatchConfig = DEFAULT_CONFIG,
) -> pd.DataFrame:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.neighbors import NearestNeighbors

    vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=2,
        max_features=config.tfidf_max_features,
        dtype=np.float32,
        norm="l2",
    )
    b_text = store_b["canonical_search_text"].fillna("").astype(str)
    a_text = store_a["canonical_search_text"].fillna("").astype(str)
    b_matrix = vectorizer.fit_transform(b_text)
    a_matrix = vectorizer.transform(a_text)

    n_neighbors = min(config.tfidf_top_k, len(store_b))
    nn = NearestNeighbors(metric="cosine", algorithm="brute", n_neighbors=n_neighbors, n_jobs=-1)
    nn.fit(b_matrix)

    pairs: list[tuple[int, int, str, float]] = []
    for start in tqdm(range(0, len(store_a), config.tfidf_batch_size), desc="lexical candidates"):
        end = min(start + config.tfidf_batch_size, len(store_a))
        distances, indices = nn.kneighbors(a_matrix[start:end], return_distance=True)
        similarities = 1.0 - distances
        for row_offset in range(indices.shape[0]):
            a_idx = start + row_offset
            for b_idx, score in zip(indices[row_offset], similarities[row_offset]):
                if score >= config.tfidf_min_similarity:
                    pairs.append((a_idx, int(b_idx), "tfidf_char", float(score)))

    if not pairs:
        return pd.DataFrame(columns=["a_idx", "b_idx", "candidate_source", "retrieval_score"])
    return pd.DataFrame(pairs, columns=["a_idx", "b_idx", "candidate_source", "retrieval_score"])


def merge_and_cap_candidates(
    candidates: list[pd.DataFrame],
    config: MatchConfig = DEFAULT_CONFIG,
) -> pd.DataFrame:
    frames = [frame for frame in candidates if not frame.empty]
    if not frames:
        return pd.DataFrame(columns=["a_idx", "b_idx", "candidate_source", "retrieval_score"])
    merged = pd.concat(frames, ignore_index=True)
    merged["candidate_source"] = merged["candidate_source"].astype(str)
    grouped = (
        merged.groupby(["a_idx", "b_idx"], as_index=False)
        .agg(
            candidate_source=("candidate_source", lambda values: "|".join(sorted(set(values)))),
            retrieval_score=("retrieval_score", "max"),
        )
    )
    grouped = grouped.sort_values(
        ["a_idx", "retrieval_score", "candidate_source"],
        ascending=[True, False, True],
        kind="mergesort",
    )
    return grouped.groupby("a_idx", group_keys=False).head(config.max_candidates_per_a).reset_index(drop=True)


def generate_candidates(
    store_a: pd.DataFrame,
    store_b: pd.DataFrame,
    config: MatchConfig = DEFAULT_CONFIG,
) -> pd.DataFrame:
    structured = generate_structured_candidates(store_a, store_b, config)
    lexical = generate_lexical_candidates(store_a, store_b, config)
    return merge_and_cap_candidates([structured, lexical], config)


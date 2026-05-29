"""Optional GPT listwise reranking for ambiguous product matches."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd
from pydantic import BaseModel, Field, ValidationError
from tenacity import retry, stop_after_attempt, wait_exponential
from tqdm import tqdm

from .config import DEFAULT_CONFIG, MatchConfig
from .validation import hard_constraint_flags


class RerankDecision(BaseModel):
    item_id_B: str | None = None
    match_type: str = Field(pattern="^(exact|non_exact|no_match)$")
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str


def _cache_key(item_id_a: str, candidate_ids: list[str]) -> str:
    payload = json.dumps({"item_id_A": item_id_a, "candidate_ids": candidate_ids}, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _load_cache(path: str | Path) -> dict[str, dict[str, Any]]:
    cache_path = Path(path)
    if not cache_path.exists():
        return {}
    cache: dict[str, dict[str, Any]] = {}
    with cache_path.open() as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            cache[record["key"]] = record["decision"]
    return cache


def _append_cache(path: str | Path, key: str, decision: RerankDecision) -> None:
    cache_path = Path(path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("a") as handle:
        handle.write(json.dumps({"key": key, "decision": decision.model_dump()}, sort_keys=True) + "\n")


def _prompt_for_group(group: pd.DataFrame) -> str:
    first = group.iloc[0]
    candidates = []
    for _, row in group.iterrows():
        candidates.append(
            {
                "item_id_B": str(row["item_id_B"]),
                "name": row["name_B"],
                "brand": row["brand_B"],
                "size": row["size_B"],
                "category": row["category_B"],
                "score": round(float(row["score"]), 3),
            }
        )
    payload = {
        "task": "Select the single best customer-equivalent grocery product match or NO_MATCH.",
        "rules": [
            "Prefer exact same national-brand products.",
            "For private-label products, allow equivalent store-brand products if a customer would consider them essentially the same.",
            "Reject different sizes, flavors, forms, pack counts, or different national brands.",
            "Return strict JSON only with item_id_B, match_type, confidence, and reason.",
        ],
        "store_a_product": {
            "item_id_A": str(first["item_id_A"]),
            "name": first["name_A"],
            "brand": first["brand_A"],
            "size": first["size_A"],
            "category": first["category_A"],
        },
        "store_b_candidates": candidates,
    }
    return json.dumps(payload, ensure_ascii=False)


def _should_try_chat_fallback(exc: Exception) -> bool:
    status_code = getattr(exc, "status_code", None)
    return isinstance(exc, AttributeError) or status_code in {400, 404}


@retry(wait=wait_exponential(multiplier=1, min=1, max=10), stop=stop_after_attempt(3), reraise=True)
def _call_openai(prompt: str, model: str, timeout_seconds: float) -> dict[str, Any]:
    from openai import OpenAI

    client = OpenAI(timeout=timeout_seconds)
    # Responses API first; fall back to chat completions for older SDKs.
    try:
        response = client.responses.create(
            model=model,
            input=[
                {
                    "role": "system",
                    "content": "You are a strict grocery product entity-resolution reviewer.",
                },
                {"role": "user", "content": prompt},
            ],
            text={"format": {"type": "json_object"}},
        )
        text = response.output_text
    except Exception as exc:
        if not _should_try_chat_fallback(exc):
            raise
        response = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": "You are a strict grocery product entity-resolution reviewer. Return JSON only.",
                },
                {"role": "user", "content": prompt},
            ],
            response_format={"type": "json_object"},
        )
        text = response.choices[0].message.content
    return json.loads(text)


def rerank_ambiguous_matches(
    scored: pd.DataFrame,
    store_a: pd.DataFrame,
    store_b: pd.DataFrame,
    already_accepted: pd.DataFrame,
    config: MatchConfig = DEFAULT_CONFIG,
) -> pd.DataFrame:
    if scored.empty:
        return pd.DataFrame()

    accepted_a = set(already_accepted["item_id_A"]) if not already_accepted.empty else set()
    ambiguous = scored[
        (~scored["item_id_A"].isin(accepted_a))
        & ~scored["violates_hard_constraints"]
        & (scored["score"] >= config.llm_min_score)
        & (scored["score"] < config.llm_max_score)
    ].copy()
    if ambiguous.empty:
        return pd.DataFrame()

    cache = _load_cache(config.llm_cache_path)
    groups: list[tuple[str, pd.DataFrame]] = []
    for item_id_a, group in ambiguous.sort_values("score", ascending=False).groupby("item_id_A", sort=False):
        top = group.head(config.llm_candidate_count).copy()
        if len(top) >= 2:
            groups.append((str(item_id_a), top))

    eligible_count = len(groups)
    if config.llm_max_reviews is not None:
        groups = groups[: config.llm_max_reviews]

    limit_note = "no limit" if config.llm_max_reviews is None else f"limit {config.llm_max_reviews:,}"
    print(
        f"LLM reranking {len(groups):,} of {eligible_count:,} eligible ambiguous products "
        f"({limit_note}; timeout {config.llm_timeout_seconds:g}s/request)",
        flush=True,
    )

    decisions: list[pd.Series] = []
    cache_hits = 0
    api_calls = 0
    failures = 0
    first_error = ""
    for item_id_a, top in tqdm(groups, total=len(groups), desc="llm rerank"):
        key = _cache_key(str(item_id_a), [str(x) for x in top["item_id_B"].tolist()])
        try:
            if key in cache:
                cache_hits += 1
                decision = RerankDecision.model_validate(cache[key])
            else:
                api_calls += 1
                decision = RerankDecision.model_validate(
                    _call_openai(_prompt_for_group(top), config.llm_model, config.llm_timeout_seconds)
                )
                _append_cache(config.llm_cache_path, key, decision)
        except (ValidationError, Exception) as exc:
            failures += 1
            if not first_error:
                first_error = f"{type(exc).__name__}: {exc}"
            continue

        if decision.match_type == "no_match" or decision.confidence < config.llm_accept_confidence:
            continue
        selected = top[top["item_id_B"].astype(str) == str(decision.item_id_B)]
        if selected.empty:
            continue
        row = selected.iloc[0].copy()
        a_record = store_a.iloc[int(row["a_idx"])].to_dict()
        b_record = store_b.iloc[int(row["b_idx"])].to_dict()
        if hard_constraint_flags(a_record, b_record):
            continue
        row["match_source"] = "llm_rerank"
        row["match_type"] = decision.match_type
        row["confidence"] = decision.confidence
        row["reason"] = decision.reason
        decisions.append(row)

    print(
        f"LLM rerank summary: {len(decisions):,} accepted, {cache_hits:,} cache hits, "
        f"{api_calls:,} API calls, {failures:,} failures",
        flush=True,
    )
    if first_error:
        print(f"First LLM error: {first_error}", flush=True)

    if not decisions:
        return pd.DataFrame()
    return pd.DataFrame(decisions).drop_duplicates(subset=["item_id_A"], keep="first").reset_index(drop=True)

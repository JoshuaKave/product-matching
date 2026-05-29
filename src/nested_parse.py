"""Robust parsing helpers for nested/stringified raw fields."""

from __future__ import annotations

import ast
import json
import math
import re
from collections.abc import Mapping
from typing import Any


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    return False


def safe_parse_nested(value: Any) -> dict[str, Any]:
    """Parse a nested field into a dictionary.

    Handles missing values, already-dict values, JSON strings, Python-literal
    dict strings, malformed values, and non-dict parsed payloads.
    """
    if _is_missing(value):
        return {}
    if isinstance(value, Mapping):
        return dict(value)
    if not isinstance(value, str):
        return {}

    text = value.strip()
    if not text or text.lower() in {"nan", "none", "null"}:
        return {}

    for parser in (json.loads, ast.literal_eval):
        try:
            parsed = parser(text)
        except Exception:
            continue
        if isinstance(parsed, Mapping):
            return dict(parsed)
    return {}


def parse_tags(value: Any) -> list[str]:
    """Parse tags from dict/list/set-like strings into normalized raw labels."""
    if _is_missing(value):
        return []
    if isinstance(value, Mapping):
        tags: list[str] = []
        for key, item in value.items():
            tags.append(str(key))
            if item not in (None, "", False):
                tags.append(str(item))
        return tags
    if isinstance(value, (list, tuple, set)):
        return [str(item) for item in value if str(item).strip()]
    if not isinstance(value, str):
        return []

    text = value.strip()
    if not text or text in {"{}", "[]"} or text.lower() in {"nan", "none", "null"}:
        return []

    for parser in (json.loads, ast.literal_eval):
        try:
            parsed = parser(text)
        except Exception:
            continue
        if isinstance(parsed, Mapping):
            return parse_tags(parsed)
        if isinstance(parsed, (list, tuple, set)):
            return [str(item) for item in parsed if str(item).strip()]

    # Wegmans often has values like {Organic,"Wegmans Brand","Gluten Free"}.
    if text.startswith("{") and text.endswith("}"):
        inner = text[1:-1].strip()
        if not inner:
            return []
        parts = re.findall(r'"([^"]+)"|([^,]+)', inner)
        return [
            (quoted or bare).strip().strip("'\"")
            for quoted, bare in parts
            if (quoted or bare).strip().strip("'\"")
        ]

    return [text]


def get_nested_field(parsed_dict: Mapping[str, Any], key: str, default: Any = None) -> Any:
    return parsed_dict.get(key, default) if isinstance(parsed_dict, Mapping) else default


def extract_category_levels(item_info: Mapping[str, Any]) -> dict[str, Any]:
    return {f"category_{idx}": get_nested_field(item_info, f"category_{idx}") for idx in range(4)}


def extract_size_fields(sizing_comp: Mapping[str, Any]) -> dict[str, Any]:
    keys = [
        "size_user_friendly",
        "unit_price",
        "uom_unit_price",
        "size_from_unit_price",
        "size",
        "uom",
        "display_uom",
        "billed_by_weight",
        "ordered_by_weight",
        "avg_size_per_piece",
        "uom_avg_size_per_piece",
        "uom_billed_by_weight",
        "uom_ordered_by_weight",
        "num_servings_nutrition",
        "serving_size_nutrition",
        "serving_size_uom_nutrition",
    ]
    return {key: get_nested_field(sizing_comp, key) for key in keys}


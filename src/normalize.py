"""Canonical product schema construction."""

from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import asdict, dataclass
from html import unescape
from typing import Any

import pandas as pd

from .config import DEFAULT_CONFIG, MatchConfig
from .nested_parse import (
    extract_category_levels,
    extract_size_fields,
    parse_tags,
    safe_parse_nested,
)


HTML_RE = re.compile(r"<[^>]+>")
NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")

UNIT_PATTERN = (
    r"fl\.?\s*oz|fluid\s*ounces?|ounces?|oz|lbs?|pounds?|lb|"
    r"kilograms?|kg|grams?|g|milliliters?|ml|liters?|litres?|l|"
    r"gallons?|gal|counts?|ct|packs?|pk|each"
)
SIZE_RE = re.compile(rf"(?<![a-z0-9])(\d+(?:\.\d+)?)\s*(?:-?\s*)({UNIT_PATTERN})\b", re.I)
PACK_RE = re.compile(r"(?<![a-z0-9])(\d+)\s*(?:-?\s*)?(packs?|pk|counts?|ct)\b", re.I)
LABELED_UPC_RE = re.compile(r"\b(?:upc|gtin|ean|barcode)\D{0,20}(\d{8,14})\b", re.I)

STOP_TOKENS = {
    "a",
    "an",
    "and",
    "by",
    "for",
    "from",
    "in",
    "of",
    "on",
    "or",
    "the",
    "to",
    "with",
}


@dataclass(frozen=True)
class SizeInfo:
    text: str = ""
    value: float | None = None
    unit: str = ""
    dimension: str = ""
    base_value: float | None = None
    pack_count: int | None = None


def clean_html(value: Any) -> str:
    if pd.isna(value):
        return ""
    text = unescape(str(value))
    return HTML_RE.sub(" ", text)


def normalize_text(value: Any) -> str:
    if pd.isna(value):
        return ""
    text = clean_html(value)
    text = unicodedata.normalize("NFKD", text)
    text = text.encode("ascii", "ignore").decode("ascii")
    text = text.casefold()
    text = text.replace("&", " and ")
    text = NON_ALNUM_RE.sub(" ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _first_nonempty(*values: Any) -> Any:
    for value in values:
        if value is None:
            continue
        if isinstance(value, float) and math.isnan(value):
            continue
        if str(value).strip():
            return value
    return ""


def canonicalize_unit(unit: str) -> tuple[str, str, float]:
    unit_norm = normalize_text(unit)
    unit_norm = unit_norm.replace("fl oz", "fl oz")
    if unit_norm in {"ounce", "ounces", "oz"}:
        return "oz", "mass", 1.0
    if unit_norm in {"lb", "lbs", "pound", "pounds"}:
        return "oz", "mass", 16.0
    if unit_norm in {"g", "gram", "grams"}:
        return "oz", "mass", 1.0 / 28.349523125
    if unit_norm in {"kg", "kilogram", "kilograms"}:
        return "oz", "mass", 35.27396195
    if unit_norm in {"fl oz", "fluid ounce", "fluid ounces"}:
        return "fl oz", "volume", 1.0
    if unit_norm in {"ml", "milliliter", "milliliters"}:
        return "fl oz", "volume", 1.0 / 29.5735295625
    if unit_norm in {"l", "liter", "liters", "litre", "litres"}:
        return "fl oz", "volume", 33.8140227
    if unit_norm in {"gal", "gallon", "gallons"}:
        return "fl oz", "volume", 128.0
    if unit_norm in {"ct", "count", "counts", "pack", "packs", "pk", "each"}:
        return "count", "count", 1.0
    return unit_norm, "", 1.0


def _format_size_text(value: float, unit: str) -> str:
    amount = str(int(value)) if float(value).is_integer() else f"{value:g}"
    return f"{amount} {unit}"


def extract_primary_size_text(text: Any) -> str:
    text_norm = str(text or "")
    matches = list(SIZE_RE.finditer(text_norm))
    if not matches:
        return ""
    for match in matches:
        _, dimension, _ = canonicalize_unit(match.group(2))
        if dimension in {"mass", "volume"}:
            return _format_size_text(float(match.group(1)), canonicalize_unit(match.group(2))[0])
    match = matches[0]
    return _format_size_text(float(match.group(1)), canonicalize_unit(match.group(2))[0])


def extract_pack_count(text: Any) -> int | None:
    if pd.isna(text):
        return None
    raw = str(text)
    match = PACK_RE.search(raw)
    if match:
        count = int(match.group(1))
        return count if count > 0 else None
    # "12 cupcakes" and similar are deliberately not parsed as pack counts.
    return None


def parse_size_text(size_text: Any, name_text: Any = "") -> SizeInfo:
    text = str(size_text or "").strip()
    pack_count = extract_pack_count(" ".join([str(name_text or ""), text]))
    matches = list(SIZE_RE.finditer(text))
    selected = None
    for match in matches:
        _, dimension, _ = canonicalize_unit(match.group(2))
        if dimension in {"mass", "volume"}:
            selected = match
            break
    if selected is None and matches:
        selected = matches[0]

    if selected is None:
        return SizeInfo(text=normalize_text(text), pack_count=pack_count)

    value = float(selected.group(1))
    unit, dimension, multiplier = canonicalize_unit(selected.group(2))
    base_value = value * multiplier if dimension else None
    normalized = _format_size_text(value, unit)
    return SizeInfo(
        text=normalized,
        value=value,
        unit=unit,
        dimension=dimension,
        base_value=base_value,
        pack_count=pack_count,
    )


def infer_private_label(brand: str, store_label: str, config: MatchConfig = DEFAULT_CONFIG) -> str:
    if not brand:
        return "unknown"
    brands = (
        config.store_a_private_label_brands
        if store_label.upper() == "A"
        else config.store_b_private_label_brands
    )
    return "true" if brand in brands else "unknown"


def _token_set(*values: str) -> set[str]:
    tokens: set[str] = set()
    for value in values:
        tokens.update(t for t in normalize_text(value).split() if t and t not in STOP_TOKENS)
    return tokens


def infer_item_type(name: str, categories: list[str], tags: str, storage_type: str, size_fields: dict[str, Any]) -> str:
    text = " ".join([name, *categories, tags, storage_type]).casefold()
    weighted = bool(size_fields.get("ordered_by_weight")) or bool(size_fields.get("billed_by_weight"))
    labels: list[str] = []
    if weighted:
        labels.append("weighted")
    if any(term in text for term in ["produce", "fresh fruit", "fresh vegetable", "loose"]):
        labels.append("fresh")
    if "frozen" in text:
        labels.append("frozen")
    if "refrigerated" in text or "dairy" in text:
        labels.append("refrigerated")
    if "canned" in text or "can " in text or text.endswith(" can"):
        labels.append("canned")
    if "dry" in text or "pantry" in text:
        labels.append("dry")
    return " ".join(dict.fromkeys(labels))


def extract_terms(text: str, terms: set[str]) -> str:
    haystack = f" {normalize_text(text)} "
    found = [term for term in sorted(terms) if f" {normalize_text(term)} " in haystack]
    return " ".join(found)


def extract_upc_candidates(*nested_values: dict[str, Any]) -> str:
    candidates: set[str] = set()

    def walk(prefix: str, value: Any) -> None:
        label = normalize_text(prefix)
        if isinstance(value, dict):
            for key, item in value.items():
                walk(str(key), item)
            return
        if any(token in label.split() for token in ["upc", "gtin", "ean", "barcode"]):
            for digits in re.findall(r"\d{8,14}", str(value)):
                candidates.add(digits)
                candidates.add(digits.lstrip("0") or digits)
        elif isinstance(value, str):
            for digits in LABELED_UPC_RE.findall(value):
                candidates.add(digits)
                candidates.add(digits.lstrip("0") or digits)

    for nested in nested_values:
        walk("", nested)
    return "|".join(sorted(candidates))


def build_canonical_schema(
    raw_df: pd.DataFrame,
    store_label: str,
    config: MatchConfig = DEFAULT_CONFIG,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return canonical dataframe plus quarantined malformed rows."""
    df = raw_df.copy()
    df.columns = [str(col) for col in df.columns]
    df["source_row"] = range(len(df))
    df["item_id"] = df["item_id"].astype("string")
    valid_item_id = df["item_id"].fillna("").str.fullmatch(r"\d+")
    quarantine = df.loc[~valid_item_id].copy()
    df = df.loc[valid_item_id].copy()
    df = df.drop_duplicates(subset=["item_id"], keep="first").reset_index(drop=True)

    item_info = df.get("item_info", pd.Series("", index=df.index)).map(safe_parse_nested)
    sizing_comp = df.get("sizing_comp", pd.Series("", index=df.index)).map(safe_parse_nested)
    parsed_tags = df.get("tags", pd.Series("", index=df.index)).map(parse_tags)

    rows: list[dict[str, Any]] = []
    for idx, row in df.iterrows():
        info = item_info.iat[idx]
        size_fields = extract_size_fields(sizing_comp.iat[idx])
        categories = extract_category_levels(info)
        tags = " ".join(parsed_tags.iat[idx])

        raw_name = _first_nonempty(row.get("name_clean"), row.get("name"))
        canonical_name = normalize_text(raw_name)
        canonical_brand = normalize_text(row.get("brand_raw", ""))

        department = normalize_text(_first_nonempty(row.get("department"), categories.get("category_0")))
        category = normalize_text(_first_nonempty(row.get("category"), categories.get("category_1")))
        subcategory = normalize_text(_first_nonempty(row.get("subcategory"), categories.get("category_2")))
        category_3 = normalize_text(categories.get("category_3"))

        size_text_source = _first_nonempty(row.get("size_raw"), size_fields.get("size_user_friendly"))
        if not size_text_source:
            size_text_source = extract_primary_size_text(raw_name)
        size_info = parse_size_text(size_text_source, raw_name)

        storage_type = normalize_text(info.get("storage_type"))
        packaging = normalize_text(info.get("packaging_description"))
        item_type = normalize_text(row.get("item_type"))
        if not item_type:
            item_type = infer_item_type(
                canonical_name,
                [department, category, subcategory, category_3],
                tags,
                storage_type,
                size_fields,
            )

        private_label_raw = row.get("is_private_label")
        if pd.notna(private_label_raw) and str(private_label_raw).strip():
            private_label = str(private_label_raw).strip().casefold()
            private_label = "true" if private_label in {"true", "1", "yes"} else "false"
        else:
            private_label = infer_private_label(canonical_brand, store_label, config)

        text_for_terms = " ".join(
            [
                canonical_name,
                canonical_brand,
                category,
                subcategory,
                category_3,
                normalize_text(tags),
            ]
        )
        product_terms = extract_terms(text_for_terms, config.product_type_terms)
        flavor_terms = extract_terms(text_for_terms, config.flavor_terms)
        attribute_terms = extract_terms(text_for_terms, config.hard_attribute_terms)

        search_text = " ".join(
            part
            for part in [
                canonical_name,
                canonical_brand,
                size_info.text,
                category,
                subcategory,
                category_3,
                normalize_text(tags),
                item_type,
                storage_type,
                packaging,
            ]
            if part
        )

        rows.append(
            {
                "row_idx": idx,
                "source_row": row["source_row"],
                "item_id": str(row["item_id"]),
                "name_raw": str(row.get("name", "") or ""),
                "brand_raw": str(row.get("brand_raw", "") or ""),
                "description": str(row.get("description", "") or ""),
                "url": str(row.get("url", "") or ""),
                "canonical_name": canonical_name,
                "canonical_brand": canonical_brand,
                "canonical_department": department,
                "canonical_category": category,
                "canonical_subcategory": subcategory,
                "canonical_category_3": category_3,
                "canonical_size_text": size_info.text,
                "canonical_size_value": size_info.value,
                "canonical_size_unit": size_info.unit,
                "canonical_size_dimension": size_info.dimension,
                "canonical_size_base_value": size_info.base_value,
                "canonical_pack_count": size_info.pack_count,
                "canonical_private_label": private_label,
                "canonical_item_type": item_type,
                "canonical_tags": normalize_text(tags),
                "canonical_search_text": search_text,
                "product_type_terms": product_terms,
                "flavor_terms": flavor_terms,
                "attribute_terms": attribute_terms,
                "upc_candidates": extract_upc_candidates(info, sizing_comp.iat[idx]),
                "storage_type": storage_type,
                "packaging_description": packaging,
                "ordered_by_weight": bool(size_fields.get("ordered_by_weight")),
                "billed_by_weight": bool(size_fields.get("billed_by_weight")),
            }
            | {f"size_{key}": value for key, value in asdict(size_info).items()}
        )

    canonical = pd.DataFrame(rows)
    return canonical.reset_index(drop=True), quarantine.reset_index(drop=True)


"""Hard validation rules for product-pair acceptance."""

from __future__ import annotations

import math
from typing import Mapping, Any


MUTUALLY_EXCLUSIVE_FORMS = {
    "frozen",
    "fresh",
    "canned",
    "refrigerated",
    "dry",
}

TYPE_CONFLICT_GROUPS = [
    {"sauce", "paste", "puree", "salsa", "dressing"},
    {"shampoo", "conditioner", "lotion", "soap"},
    {"milk", "yogurt", "cheese", "butter", "cream"},
    {"cake", "cupcake", "cookie", "cracker", "chips", "cereal"},
    {"tea", "coffee", "juice", "soda", "water"},
]


def _tokens(value: Any) -> set[str]:
    if value is None:
        return set()
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return set()
    return set(text.split())


def _float(value: Any) -> float | None:
    try:
        if value is None or (isinstance(value, float) and math.isnan(value)):
            return None
        return float(value)
    except Exception:
        return None


def _int(value: Any) -> int | None:
    try:
        if value is None or (isinstance(value, float) and math.isnan(value)):
            return None
        return int(value)
    except Exception:
        return None


def sizes_compatible(row_a: Mapping[str, Any], row_b: Mapping[str, Any]) -> bool:
    dim_a = str(row_a.get("canonical_size_dimension") or "")
    dim_b = str(row_b.get("canonical_size_dimension") or "")
    val_a = _float(row_a.get("canonical_size_base_value"))
    val_b = _float(row_b.get("canonical_size_base_value"))
    if not dim_a or not dim_b or val_a is None or val_b is None:
        return True
    if dim_a != dim_b:
        return False
    tolerance = max(0.08 * max(val_a, val_b), 0.15)
    return abs(val_a - val_b) <= tolerance


def packs_compatible(row_a: Mapping[str, Any], row_b: Mapping[str, Any]) -> bool:
    pack_a = _int(row_a.get("canonical_pack_count"))
    pack_b = _int(row_b.get("canonical_pack_count"))
    if pack_a is None or pack_b is None:
        return True
    return pack_a == pack_b


def _national_brand_mismatch(row_a: Mapping[str, Any], row_b: Mapping[str, Any]) -> bool:
    brand_a = str(row_a.get("canonical_brand") or "")
    brand_b = str(row_b.get("canonical_brand") or "")
    if not brand_a or not brand_b or brand_a == brand_b:
        return False
    private_a = row_a.get("canonical_private_label") == "true"
    private_b = row_b.get("canonical_private_label") == "true"
    return not private_a and not private_b


def _private_to_national(row_a: Mapping[str, Any], row_b: Mapping[str, Any]) -> bool:
    private_a = row_a.get("canonical_private_label") == "true"
    private_b = row_b.get("canonical_private_label") == "true"
    brand_a = bool(row_a.get("canonical_brand"))
    brand_b = bool(row_b.get("canonical_brand"))
    return (private_a and brand_b and not private_b) or (private_b and brand_a and not private_a)


def _flavor_conflict(row_a: Mapping[str, Any], row_b: Mapping[str, Any]) -> bool:
    flavors_a = _tokens(row_a.get("flavor_terms"))
    flavors_b = _tokens(row_b.get("flavor_terms"))
    if not flavors_a or not flavors_b:
        return False
    return flavors_a != flavors_b


def _attribute_conflict(row_a: Mapping[str, Any], row_b: Mapping[str, Any]) -> bool:
    attrs_a = _tokens(row_a.get("attribute_terms"))
    attrs_b = _tokens(row_b.get("attribute_terms"))
    if not attrs_a and not attrs_b:
        return False
    hard = {"organic", "decaf", "unsweetened", "nonfat"}
    for attr in hard:
        if (attr in attrs_a) != (attr in attrs_b):
            return True
    return False


def _form_conflict(row_a: Mapping[str, Any], row_b: Mapping[str, Any]) -> bool:
    forms_a = _tokens(row_a.get("canonical_item_type")) & MUTUALLY_EXCLUSIVE_FORMS
    forms_b = _tokens(row_b.get("canonical_item_type")) & MUTUALLY_EXCLUSIVE_FORMS
    if not forms_a or not forms_b:
        return False
    return forms_a.isdisjoint(forms_b)


def _product_type_conflict(row_a: Mapping[str, Any], row_b: Mapping[str, Any]) -> bool:
    types_a = _tokens(row_a.get("product_type_terms"))
    types_b = _tokens(row_b.get("product_type_terms"))
    if not types_a or not types_b or not types_a.isdisjoint(types_b):
        return False
    for group in TYPE_CONFLICT_GROUPS:
        if types_a & group and types_b & group:
            return True
    return False


def hard_constraint_flags(row_a: Mapping[str, Any], row_b: Mapping[str, Any]) -> list[str]:
    flags: list[str] = []
    if not sizes_compatible(row_a, row_b):
        flags.append("size_mismatch")
    if not packs_compatible(row_a, row_b):
        flags.append("pack_count_mismatch")
    if _national_brand_mismatch(row_a, row_b):
        flags.append("national_brand_mismatch")
    if _private_to_national(row_a, row_b):
        flags.append("private_label_to_national_brand")
    if _flavor_conflict(row_a, row_b):
        flags.append("flavor_mismatch")
    if _attribute_conflict(row_a, row_b):
        flags.append("attribute_mismatch")
    if _form_conflict(row_a, row_b):
        flags.append("form_mismatch")
    if _product_type_conflict(row_a, row_b):
        flags.append("product_type_mismatch")
    return flags


def violates_hard_constraints(
    row_a: Mapping[str, Any],
    row_b: Mapping[str, Any],
    features: Mapping[str, Any] | None = None,
) -> bool:
    return bool(hard_constraint_flags(row_a, row_b))

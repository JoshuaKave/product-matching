from __future__ import annotations

import math
import unittest

import pandas as pd

from src.nested_parse import parse_tags, safe_parse_nested
from src.normalize import build_canonical_schema, parse_size_text
from src.validation import hard_constraint_flags


class NestedParseTests(unittest.TestCase):
    def test_safe_parse_nested_handles_common_inputs(self) -> None:
        self.assertEqual(safe_parse_nested(float("nan")), {})
        self.assertEqual(safe_parse_nested(""), {})
        self.assertEqual(safe_parse_nested({"a": 1}), {"a": 1})
        self.assertEqual(safe_parse_nested('{"a": 1}'), {"a": 1})
        self.assertEqual(safe_parse_nested("{'a': 1}"), {"a": 1})
        self.assertEqual(safe_parse_nested("{bad"), {})

    def test_parse_tags_handles_set_like_strings(self) -> None:
        self.assertEqual(parse_tags('{Organic,"Wegmans Brand","Gluten Free"}'), ["Organic", "Wegmans Brand", "Gluten Free"])
        self.assertEqual(parse_tags("['_internal', 'gluten_free']"), ["_internal", "gluten_free"])


class NormalizeTests(unittest.TestCase):
    def test_size_parsing(self) -> None:
        self.assertEqual(parse_size_text("8 oz").unit, "oz")
        self.assertEqual(parse_size_text("12 fl. oz.").dimension, "volume")
        self.assertAlmostEqual(parse_size_text("1 lb").base_value or math.nan, 16.0)
        self.assertEqual(parse_size_text("12 ct.").dimension, "count")
        self.assertEqual(parse_size_text("16 ounce", "(4 pack) product").pack_count, 4)

    def test_private_label_inference(self) -> None:
        raw = pd.DataFrame(
            [
                {
                    "item_id": "1",
                    "name": "Great Value Organic Tomato Sauce, 8 oz",
                    "brand_raw": "Great Value",
                    "item_info": '{"category_0":"Food","category_1":"Pantry","category_2":"Canned Tomatoes"}',
                    "sizing_comp": '{"size_user_friendly": null}',
                }
            ]
        )
        canonical, quarantine = build_canonical_schema(raw, "A")
        self.assertEqual(len(quarantine), 0)
        self.assertEqual(canonical.loc[0, "canonical_private_label"], "true")
        self.assertEqual(canonical.loc[0, "canonical_size_text"], "8 oz")


class ValidationTests(unittest.TestCase):
    def _row(self, **kwargs):
        base = {
            "canonical_brand": "brand",
            "canonical_private_label": "unknown",
            "canonical_size_dimension": "mass",
            "canonical_size_base_value": 8.0,
            "canonical_pack_count": None,
            "flavor_terms": "",
            "attribute_terms": "",
            "canonical_item_type": "",
            "product_type_terms": "sauce",
        }
        base.update(kwargs)
        return base

    def test_hard_validation_rejects_size_brand_and_type_conflicts(self) -> None:
        self.assertIn("size_mismatch", hard_constraint_flags(self._row(), self._row(canonical_size_base_value=15.0)))
        self.assertIn("national_brand_mismatch", hard_constraint_flags(self._row(), self._row(canonical_brand="other")))
        self.assertIn("product_type_mismatch", hard_constraint_flags(self._row(), self._row(product_type_terms="paste")))
        self.assertIn("flavor_mismatch", hard_constraint_flags(self._row(flavor_terms="pumpkin"), self._row(flavor_terms="honey")))


if __name__ == "__main__":
    unittest.main()

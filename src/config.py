"""Configuration values for the BetterBasket matching pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class MatchConfig:
    deterministic_accept_threshold: float = 0.924
    llm_min_score: float = 0.70
    llm_max_score: float = 0.90
    llm_accept_confidence: float = 0.85

    tfidf_top_k: int = 50
    tfidf_min_similarity: float = 0.45
    tfidf_batch_size: int = 2_000
    tfidf_max_features: int = 180_000
    max_candidates_per_a: int = 90
    structured_candidates_per_key: int = 40

    review_sample_size: int = 100
    random_seed: int = 42

    llm_model: str = "gpt-5.4-nano"
    llm_candidate_count: int = 20
    llm_max_reviews: int | None = 500
    llm_timeout_seconds: float = 30.0
    llm_cache_path: str = "outputs/llm_cache.jsonl"

    store_a_private_label_brands: set[str] = field(
        default_factory=lambda: {
            "great value",
            "marketside",
            "freshness guaranteed",
            "bettergoods",
            "sam s choice",
            "equate",
            "mainstays",
        }
    )
    store_b_private_label_brands: set[str] = field(
        default_factory=lambda: {
            "wegmans",
            "topcare",
        }
    )

    # High-precision product-type tokens. These are intentionally conservative:
    # they identify obvious mismatches without attempting a full taxonomy.
    product_type_terms: set[str] = field(
        default_factory=lambda: {
            "sauce",
            "paste",
            "puree",
            "salsa",
            "dressing",
            "yogurt",
            "milk",
            "cheese",
            "butter",
            "cream",
            "cereal",
            "cracker",
            "cookie",
            "chips",
            "coffee",
            "tea",
            "juice",
            "soda",
            "water",
            "shampoo",
            "conditioner",
            "lotion",
            "soap",
            "detergent",
            "diaper",
            "formula",
            "cupcake",
            "cake",
            "bread",
            "pasta",
            "rice",
            "beans",
            "broth",
            "stock",
            "soup",
            "pizza",
            "floss",
        }
    )

    flavor_terms: set[str] = field(
        default_factory=lambda: {
            "vanilla",
            "chocolate",
            "strawberry",
            "honey",
            "pumpkin",
            "spice",
            "blueberry",
            "raspberry",
            "peach",
            "banana",
            "lemon",
            "lime",
            "orange",
            "grape",
            "apple",
            "cherry",
            "caramel",
            "mint",
            "coconut",
            "coffee",
            "mocha",
            "peanut",
            "almond",
            "maple",
            "cinnamon",
            "birthday",
            "confetti",
            "garlic",
            "basil",
            "buffalo",
            "ranch",
            "cheddar",
            "parmesan",
            "pepperoni",
            "turkey",
            "chicken",
            "beef",
        }
    )

    hard_attribute_terms: set[str] = field(
        default_factory=lambda: {
            "organic",
            "decaf",
            "caffeine free",
            "sugar free",
            "unsweetened",
            "nonfat",
            "fat free",
            "low fat",
            "whole milk",
            "gluten free",
            "lactose free",
            "low sodium",
            "no salt",
            "reduced sodium",
        }
    )


DEFAULT_CONFIG = MatchConfig()

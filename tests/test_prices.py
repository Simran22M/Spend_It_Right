"""Tests for planner/prices.py simulated INR pricing."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from planner.prices import (
    DEFAULT_MIN_PRICE_INR,
    PRICES_COLUMNS,
    CreatorStats,
    estimate_prices,
    save_prices,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _base_posts() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "creator_id": "creator_001",
                "post_id": "p1",
                "published_at": "2026-10-01T10:00:00Z",
                "views": 100_000,
                "likes": 5_000,
                "comments": 200,
                "followers": 400_000,
            },
            {
                "creator_id": "creator_001",
                "post_id": "p2",
                "published_at": "2026-10-15T10:00:00Z",
                "views": 120_000,
                "likes": 6_000,
                "comments": 240,
                "followers": 200_000,
            },
            {
                "creator_id": "creator_002",
                "post_id": "p3",
                "published_at": "2026-10-05T12:00:00Z",
                "views": 40_000,
                "likes": 2_000,
                "comments": 80,
                "followers": 50_000,
            },
            {
                "creator_id": "creator_003",
                "post_id": "p4",
                "published_at": "2026-10-10T09:00:00Z",
                "views": 8_000,
                "likes": 400,
                "comments": 15,
                "followers": 6_000,
            },
        ]
    )


def test_default_min_price_is_5000() -> None:
    assert DEFAULT_MIN_PRICE_INR == 5_000.0


def test_schema_and_simulated_flag(tmp_path: Path) -> None:
    prices = estimate_prices(_base_posts(), as_of="2026-11-01")
    assert list(prices.columns) == PRICES_COLUMNS
    assert len(prices) == 3
    assert (prices["price_inr"] >= 5_000).all()
    assert prices["simulated"].tolist() == [True, True, True]

    out_path = save_prices(prices, tmp_path / "prices.csv")
    with open(out_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert list(rows[0].keys()) == PRICES_COLUMNS
    assert all(r["simulated"] == "true" for r in rows)
    assert all(float(r["price_inr"]) >= 5_000 for r in rows)


def test_fixed_seed_reproducibility_and_order_independence() -> None:
    posts = _base_posts()
    p1 = estimate_prices(posts, as_of="2026-11-01", seed=42)
    p2 = estimate_prices(posts.sample(frac=1.0, random_state=7), as_of="2026-11-01", seed=42)
    pd.testing.assert_frame_equal(p1, p2)

    subset = posts[posts["creator_id"] == "creator_001"]
    p_sub = estimate_prices(subset, as_of="2026-11-01", seed=42)
    expected_row = p1[p1["creator_id"] == "creator_001"].reset_index(drop=True)
    pd.testing.assert_frame_equal(p_sub, expected_row)


def test_no_leakage_from_posts_at_or_after_as_of() -> None:
    posts = _base_posts()
    baseline = estimate_prices(posts, as_of="2026-11-01", seed=42)

    future_posts = pd.DataFrame(
        [
            {
                "creator_id": "creator_001",
                "post_id": "p_at_cutoff",
                "published_at": "2026-11-01T00:00:00Z",
                "views": 99_000_000,
                "likes": 5_000_000,
                "comments": 200_000,
                "followers": 10_000_000,
            },
            {
                "creator_id": "creator_002",
                "post_id": "p_after_cutoff",
                "published_at": "2026-11-10T10:00:00Z",
                "views": 50_000_000,
                "likes": 2_000_000,
                "comments": 100_000,
                "followers": 5_000_000,
            },
            {
                "creator_id": "creator_999",
                "post_id": "p_future_creator",
                "published_at": "2026-11-05T10:00:00Z",
                "views": 1_000_000,
                "likes": 50_000,
                "comments": 1_000,
                "followers": 500_000,
            },
        ]
    )

    with_future = estimate_prices(
        pd.concat([posts, future_posts], ignore_index=True),
        as_of="2026-11-01",
        seed=42,
    )
    pd.testing.assert_frame_equal(baseline, with_future)


def test_builtin_formulas_behave_distinctly() -> None:
    posts = pd.DataFrame(
        [
            {
                "creator_id": "high_followers_low_views",
                "post_id": "p1",
                "published_at": "2026-10-01T10:00:00Z",
                "views": 20_000,
                "likes": 500,
                "comments": 20,
                "followers": 400_000,
            },
            {
                "creator_id": "low_followers_high_views",
                "post_id": "p2",
                "published_at": "2026-10-01T10:00:00Z",
                "views": 200_000,
                "likes": 15_000,
                "comments": 800,
                "followers": 40_000,
            },
        ]
    )

    by_followers = estimate_prices(posts, as_of="2026-11-01", formula="followers").set_index(
        "creator_id"
    )["price_inr"]
    by_cpm = estimate_prices(posts, as_of="2026-11-01", formula="cpm").set_index(
        "creator_id"
    )["price_inr"]
    by_blended = estimate_prices(posts, as_of="2026-11-01", formula="blended").set_index(
        "creator_id"
    )["price_inr"]

    assert by_followers["high_followers_low_views"] > by_followers["low_followers_high_views"]
    assert by_cpm["low_followers_high_views"] > by_cpm["high_followers_low_views"]
    assert not by_blended.equals(by_cpm)
    assert not by_blended.equals(by_followers)


def test_missing_followers_uses_cpm_fallback_and_prints_count(
    capsys: pytest.CaptureFixture[str],
) -> None:
    posts = pd.DataFrame(
        [
            {
                "creator_id": "creator_missing_1",
                "post_id": "p1",
                "published_at": "2026-10-01T10:00:00Z",
                "views": 100_000,
                "likes": 5_000,
                "comments": 200,
                "followers": np.nan,
            },
            {
                "creator_id": "creator_missing_2",
                "post_id": "p2",
                "published_at": "2026-10-02T10:00:00Z",
                "views": 80_000,
                "likes": 4_000,
                "comments": 150,
                "followers": None,
            },
            {
                "creator_id": "creator_known",
                "post_id": "p3",
                "published_at": "2026-10-03T10:00:00Z",
                "views": 100_000,
                "likes": 5_000,
                "comments": 200,
                "followers": 400_000,
            },
        ]
    )

    blended = estimate_prices(posts, as_of="2026-11-01", formula="blended", seed=42)
    captured = capsys.readouterr()
    assert "2 creator(s)" in captured.out
    assert "cpm" in captured.out.lower()

    cpm = estimate_prices(posts, as_of="2026-11-01", formula="cpm", seed=42)
    blended_map = blended.set_index("creator_id")["price_inr"]
    cpm_map = cpm.set_index("creator_id")["price_inr"]

    # Missing-follower creators match exact CPM output (not priced as followers=0)
    assert blended_map["creator_missing_1"] == cpm_map["creator_missing_1"]
    assert blended_map["creator_missing_2"] == cpm_map["creator_missing_2"]
    assert blended_map["creator_missing_1"] > 50_000
    # Creator with known followers still uses blended formula
    assert blended_map["creator_known"] != cpm_map["creator_known"]
    assert blended["simulated"].all()

    # Also verify followers formula falls back to CPM and prints the count
    followers_prices = estimate_prices(posts, as_of="2026-11-01", formula="followers", seed=42)
    captured_f = capsys.readouterr()
    assert "2 creator(s)" in captured_f.out
    f_map = followers_prices.set_index("creator_id")["price_inr"]
    assert f_map["creator_missing_1"] == cpm_map["creator_missing_1"]
    assert f_map["creator_missing_2"] == cpm_map["creator_missing_2"]


def test_custom_formula_and_invalid_formula() -> None:
    def flat_engagement_formula(stats: CreatorStats, rng: np.random.Generator) -> float:
        del rng
        return 10_000.0 + stats.recent_avg_views * 0.25

    prices = estimate_prices(_base_posts(), as_of="2026-11-01", formula=flat_engagement_formula)
    assert prices["simulated"].all()
    c1 = prices.loc[prices["creator_id"] == "creator_001", "price_inr"].iloc[0]
    assert c1 == 38_000.0  # 10,000 + 0.25 * 110,000 = 37,500 -> rounds to 38,000

    with pytest.raises(ValueError, match="Unknown formula"):
        estimate_prices(_base_posts(), as_of="2026-11-01", formula="does_not_exist")


def test_empty_before_as_of_and_min_price_differentiates_small_creators() -> None:
    empty = estimate_prices(_base_posts(), as_of="2026-09-01")
    assert empty.empty
    assert list(empty.columns) == PRICES_COLUMNS

    small_posts = pd.DataFrame(
        [
            {
                "creator_id": "tiny_a",
                "post_id": "a1",
                "published_at": "2026-10-01T00:00:00Z",
                "views": 10_000,
                "followers": 10_000,
            },
            {
                "creator_id": "tiny_b",
                "post_id": "b1",
                "published_at": "2026-10-01T00:00:00Z",
                "views": 18_000,
                "followers": 12_000,
            },
        ]
    )
    small_prices = estimate_prices(small_posts, as_of="2026-11-01", formula="blended")
    assert (small_prices["price_inr"] >= 5_000).all()
    assert small_prices["price_inr"].nunique() == 2


def test_works_with_shared_fake_samples() -> None:
    sample_path = REPO_ROOT / "shared" / "samples" / "posts.csv"
    posts = pd.read_csv(sample_path)
    prices = estimate_prices(posts, as_of="2026-11-01")
    assert list(prices.columns) == PRICES_COLUMNS
    assert len(prices) == 5
    assert (prices["price_inr"] >= 5_000).all()
    assert prices["simulated"].all()

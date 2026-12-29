"""Unit tests for model/plan_test.py."""

from __future__ import annotations

import pandas as pd

from model.plan_test import build_most_followed_plan, score_plan_realized_views


def test_build_most_followed_plan_respects_budget_prices_and_limits() -> None:
    past = pd.DataFrame(
        [
            {"creator_id": "c_big", "post_id": "p1", "published_at": pd.Timestamp("2018-08-01T00:00:00Z"), "followers": 500_000},
            {"creator_id": "c_mid", "post_id": "p2", "published_at": pd.Timestamp("2018-08-01T00:00:00Z"), "followers": 200_000},
            {"creator_id": "c_small", "post_id": "p3", "published_at": pd.Timestamp("2018-08-01T00:00:00Z"), "followers": 50_000},
            {"creator_id": "c_missing", "post_id": "p4", "published_at": pd.Timestamp("2018-08-01T00:00:00Z"), "followers": float("nan")},
        ]
    )
    prices = pd.DataFrame(
        [
            {"creator_id": "c_big", "price_inr": 20_000.0, "simulated": True},
            {"creator_id": "c_mid", "price_inr": 15_000.0, "simulated": True},
            {"creator_id": "c_small", "price_inr": 10_000.0, "simulated": True},
            {"creator_id": "c_missing", "price_inr": 5_000.0, "simulated": True},
        ]
    )
    # Budget 100k, cap 30% = 30k per creator -> c_big can get only 1 post (20k <= 30k, 40k > 30k)
    # c_mid gets 2 posts (30k <= 30k), c_small gets 2 posts (20k <= 30k), c_missing skipped (NaN followers).
    plan = build_most_followed_plan(
        past, prices, budget=100_000.0, max_posts_per_creator=2, max_creator_share=0.30
    )
    booked = {i["creator_id"]: i["posts"] for i in plan["items"]}
    assert booked == {"c_big": 1, "c_mid": 2, "c_small": 2}
    assert plan["total_spend"] == 70_000.0


def test_score_plan_realized_views_counts_non_posters_as_zero() -> None:
    items = [
        {"creator_id": "c1", "posts": 2},  # posts 3 times -> takes first 2 chronologically
        {"creator_id": "c2", "posts": 2},  # posts 1 time -> 1 slot counts as 0
        {"creator_id": "c3", "posts": 1},  # posts 0 times -> counted in creators_no_post, 0 views
    ]
    future = pd.DataFrame(
        [
            {"creator_id": "c1", "post_id": "p2", "published_at": pd.Timestamp("2018-10-05T00:00:00Z"), "views": 200},
            {"creator_id": "c1", "post_id": "p1", "published_at": pd.Timestamp("2018-10-02T00:00:00Z"), "views": 100},
            {"creator_id": "c1", "post_id": "p3", "published_at": pd.Timestamp("2018-10-10T00:00:00Z"), "views": 9999},
            {"creator_id": "c2", "post_id": "p4", "published_at": pd.Timestamp("2018-10-03T00:00:00Z"), "views": 500},
        ]
    )
    res = score_plan_realized_views(items, future)
    assert res["creators_booked"] == 3
    assert res["posts_booked"] == 5
    assert res["posts_observed"] == 3
    assert res["creators_no_post"] == 1
    assert res["missing_booked_posts"] == 2
    assert res["realized_total_views"] == 800.0

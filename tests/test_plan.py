"""Tests for planner/plan.py PuLP campaign planner."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from planner.plan import make_plan, save_plan

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLES_DIR = REPO_ROOT / "shared" / "samples"

PLAN_KEYS = {
    "budget",
    "as_of",
    "items",
    "total_spend",
    "total_range",
    "left_out",
    "could_be_wrong_if",
}
ITEM_KEYS = {"creator_id", "posts", "spend", "low", "expected", "high", "reason", "risk"}


def _load_samples() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    return (
        pd.read_csv(SAMPLES_DIR / "predictions.csv"),
        pd.read_csv(SAMPLES_DIR / "trends.csv"),
        pd.read_csv(SAMPLES_DIR / "audit.csv"),
        pd.read_csv(SAMPLES_DIR / "prices.csv"),
    )


def _assert_valid_plan(plan: dict, budget: float) -> None:
    assert set(plan.keys()) == PLAN_KEYS
    assert plan["budget"] == budget
    assert plan["as_of"] == "2026-11-01"
    assert plan["total_spend"] == sum(item["spend"] for item in plan["items"])
    assert plan["total_spend"] <= budget

    tr = plan["total_range"]
    assert set(tr.keys()) == {"low", "expected", "high"}
    assert 0 <= tr["low"] <= tr["expected"] <= tr["high"]

    for item in plan["items"]:
        assert set(item.keys()) == ITEM_KEYS
        assert item["posts"] in {1, 2}
        assert item["spend"] <= 0.30 * budget + 1e-6
        assert 0 <= item["low"] <= item["expected"] <= item["high"]
        assert item["reason"]
        assert item["risk"] in {"low", "medium", "high"}


@pytest.mark.parametrize("budget", [1_000_000, 600_000])
def test_fake_samples_plan_budgets_1000000_and_600000(budget: int) -> None:
    preds, trends, audit, prices = _load_samples()
    goal = "We are launching a sunscreen for college students."
    plan = make_plan(budget, goal, preds, trends, audit, prices)
    _assert_valid_plan(plan, budget)

    booked_ids = {item["creator_id"] for item in plan["items"]}
    left_out_ids = {entry["creator_id"] for entry in plan["left_out"]}
    assert "creator_003" not in booked_ids
    assert "creator_003" in left_out_ids
    assert booked_ids.isdisjoint(left_out_ids)
    assert booked_ids | left_out_ids == set(preds["creator_id"])

    if budget == 1_000_000:
        # creator_005 (check status, price=100k) fits within 10% cap = 100k
        c5 = next(i for i in plan["items"] if i["creator_id"] == "creator_005")
        assert c5["posts"] == 1
        assert c5["spend"] == 100_000
        assert c5["spend"] <= 0.10 * budget
    else:
        # At 600k, 10% cap is 60k < 100k, so creator_005 must be left out
        assert "creator_005" not in booked_ids
        c5_out = next(e for e in plan["left_out"] if e["creator_id"] == "creator_005")
        assert "10%" in c5_out["reason"]

    # Simulated total_range must be strictly tighter than naive sum of lows/highs
    if sum(i["posts"] for i in plan["items"]) > 1:
        naive_low = sum(i["low"] for i in plan["items"])
        naive_high = sum(i["high"] for i in plan["items"])
        assert plan["total_range"]["low"] > naive_low
        assert plan["total_range"]["high"] < naive_high

    # Assumptions explicitly mention independence and simulated prices
    joined_notes = " ".join(plan["could_be_wrong_if"]).lower()
    assert "independent" in joined_notes
    assert "simulated" in joined_notes


def test_check_creator_capped_even_when_topic_not_rising() -> None:
    preds, trends, audit, prices = _load_samples()
    # Set creator_005's topic trend to falling (NOT rising)
    trends_non_rising = trends.copy()
    trends_non_rising.loc[
        trends_non_rising["topic"] == "college_lifestyle", ["direction", "growth"]
    ] = ["falling", -0.10]

    plan = make_plan(1_000_000, "sunscreen for college students", preds, trends_non_rising, audit, prices)
    _assert_valid_plan(plan, 1_000_000)

    c5 = next(i for i in plan["items"] if i["creator_id"] == "creator_005")
    assert c5["posts"] == 1
    assert c5["spend"] == 100_000  # 10% of 1,000,000
    assert c5["risk"] == "high"
    assert "worth checking" in c5["reason"].lower()

    # Also check with flat/unsure trend
    trends_unsure = trends.copy()
    trends_unsure.loc[
        trends_unsure["topic"] == "college_lifestyle", ["direction", "growth"]
    ] = ["unsure", None]
    plan_unsure = make_plan(1_000_000, "sunscreen for college students", preds, trends_unsure, audit, prices)
    c5_unsure = next(i for i in plan_unsure["items"] if i["creator_id"] == "creator_005")
    assert c5_unsure["posts"] == 1
    assert c5_unsure["spend"] <= 100_000


def test_total_range_uses_same_simulation_percentiles_without_clamping() -> None:
    # Heavily right-skewed single creator: p10=90k, p50=100k, p90=400k.
    # For 1 post, split-normal percentiles match p10/p50/p90 closely and come from the same draws.
    preds = pd.DataFrame(
        [
            {
                "creator_id": "skew_a",
                "topic": "skincare",
                "p10_views": 90_000,
                "p50_views": 100_000,
                "p90_views": 400_000,
                "recent_avg_views": 120_000,
                "n_past_posts": 25,
            },
            {
                "creator_id": "skew_b",
                "topic": "skincare",
                "p10_views": 90_000,
                "p50_views": 100_000,
                "p90_views": 400_000,
                "recent_avg_views": 120_000,
                "n_past_posts": 25,
            },
        ]
    )
    trends = pd.DataFrame(
        [
            {
                "topic": "skincare",
                "direction": "flat",
                "growth": 0.0,
                "evidence": "FAKE",
                "as_of": "2026-11-01",
            }
        ]
    )
    audit = pd.DataFrame(
        [
            {"creator_id": "skew_a", "status": "ok", "reasons": "ok", "brand_tags": "skincare"},
            {"creator_id": "skew_b", "status": "ok", "reasons": "ok", "brand_tags": "skincare"},
        ]
    )
    prices = pd.DataFrame(
        [
            {"creator_id": "skew_a", "price_inr": 100_000, "simulated": True},
            {"creator_id": "skew_b", "price_inr": 100_000, "simulated": True},
        ]
    )

    plan = make_plan(
        1_000_000, "skincare", preds, trends, audit, prices, risk_penalty=0.0, n_simulations=20_000, seed=42
    )
    sum_item_expected = sum(i["expected"] for i in plan["items"])
    # For right-skewed sums of independent posts, simulated 50th percentile > sum of individual medians
    assert plan["total_range"]["expected"] > sum_item_expected
    assert plan["total_range"]["low"] <= plan["total_range"]["expected"] <= plan["total_range"]["high"]


def test_as_of_comes_from_trends_and_errors_when_missing() -> None:
    preds, trends, audit, prices = _load_samples()
    trends_empty_date = trends.copy()
    trends_empty_date["as_of"] = ""

    with pytest.raises(ValueError, match="as_of"):
        make_plan(1_000_000, "sunscreen", preds, trends_empty_date, audit, prices)

    plan = make_plan(1_000_000, "sunscreen", preds, trends, audit, prices)
    assert plan["as_of"] == "2026-11-01"


def test_changing_predictions_changes_plan() -> None:
    preds, trends, audit, prices = _load_samples()
    base = make_plan(600_000, "sunscreen", preds, trends, audit, prices)

    boosted = preds.copy()
    boosted.loc[boosted["creator_id"] == "creator_002", ["p10_views", "p50_views", "p90_views"]] = [
        400_000,
        500_000,
        600_000,
    ]
    changed = make_plan(600_000, "sunscreen", boosted, trends, audit, prices)
    assert changed["total_range"]["expected"] > base["total_range"]["expected"]


def test_reproducible_dict_goal_avoid_and_save_plan(tmp_path: Path) -> None:
    preds, trends, audit, prices = _load_samples()
    goal = {
        "topics": ["sunscreen", "skincare"],
        "audience": "college students",
        "avoid_tags": ["budget_friendly"],
    }
    p1 = make_plan(1_000_000, goal, preds, trends, audit, prices, seed=42)
    p2 = make_plan(1_000_000, goal, preds, trends, audit, prices, seed=42)
    assert p1 == p2

    # creator_004 has brand_tag budget_friendly -> avoided
    booked_ids = {i["creator_id"] for i in p1["items"]}
    assert "creator_004" not in booked_ids

    out = save_plan(p1, tmp_path / "plan.json")
    loaded = json.loads(out.read_text(encoding="utf-8"))
    assert loaded == p1


def test_zero_budget_returns_empty_plan() -> None:
    preds, trends, audit, prices = _load_samples()
    plan = make_plan(0, "sunscreen", preds, trends, audit, prices)
    _assert_valid_plan(plan, 0)
    assert plan["items"] == []
    assert plan["total_spend"] == 0
    assert plan["total_range"] == {"low": 0, "expected": 0, "high": 0}

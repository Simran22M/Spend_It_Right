"""Tests for planner/plan.py PuLP campaign planner and disagreement rules."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from planner.plan import (
    DEFAULT_RISK_PENALTY,
    DEFAULT_WIDE_RANGE_MAX_SHARE,
    DEFAULT_WIDE_RANGE_THRESHOLD,
    DISAGREEMENT_RULES,
    make_plan,
    save_plan,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLES_DIR = REPO_ROOT / "shared" / "samples"

PLAN_KEYS = {
    "budget",
    "as_of",
    "items",
    "total_spend",
    "total_range",
    "left_out",
    "given_up",
    "disagreements",
    "could_be_wrong_if",
}
ITEM_KEYS = {
    "creator_id",
    "posts",
    "spend",
    "low",
    "expected",
    "high",
    "reason",
    "risk",
    "could_be_wrong_if",
}


def _load_samples() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    return (
        pd.read_csv(SAMPLES_DIR / "predictions.csv"),
        pd.read_csv(SAMPLES_DIR / "trends.csv"),
        pd.read_csv(SAMPLES_DIR / "audit.csv"),
        pd.read_csv(SAMPLES_DIR / "prices.csv"),
    )


def _sunscreen_goal() -> dict:
    return {
        "topics": ["sunscreen", "skincare"],
        "audience": "college students",
        "creator_types": ["skincare_tutorials", "college_lifestyle"],
        "avoid": ["supplements"],
    }


def _assert_valid_plan(plan: dict, budget: float, *, expect_empty: bool = False) -> None:
    expected_keys = PLAN_KEYS | ({"unbookable_reason"} if expect_empty else set())
    assert set(plan.keys()) == expected_keys
    assert plan["budget"] == budget
    assert plan["as_of"] == "2026-11-01"
    assert plan["total_spend"] == sum(item["spend"] for item in plan["items"])
    assert plan["total_spend"] <= budget
    assert isinstance(plan["given_up"], list)
    assert isinstance(plan["disagreements"], list)
    assert isinstance(plan["could_be_wrong_if"], list)
    assert plan["could_be_wrong_if"]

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
        assert isinstance(item["could_be_wrong_if"], list)
        assert item["could_be_wrong_if"]


def test_disagreement_rules_and_defaults_exposed() -> None:
    assert DEFAULT_RISK_PENALTY == 0.10
    assert DEFAULT_WIDE_RANGE_THRESHOLD == 8.0
    assert DEFAULT_WIDE_RANGE_MAX_SHARE == 0.20
    assert len(DISAGREEMENT_RULES) == 4


@pytest.mark.parametrize("budget", [1_000_000, 600_000])
def test_fake_samples_plan_budgets_1000000_and_600000(budget: int) -> None:
    preds, trends, audit, prices = _load_samples()
    # FAKE sample creator_002 has relative width 1.06; pass 1.0 explicitly to exercise the cap rule.
    plan = make_plan(
        budget, _sunscreen_goal(), preds, trends, audit, prices, wide_range_threshold=1.0
    )
    _assert_valid_plan(plan, budget)

    booked_ids = {item["creator_id"] for item in plan["items"]}
    left_out_ids = {entry["creator_id"] for entry in plan["left_out"]}
    assert "creator_003" not in booked_ids
    assert "creator_003" in left_out_ids
    assert booked_ids.isdisjoint(left_out_ids)
    assert booked_ids | left_out_ids == set(preds["creator_id"])

    assert plan["disagreements"]
    assert plan["given_up"]

    if budget == 1_000_000:
        # creator_002 has wide range (270k - 90k) / 170k = 1.06 >= 1.0 -> capped at 1 post & 20%
        c2 = next(i for i in plan["items"] if i["creator_id"] == "creator_002")
        assert c2["posts"] == 1
        assert c2["spend"] <= 0.20 * budget + 1e-6
        assert "wide" in c2["reason"].lower()

        # creator_005 (check + rising college_lifestyle, price=100k) fits within 10% cap = 100k
        c5 = next(i for i in plan["items"] if i["creator_id"] == "creator_005")
        assert c5["posts"] == 1
        assert c5["spend"] == 100_000
        assert "verify:" in c5["reason"].lower()
        assert any(
            "creator_005" in d and "rising" in d and "verify:" in d.lower()
            for d in plan["disagreements"]
        )
    else:
        # At 600k, wide-range 20% cap is 120k < 150k, so creator_002 is left out
        assert "creator_002" not in booked_ids
        c2_out = next(e for e in plan["left_out"] if e["creator_id"] == "creator_002")
        assert "20%" in c2_out["reason"]

        # At 600k, check 10% cap is 60k < 100k, so creator_005 is left out
        assert "creator_005" not in booked_ids
        c5_out = next(e for e in plan["left_out"] if e["creator_id"] == "creator_005")
        assert "10%" in c5_out["reason"]

    if sum(i["posts"] for i in plan["items"]) > 1:
        naive_low = sum(i["low"] for i in plan["items"])
        naive_high = sum(i["high"] for i in plan["items"])
        assert plan["total_range"]["low"] > naive_low
        assert plan["total_range"]["high"] < naive_high

    joined_notes = " ".join(plan["could_be_wrong_if"]).lower()
    assert "optimistic estimate" in joined_notes
    assert "may fall below it" in joined_notes
    assert "independent" in joined_notes
    assert "simulated" in joined_notes


def test_wide_range_threshold_and_share_are_configurable() -> None:
    preds, trends, audit, prices = _load_samples()
    # Default threshold (8.0) caps a creator with relative width >= 8.0, not one below 8.0
    preds_wide = preds.copy()
    preds_wide.loc[preds_wide["creator_id"] == "creator_002", ["p10_views", "p50_views", "p90_views"]] = [
        10_000,
        100_000,
        910_000,
    ]  # relative width = 9.0 >= 8.0
    preds_wide.loc[preds_wide["creator_id"] == "creator_004", ["p10_views", "p50_views", "p90_views"]] = [
        50_000,
        120_000,
        500_000,
    ]  # relative width = 3.75 < 8.0
    default_plan = make_plan(1_000_000, _sunscreen_goal(), preds_wide, trends, audit, prices)
    c2_def = next(i for i in default_plan["items"] if i["creator_id"] == "creator_002")
    assert c2_def["posts"] == 1
    assert c2_def["spend"] <= 0.20 * 1_000_000 + 1e-6
    assert "wide" in c2_def["reason"].lower()
    c4_def = next(i for i in default_plan["items"] if i["creator_id"] == "creator_004")
    assert c4_def["posts"] == 2
    assert "wide" not in c4_def["reason"].lower()

    # Relax threshold above creator_002's relative width (1.06) and raise share to 30%
    relaxed = make_plan(
        1_000_000,
        _sunscreen_goal(),
        preds,
        trends,
        audit,
        prices,
        wide_range_threshold=1.5,
        wide_range_max_share=0.30,
    )
    c2_relaxed = next(i for i in relaxed["items"] if i["creator_id"] == "creator_002")
    assert c2_relaxed["posts"] == 2
    assert c2_relaxed["spend"] == 300_000

    # Stricter 12% share drops creator_002 (price 150k > 120k)
    strict = make_plan(
        1_000_000,
        _sunscreen_goal(),
        preds,
        trends,
        audit,
        prices,
        wide_range_threshold=1.0,
        wide_range_max_share=0.12,
    )
    assert all(i["creator_id"] != "creator_002" for i in strict["items"])
    c2_out = next(e for e in strict["left_out"] if e["creator_id"] == "creator_002")
    assert "12%" in c2_out["reason"]


def test_good_numbers_but_poor_brand_fit_is_left_out() -> None:
    preds, trends, audit, prices = _load_samples()
    # Change creator_003 from excluded to ok with huge predicted views, still fitness/supplements
    preds_big = preds.copy()
    preds_big.loc[preds_big["creator_id"] == "creator_003", ["p10_views", "p50_views", "p90_views"]] = [
        400_000,
        500_000,
        600_000,
    ]
    audit_ok = audit.copy()
    audit_ok.loc[audit_ok["creator_id"] == "creator_003", ["status", "reasons"]] = [
        "ok",
        "Healthy ratios",
    ]
    # Test pure poor brand fit (no avoid tags specified, just topic mismatch)
    goal_no_avoid = {"topics": ["sunscreen", "skincare"], "audience": "college students"}
    plan = make_plan(1_000_000, goal_no_avoid, preds_big, trends, audit_ok, prices)
    assert all(i["creator_id"] != "creator_003" for i in plan["items"])
    c3_out = next(e for e in plan["left_out"] if e["creator_id"] == "creator_003")
    assert "poor brand fit" in c3_out["reason"].lower()
    assert any("creator_003" in d and "poor brand fit" in d.lower() for d in plan["disagreements"])
    assert any("creator_003" in g for g in plan["given_up"])


def test_check_creator_capped_even_when_topic_not_rising() -> None:
    preds, trends, audit, prices = _load_samples()
    trends_non_rising = trends.copy()
    trends_non_rising.loc[
        trends_non_rising["topic"] == "college_lifestyle", ["direction", "growth"]
    ] = ["falling", -0.10]

    plan = make_plan(1_000_000, _sunscreen_goal(), preds, trends_non_rising, audit, prices)
    _assert_valid_plan(plan, 1_000_000)

    c5 = next(i for i in plan["items"] if i["creator_id"] == "creator_005")
    assert c5["posts"] == 1
    assert c5["spend"] == 100_000
    assert c5["risk"] == "high"
    assert "worth checking" in c5["reason"].lower()
    assert any("verify" in note.lower() for note in c5["could_be_wrong_if"])


def test_total_range_uses_same_simulation_percentiles_without_clamping() -> None:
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
        1_000_000,
        "skincare",
        preds,
        trends,
        audit,
        prices,
        risk_penalty=0.0,
        wide_range_threshold=5.0,
        n_simulations=20_000,
        seed=42,
    )
    sum_item_expected = sum(i["expected"] for i in plan["items"])
    assert plan["total_range"]["expected"] > sum_item_expected
    assert plan["total_range"]["low"] <= plan["total_range"]["expected"] <= plan["total_range"]["high"]


def test_as_of_comes_from_trends_and_errors_when_missing() -> None:
    preds, trends, audit, prices = _load_samples()
    trends_empty_date = trends.copy()
    trends_empty_date["as_of"] = ""

    with pytest.raises(ValueError, match="as_of"):
        make_plan(1_000_000, _sunscreen_goal(), preds, trends_empty_date, audit, prices)

    plan = make_plan(1_000_000, _sunscreen_goal(), preds, trends, audit, prices)
    assert plan["as_of"] == "2026-11-01"


def test_changing_predictions_changes_plan() -> None:
    preds, trends, audit, prices = _load_samples()
    base = make_plan(600_000, _sunscreen_goal(), preds, trends, audit, prices)

    boosted = preds.copy()
    boosted.loc[boosted["creator_id"] == "creator_002", ["p10_views", "p50_views", "p90_views"]] = [
        400_000,
        500_000,
        600_000,
    ]
    changed = make_plan(600_000, _sunscreen_goal(), boosted, trends, audit, prices)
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

    booked_ids = {i["creator_id"] for i in p1["items"]}
    assert "creator_004" not in booked_ids

    out = save_plan(p1, tmp_path / "plan.json")
    loaded = json.loads(out.read_text(encoding="utf-8"))
    assert loaded == p1


def test_nothing_can_be_booked_explains_why() -> None:
    preds, trends, audit, prices = _load_samples()
    # Tiny budget: no creator fits under per-creator cap
    tiny = make_plan(100_000, _sunscreen_goal(), preds, trends, audit, prices)
    _assert_valid_plan(tiny, 100_000, expect_empty=True)
    assert tiny["items"] == []
    assert tiny["total_spend"] == 0
    assert tiny["total_range"] == {"low": 0, "expected": 0, "high": 0}
    assert "No creators could be booked" in tiny["unbookable_reason"]
    assert "No creators could be booked" in tiny["could_be_wrong_if"][0]
    assert "No creators could be booked" in tiny["given_up"][-1]

    # Zero budget
    zero = make_plan(0, _sunscreen_goal(), preds, trends, audit, prices)
    _assert_valid_plan(zero, 0, expect_empty=True)
    assert "INR 0" in zero["unbookable_reason"]

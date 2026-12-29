"""Tests for planner/followup.py handle_message(message, state)."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from planner.followup import RISK_MODES, handle_message
from planner.plan import make_plan

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLES_DIR = REPO_ROOT / "shared" / "samples"


def _initial_state(budget: int = 1_000_000) -> dict:
    preds = pd.read_csv(SAMPLES_DIR / "predictions.csv")
    trends = pd.read_csv(SAMPLES_DIR / "trends.csv")
    audit = pd.read_csv(SAMPLES_DIR / "audit.csv")
    prices = pd.read_csv(SAMPLES_DIR / "prices.csv")
    goal = {
        "topics": ["sunscreen", "skincare"],
        "audience": "college students",
        "creator_types": ["skincare_tutorials", "college_lifestyle"],
        "avoid": ["supplements"],
    }
    plan = make_plan(budget, goal, preds, trends, audit, prices)
    return {
        "budget": budget,
        "goal": goal,
        "predictions": preds,
        "trends": trends,
        "audit": audit,
        "prices": prices,
        "plan": plan,
    }


def test_why_not_cases() -> None:
    state = _initial_state(1_000_000)

    r_excl = handle_message("Why not creator_003?", state)
    assert r_excl["action"] == "why_not"
    assert r_excl["changes"] is None
    assert "creator_003" in r_excl["reply"]
    assert "exclude" in r_excl["reply"].lower()

    r_booked = handle_message("Why not creator_001?", state)
    assert "already in the plan" in r_booked["reply"].lower()

    r_unknown = handle_message("Why not creator_999?", state)
    assert "unknown creator id" in r_unknown["reply"].lower()

    state_6l = _initial_state(600_000)
    r_cap = handle_message("Why wasn't creator_005 picked?", state_6l)
    assert "10%" in r_cap["reply"]


def test_cut_budget_to_6_lakh_reruns_planner_and_reports_diff() -> None:
    state = _initial_state(1_000_000)
    res = handle_message("Cut the budget to 6,00,000", state)

    assert res["action"] == "set_budget"
    assert res["state"]["budget"] == 600_000
    assert res["plan"]["budget"] == 600_000
    assert res["plan"]["total_spend"] <= 600_000
    assert res["changes"]["unchanged"] is False
    assert res["changes"]["removed"]
    assert res["changes"]["total_spend_after"] < res["changes"]["total_spend_before"]
    assert "What changed:" in res["reply"]
    # Original state was not mutated
    assert state["budget"] == 1_000_000


def test_exclude_and_reinclude_non_audit_excluded_creator() -> None:
    state = _initial_state(1_000_000)

    excluded = handle_message("Exclude creator_001", state)
    assert excluded["action"] == "exclude_creator"
    assert all(i["creator_id"] != "creator_001" for i in excluded["plan"]["items"])
    assert any(r["creator_id"] == "creator_001" for r in excluded["changes"]["removed"])

    # Manual exclusion can be restored directly without audit-override warning
    restored = handle_message("Include creator_001", excluded["state"])
    assert restored["action"] == "include_creator"
    assert any(i["creator_id"] == "creator_001" for i in restored["plan"]["items"])
    assert any(a["creator_id"] == "creator_001" for a in restored["changes"]["added"])


def test_audit_excluded_creator_003_warning_confirm_and_still_not_booked() -> None:
    state = _initial_state(1_000_000)

    # First request: must warn and NOT override or change the plan
    warn_res = handle_message("Add back creator_003", state)
    assert warn_res["action"] == "include_creator_warning"
    assert warn_res["warning"] is not None
    assert "WARNING" in warn_res["warning"]
    assert "creator_003" in warn_res["warning"]
    assert warn_res["changes"] is None
    assert warn_res["state"]["pending_confirmation"] is not None
    assert "creator_003" not in warn_res["state"]["allowed_excluded_creators"]
    assert all(i["creator_id"] != "creator_003" for i in warn_res["plan"]["items"])

    # Second request: confirm right after warning overrides to check cap and explains why still not booked
    confirm_res = handle_message("confirm", warn_res["state"])
    assert confirm_res["action"] == "include_creator"
    assert "creator_003" in confirm_res["state"]["allowed_excluded_creators"]
    assert confirm_res["state"]["pending_confirmation"] is None
    assert confirm_res["warning"] is not None
    assert "still not booked" in confirm_res["reply"].lower()
    # Exact reason from left_out is included (poor brand fit for sunscreen/skincare goal)
    c3_left = next(e for e in confirm_res["plan"]["left_out"] if e["creator_id"] == "creator_003")
    assert c3_left["reason"] in confirm_res["reply"]
    assert "nothing changed" in confirm_res["reply"].lower()
    assert confirm_res["changes"]["unchanged"] is True


def test_confirm_only_counts_immediately_after_warning() -> None:
    state = _initial_state(1_000_000)
    warn_res = handle_message("Include creator_003", state)
    assert warn_res["state"]["pending_confirmation"] is not None

    # Sending another message clears pending_confirmation
    other = handle_message("Why not creator_001?", warn_res["state"])
    assert other["state"]["pending_confirmation"] is None

    # A stale "confirm" afterwards must NOT trigger override
    stale = handle_message("confirm", other["state"])
    assert stale["action"] == "unknown"
    assert "creator_003" not in stale["state"]["allowed_excluded_creators"]


def test_audit_excluded_creator_can_be_booked_when_affordable_and_on_brand() -> None:
    state = _initial_state(1_000_000)
    # Switch topic to fitness and clear avoid tags, lower creator_003 price below 10% cap (100k)
    state["goal"] = {"topics": ["fitness"], "audience": "gym goers", "avoid": []}
    state["prices"] = state["prices"].copy()
    state["prices"].loc[state["prices"]["creator_id"] == "creator_003", "price_inr"] = 90_000
    state["plan"] = make_plan(
        state["budget"],
        state["goal"],
        state["predictions"],
        state["trends"],
        state["audit"],
        state["prices"],
    )
    warn_res = handle_message("Include creator_003", state)
    assert warn_res["action"] == "include_creator_warning"

    ok_res = handle_message("yes, include creator_003 anyway", warn_res["state"])
    assert ok_res["action"] == "include_creator"
    c3 = next(i for i in ok_res["plan"]["items"] if i["creator_id"] == "creator_003")
    assert c3["posts"] == 1
    assert c3["spend"] == 90_000
    assert c3["risk"] == "high"


def test_change_topic_and_audience() -> None:
    state = _initial_state(1_000_000)

    topic_res = handle_message("Change topic to fitness", state)
    assert topic_res["action"] == "change_topic"
    assert "fitness" in topic_res["state"]["goal"]["topics"]
    assert topic_res["state"]["goal"]["creator_types"] == []
    # Skincare/sunscreen creators dropped once topic changed to fitness
    booked_after_topic = {i["creator_id"] for i in topic_res["plan"]["items"]}
    assert booked_after_topic.isdisjoint({"creator_001", "creator_002", "creator_004"})

    aud_res = handle_message("Change audience to working professionals", topic_res["state"])
    assert aud_res["action"] == "change_audience"
    assert aud_res["state"]["goal"]["audience"] == "working professionals"
    # With fitness + working professionals and creator_003 excluded, nothing can be booked
    assert aud_res["plan"]["items"] == []
    assert "unbookable_reason" in aud_res["plan"]
    assert aud_res["changes"] is not None


def test_prefer_safer_and_bolder() -> None:
    assert RISK_MODES["safer"]["risk_penalty"] == 0.15
    assert RISK_MODES["balanced"]["risk_penalty"] == 0.10
    assert RISK_MODES["bolder"]["risk_penalty"] == 0.05

    state = _initial_state(1_000_000)
    # FAKE sample creator_002 has relative width 1.06; pass 1.0 so the wide-range cap triggers here.
    state["planner_kwargs"] = {"wide_range_threshold": 1.0}
    state["plan"] = make_plan(
        state["budget"],
        state["goal"],
        state["predictions"],
        state["trends"],
        state["audit"],
        state["prices"],
        wide_range_threshold=1.0,
    )

    safer = handle_message("Prefer safer", state)
    assert safer["action"] == "set_risk_mode"
    assert safer["state"]["risk_penalty"] == RISK_MODES["safer"]["risk_penalty"]
    assert safer["state"]["wide_range_max_share"] == RISK_MODES["safer"]["wide_range_max_share"]
    assert "risk_penalty" not in safer["reply"]
    assert "wide_range_max_share" not in safer["reply"]
    # At 15% cap (150k), creator_002 (price 150k) still fits for 1 post -> unchanged plan explained!
    assert "nothing changed" in safer["reply"].lower()

    bolder = handle_message("Prefer bolder", safer["state"])
    assert bolder["action"] == "set_risk_mode"
    assert bolder["state"]["risk_penalty"] == RISK_MODES["bolder"]["risk_penalty"]
    assert bolder["state"]["wide_range_max_share"] == RISK_MODES["bolder"]["wide_range_max_share"]
    assert "risk_penalty" not in bolder["reply"]
    assert "wide_range_max_share" not in bolder["reply"]
    assert "wide-range limit is lifted" in bolder["reply"].lower()
    assert any(
        "wide-range limit is lifted" in note.lower()
        for note in bolder["plan"]["could_be_wrong_if"]
    )
    # At 30% wide-range share and 2 posts, creator_002 can now book 2 posts!
    c2 = next(i for i in bolder["plan"]["items"] if i["creator_id"] == "creator_002")
    assert c2["posts"] == 2
    assert bolder["changes"]["unchanged"] is False


def test_approve_freezes_plan_and_blocks_changes() -> None:
    state = _initial_state(1_000_000)

    approved = handle_message("Approve this plan", state)
    assert approved["action"] == "approve"
    assert approved["state"]["approved"] is True
    assert approved["state"]["approved_plan"] == state["plan"]

    blocked = handle_message("Cut the budget to 6,00,000", approved["state"])
    assert blocked["action"] == "blocked_approved"
    assert blocked["warning"] is not None
    assert blocked["state"]["budget"] == 1_000_000
    assert blocked["plan"] == state["plan"]


def test_unchanged_rerun_says_nothing_changed() -> None:
    state = _initial_state(1_000_000)
    # Excluding creator_003 (already excluded by audit) produces exact same plan
    res = handle_message("Exclude creator_003", state)
    assert res["changes"]["unchanged"] is True
    assert "nothing changed" in res["reply"].lower()


def test_llm_fallback_handles_hinglish_but_never_approves_or_confirms() -> None:
    state = _initial_state(1_000_000)

    hinglish_reply = json.dumps(
        {
            "action": "set_risk_mode",
            "creator_id": None,
            "budget": None,
            "topics": [],
            "audience": None,
            "risk_mode": "bolder",
        }
    )
    with patch("planner.followup.call_llm", return_value=hinglish_reply):
        res = handle_message("thoda himmat se khelo yaar, zyada views chahiye", state)
    assert res["used_llm"] is True
    assert res["action"] == "set_risk_mode"
    assert res["state"]["risk_mode"] == "bolder"

    # LLM must NEVER trigger approve
    evil_approve = json.dumps({"action": "approve"})
    with patch("planner.followup.call_llm", return_value=evil_approve):
        blocked = handle_message("theek lag raha hai", state)
    assert blocked["action"] == "unknown"
    assert blocked["state"]["approved"] is False

    # LLM must NEVER confirm an override
    warn_state = handle_message("Include creator_003", state)["state"]
    evil_confirm = json.dumps({"action": "confirm"})
    with patch("planner.followup.call_llm", return_value=evil_confirm):
        blocked_confirm = handle_message("kar do bhai", warn_state)
    assert blocked_confirm["action"] == "unknown"
    assert "creator_003" not in blocked_confirm["state"]["allowed_excluded_creators"]
    assert blocked_confirm["state"]["pending_confirmation"] is None

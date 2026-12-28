"""Tests for planner/llm.py goal parsing (all LLM calls mocked)."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest

from planner.llm import parse_goal, parse_inr_budget
from planner.plan import make_plan

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLES_DIR = REPO_ROOT / "shared" / "samples"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("We have 10 lakh to launch sunscreen", 1_000_000),
        ("Budget is 6.5 lac", 650_000),
        ("We have 10L for this campaign", 1_000_000),
        ("Budget ₹10,00,000 for launch", 1_000_000),
        ("Spend Rs. 6,00,000 on creators", 600_000),
        ("INR 1,000,000 total", 1_000_000),
        ("We have 1 crore", 10_000_000),
        ("Around 1.2 cr budget", 12_000_000),
        ("Test campaign with 75k", 75_000),
        ("Spend 50 thousand", 50_000),
        ("Have 800000 ready", 800_000),
        ("Launching a sunscreen soon", None),
        ("SPF 50 sunscreen for 2 weeks", None),
        ("Want creators with 10k followers and 100k views", None),
        ("2026 campaign with 2 posts", None),
    ],
)
def test_parse_inr_budget_formats(text: str, expected: int | None) -> None:
    assert parse_inr_budget(text) == expected


def test_no_direct_provider_sdk_imports() -> None:
    source = (REPO_ROOT / "planner" / "llm.py").read_text(encoding="utf-8")
    assert "from google import genai" not in source
    assert "import openai" not in source
    assert "import anthropic" not in source
    assert "from shared.llm import call_llm" in source


def test_parse_goal_happy_path_and_related_topics_expansion() -> None:
    mock_reply = """```json
    {
      "budget": 1000000,
      "topics": ["sunscreen"],
      "audience": "college students",
      "creator_types": ["skincare tutorials", "college lifestyle"],
      "avoid": ["supplements"],
      "result_wanted": "views",
      "assumptions": ["Focused on reach via predicted views."],
      "question": null
    }
    ```"""
    with patch("planner.llm.call_llm", return_value=mock_reply) as mock_call:
        goal = parse_goal(
            "We are launching a sunscreen for college students and we have 10 lakh.",
            available_topics=["sunscreen", "skincare", "college_lifestyle", "fitness"],
        )

    assert mock_call.call_count == 1
    assert goal["used_llm"] is True
    assert goal["warning"] is None
    assert goal["budget"] == 1_000_000
    assert "sunscreen" in goal["topics"]
    assert "skincare" in goal["topics"]
    assert "college_lifestyle" in goal["topics"]
    assert "fitness" not in goal["topics"]
    assert goal["audience"] == "college students"
    assert goal["creator_types"] == ["skincare_tutorials", "college_lifestyle"]
    assert goal["avoid"] == ["supplements"]
    assert goal["result_wanted"] == "views"
    assert goal["question"] is None
    assert any("skincare" in a for a in goal["assumptions"])
    assert not any("optimised for predicted views only" in a for a in goal["assumptions"])


def test_non_views_result_wanted_adds_assumption() -> None:
    mock_reply = json.dumps(
        {
            "budget": 600000,
            "topics": ["sunscreen"],
            "audience": "college students",
            "creator_types": ["reviews"],
            "avoid": [],
            "result_wanted": "sales",
            "assumptions": [],
            "question": None,
        }
    )
    with patch("planner.llm.call_llm", return_value=mock_reply):
        goal = parse_goal(
            "Drive sunscreen sales for college students with Rs. 6,00,000.",
            available_topics=["sunscreen", "skincare"],
        )

    assert goal["result_wanted"] == "sales"
    assert any(
        "optimised for predicted views only" in a and "sales" in a
        for a in goal["assumptions"]
    )


def test_rejects_invented_budget_and_trims_multiple_questions() -> None:
    mock_reply = json.dumps(
        {
            "budget": 500000,  # NOT in user message!
            "topics": ["sunscreen"],
            "audience": "college students",
            "creator_types": [],
            "avoid": [],
            "result_wanted": "views",
            "assumptions": [],
            "question": "First, who is your target city? Second, what is your budget?",
        }
    )
    with patch("planner.llm.call_llm", return_value=mock_reply):
        goal = parse_goal(
            "We are launching a sunscreen for college students.",
            available_topics=["sunscreen", "skincare"],
        )

    assert goal["budget"] is None
    assert any("Ignored a budget figure" in a for a in goal["assumptions"])
    assert goal["question"] is not None
    assert goal["question"].count("?") == 1


def test_api_failure_uses_deterministic_fallback() -> None:
    with patch("planner.llm.call_llm", side_effect=RuntimeError("API quota exceeded")):
        goal = parse_goal(
            "We are launching a sunscreen for college students and we have 10 lakh.",
            available_topics=["sunscreen", "skincare", "college_lifestyle", "fitness"],
        )

    assert goal["used_llm"] is False
    assert goal["warning"] is not None
    assert "RuntimeError" in goal["warning"]
    assert goal["budget"] == 1_000_000
    assert "sunscreen" in goal["topics"]
    assert "skincare" in goal["topics"]
    assert "college_lifestyle" in goal["topics"]
    assert goal["result_wanted"] == "views"
    assert any("skincare" in a for a in goal["assumptions"])


def test_invalid_json_uses_fallback() -> None:
    with patch("planner.llm.call_llm", return_value="Sorry, I cannot help with that."):
        goal = parse_goal(
            "Launch sunscreen for college students with ₹6,00,000 for app installs",
            available_topics=["sunscreen", "skincare"],
        )

    assert goal["used_llm"] is False
    assert goal["budget"] == 600_000
    assert "skincare" in goal["topics"]
    assert goal["result_wanted"] == "installs"
    assert any("optimised for predicted views only" in a for a in goal["assumptions"])


def test_missing_keys_in_llm_json_uses_fallback() -> None:
    with patch("planner.llm.call_llm", return_value='{"budget": 600000}'):
        goal = parse_goal("Launch sunscreen with 6 lakh", available_topics=["sunscreen", "skincare"])

    assert goal["used_llm"] is False
    assert goal["budget"] == 600_000
    assert goal["warning"] is not None


def test_empty_message_raises_value_error() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        parse_goal("   ")


def test_drops_llm_assumptions_and_questions_with_invented_numbers() -> None:
    mock_reply = json.dumps(
        {
            "budget": "10 lakh",
            "topics": ["sunscreen"],
            "audience": "college students",
            "creator_types": ["student_creators"],
            "avoid": [],
            "result_wanted": "views",
            "assumptions": [
                "The budget currency is INR given the 'lakh' wording.",
                "Budget of ₹10,00,000 is available.",
                "Target demographic is Gen Z aged 18-22.",
                "Campaign duration is 1 month.",
            ],
            "question": "Should we run this for 2 weeks or 4 weeks?",
        }
    )
    with patch("planner.llm.call_llm", return_value=mock_reply):
        goal = parse_goal(
            "We are launching a sunscreen for college students and we have 10 lakh.",
            available_topics=["sunscreen", "skincare"],
        )

    assert goal["used_llm"] is True
    assert goal["budget"] == 1_000_000
    assert "The budget currency is INR given the 'lakh' wording." in goal["assumptions"]
    assert "Budget of ₹10,00,000 is available." in goal["assumptions"]
    assert not any("18-22" in a for a in goal["assumptions"])
    assert not any("1 month" in a for a in goal["assumptions"])
    assert goal["question"] is None


def test_parsed_goal_plugs_directly_into_make_plan() -> None:
    preds = pd.read_csv(SAMPLES_DIR / "predictions.csv")
    trends = pd.read_csv(SAMPLES_DIR / "trends.csv")
    audit = pd.read_csv(SAMPLES_DIR / "audit.csv")
    prices = pd.read_csv(SAMPLES_DIR / "prices.csv")
    available = sorted(set(preds["topic"]) | set(trends["topic"]))

    mock_reply = json.dumps(
        {
            "budget": 1000000,
            "topics": ["sunscreen"],
            "audience": "college students",
            "creator_types": ["skincare tutorials"],
            "avoid": ["supplements"],
            "result_wanted": "views",
            "assumptions": [],
            "question": None,
        }
    )
    with patch("planner.llm.call_llm", return_value=mock_reply):
        goal = parse_goal(
            "We are launching a sunscreen for college students and we have 10 lakh.",
            available_topics=available,
        )

    plan = make_plan(goal["budget"], goal, preds, trends, audit, prices)
    # With related topic 'skincare' expanded, creator_001 should now be strong brand fit!
    c1 = next(i for i in plan["items"] if i["creator_id"] == "creator_001")
    assert "strong brand fit" in c1["reason"]
    assert plan["total_spend"] <= goal["budget"]

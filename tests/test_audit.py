"""Unit tests for agents/audit.py (synthetic data only; LLM always mocked)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from agents.audit import AUDIT_COLUMNS, VALID_STATUSES, audit

BANNED_WORDS = ("fake", "fraud", "bot", "scam", "cheating", "fraudulent")


def _make_creator_posts(
    creator_id: str,
    topic: str,
    dates: list[str],
    views: list[float],
    likes: list[float | None],
    comments: list[float | None] | None = None,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for i, (dt, v, lk) in enumerate(zip(dates, views, likes)):
        cm = np.nan if comments is None else comments[i]
        rows.append(
            {
                "creator_id": creator_id,
                "post_id": f"{creator_id}_p{i}",
                "published_at": dt,
                "text": f"Helpful {topic} routine guide number {i}",
                "topic": topic,
                "views": v,
                "likes": np.nan if lk is None else lk,
                "comments": np.nan if cm is None else cm,
            }
        )
    return rows


def _base_fixture() -> pd.DataFrame:
    # 12 monthly-ish posts ending 2019-06-20 so recent window is active and regular.
    regular_dates = [
        (pd.Timestamp("2019-06-20", tz="UTC") - pd.Timedelta(days=20 * k)).strftime("%Y-%m-%dT%H:%M:%SZ")
        for k in reversed(range(12))
    ]
    rows: list[dict[str, object]] = []
    # Healthy creator 1 (3% like ratio)
    rows.extend(_make_creator_posts("creator_ok1", "skincare", regular_dates, [1000] * 12, [30] * 12))
    # Healthy creator 2 (3% like ratio)
    rows.extend(_make_creator_posts("creator_ok2", "sunscreen", regular_dates, [1000] * 12, [30] * 12))
    # Healthy creator 3 (3% like ratio)
    rows.extend(_make_creator_posts("creator_ok3", "makeup", regular_dates, [1000] * 12, [30] * 12))
    # View spike creator (one post is 40x typical 1000 views)
    spike_views = [1000] * 11 + [40_000]
    spike_likes = [30] * 11 + [1200]
    rows.extend(_make_creator_posts("creator_spike", "beauty", regular_dates, spike_views, spike_likes))
    # Odd like ratio creator (0.3% vs peer median ~3%)
    rows.extend(_make_creator_posts("creator_lowlike", "fitness", regular_dates, [1000] * 12, [3] * 12))
    # Gap creator (last post 120 days before 2019-07-01 -> check)
    gap_dates = [
        (pd.Timestamp("2019-03-01", tz="UTC") - pd.Timedelta(days=20 * k)).strftime("%Y-%m-%dT%H:%M:%SZ")
        for k in reversed(range(12))
    ]
    rows.extend(_make_creator_posts("creator_gap", "gym", gap_dates, [1000] * 12, [30] * 12))
    # Inactive creator (last post > 400 days before 2019-07-01 -> exclude)
    old_dates = [
        (pd.Timestamp("2018-05-01", tz="UTC") - pd.Timedelta(days=20 * k)).strftime("%Y-%m-%dT%H:%M:%SZ")
        for k in reversed(range(12))
    ]
    rows.extend(_make_creator_posts("creator_old", "protein", old_dates, [1000] * 12, [30] * 12))
    return pd.DataFrame(rows)


def _assert_neutral_reasons(df: pd.DataFrame) -> None:
    for text in df["reasons"].astype(str):
        lower = text.lower()
        for word in BANNED_WORDS:
            assert word not in lower, f"Found accusatory word {word!r} in reason: {text!r}"


def test_audit_no_leakage_from_on_or_after_as_of(tmp_path: Path) -> None:
    base = _base_fixture()
    cache = tmp_path / "cache.json"

    with patch("agents.audit.call_llm", return_value="skincare;tutorials") as mock_llm:
        baseline = audit(base, as_of="2019-07-01", cache_path=cache)
        calls_baseline = mock_llm.call_count

    # Append extreme posts ON and AFTER as_of, plus a future-only creator.
    future = pd.DataFrame(
        [
            {
                "creator_id": "creator_ok1",
                "post_id": "fut_exact",
                "published_at": "2019-07-01T00:00:00Z",
                "text": "huge future spike",
                "topic": "skincare",
                "views": 99_999_999,
                "likes": 0,
                "comments": 0,
            },
            {
                "creator_id": "creator_old",
                "post_id": "fut_revive",
                "published_at": "2019-07-05T00:00:00Z",
                "text": "revived creator",
                "topic": "protein",
                "views": 5000,
                "likes": 150,
                "comments": 10,
            },
            {
                "creator_id": "creator_future_only",
                "post_id": "fut_new",
                "published_at": "2019-08-01T00:00:00Z",
                "text": "future creator",
                "topic": "haircare",
                "views": 5000,
                "likes": 100,
                "comments": 5,
            },
        ]
    )
    with_future = pd.concat([base, future], ignore_index=True)

    with patch("agents.audit.call_llm", return_value="should_not_be_called") as mock_llm2:
        after = audit(with_future, as_of="2019-07-01", cache_path=cache)
        assert mock_llm2.call_count == 0  # Every pre-as_of creator hit cache!

    assert calls_baseline == base["creator_id"].nunique()
    pd.testing.assert_frame_equal(baseline, after)
    assert "creator_future_only" not in set(after["creator_id"])


def test_audit_flags_statuses_missing_comments_and_neutral_wording(tmp_path: Path) -> None:
    posts = _base_fixture()
    cache = tmp_path / "cache.json"

    with patch("agents.audit.call_llm", return_value="beauty;reviews;routines"):
        result = audit(posts, as_of="2019-07-01", cache_path=cache)

    assert list(result.columns) == AUDIT_COLUMNS
    assert set(result["status"]).issubset(VALID_STATUSES)
    _assert_neutral_reasons(result)

    by_id = result.set_index("creator_id")
    assert by_id.loc["creator_ok1", "status"] == "ok"
    assert by_id.loc["creator_spike", "status"] == "check"
    assert "view jump" in by_id.loc["creator_spike", "reasons"].lower()
    assert by_id.loc["creator_lowlike", "status"] == "check"
    assert "like-to-view ratio" in by_id.loc["creator_lowlike", "reasons"].lower()
    assert by_id.loc["creator_gap", "status"] == "check"
    assert "no posts" in by_id.loc["creator_gap", "reasons"].lower()
    assert by_id.loc["creator_old", "status"] == "exclude"
    assert "worth checking" in by_id.loc["creator_old", "reasons"].lower()
    assert by_id.loc["creator_ok1", "brand_tags"] == "beauty;reviews;routines"


def test_audit_handles_mixed_comments_and_llm_fallback_without_poisoning_cache(tmp_path: Path) -> None:
    posts = _base_fixture()
    # Provide comments for everyone except leave creator_ok2 missing comments.
    posts["comments"] = 5.0
    posts.loc[posts["creator_id"] == "creator_ok2", "comments"] = np.nan
    cache = tmp_path / "cache.json"

    # First run: LLM fails -> must not crash, must use real topics, must NOT cache fallback.
    with patch("agents.audit.call_llm", side_effect=RuntimeError("network down")):
        res_fallback = audit(posts, as_of="2019-07-01", cache_path=cache)

    assert (res_fallback["brand_tags"].str.len() > 0).all()
    assert res_fallback["reasons"].str.contains("LLM fallback").all()
    assert not cache.exists()
    _assert_neutral_reasons(res_fallback)

    # Second run: LLM recovers -> must actually call LLM and persist cache.
    with patch("agents.audit.call_llm", return_value="skincare;daily_routine") as mock_llm:
        res_llm = audit(posts, as_of="2019-07-01", cache_path=cache)
        assert mock_llm.call_count == posts["creator_id"].nunique()

    assert (res_llm["brand_tags"] == "skincare;daily_routine").all()
    assert cache.exists()

"""Unit tests for agents/trend.py (synthetic data only)."""

from __future__ import annotations

import pandas as pd
import pytest

from agents.trend import TRENDS_COLUMNS, VALID_DIRECTIONS, trend_scout


def _make_posts(
    creator_id: str,
    topic: str,
    start: str,
    n_weeks: int,
    views_per_post: list[float],
) -> list[dict[str, object]]:
    """Build synthetic weekly posts starting at ``start`` (UTC)."""
    base = pd.Timestamp(start, tz="UTC")
    rows: list[dict[str, object]] = []
    for w in range(n_weeks):
        dt = base + pd.Timedelta(weeks=w)
        for i, v in enumerate(views_per_post):
            rows.append(
                {
                    "creator_id": creator_id,
                    "post_id": f"{creator_id}_{topic}_{w}_{i}",
                    "published_at": dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "text": f"Sample {topic} post",
                    "topic": topic,
                    "views": v,
                }
            )
    return rows


def _build_fixture_posts() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    # Baseline anchor in earlier window for creator_a (so rising/falling are relative to normal).
    # Rising topic: sunscreen (views jump from 1000 to 2000 across 16 weeks)
    rows.extend(_make_posts("creator_a", "sunscreen", "2019-03-11", 8, [1000, 1000]))
    rows.extend(_make_posts("creator_a", "sunscreen", "2019-05-06", 8, [2000, 2000]))
    # Falling topic: fitness (views drop from 2000 to 1000)
    rows.extend(_make_posts("creator_b", "fitness", "2019-03-11", 8, [2000, 2000]))
    rows.extend(_make_posts("creator_b", "fitness", "2019-05-06", 8, [1000, 1000]))
    # Flat topic: skincare (steady 1000 -> 1020)
    rows.extend(_make_posts("creator_c", "skincare", "2019-03-11", 8, [1000, 1000]))
    rows.extend(_make_posts("creator_c", "skincare", "2019-05-06", 8, [1020, 1020]))
    # Unsure topic: shampoo (only 4 posts per window)
    rows.extend(_make_posts("creator_d", "shampoo", "2019-03-11", 2, [500, 500]))
    rows.extend(_make_posts("creator_d", "shampoo", "2019-05-06", 2, [900, 900]))
    return pd.DataFrame(rows)


def test_trend_scout_no_leakage_from_future_or_on_as_of_posts() -> None:
    as_of = "2019-07-01"
    base_posts = _build_fixture_posts()
    baseline = trend_scout(base_posts, as_of=as_of)

    # Add extreme future posts published ON as_of and AFTER as_of, plus a new topic.
    future_rows = pd.DataFrame(
        [
            {
                "creator_id": "creator_a",
                "post_id": "fut_exact",
                "published_at": "2019-07-01T00:00:00Z",
                "text": "sunscreen viral spike",
                "topic": "sunscreen",
                "views": 99_999_999,
            },
            {
                "creator_id": "creator_b",
                "post_id": "fut_after_1",
                "published_at": "2019-07-02T12:00:00Z",
                "text": "fitness mega spike",
                "topic": "fitness",
                "views": 50_000_000,
            },
            {
                "creator_id": "creator_d",
                "post_id": "fut_after_2",
                "published_at": "2019-08-15T00:00:00Z",
                "text": "brand new future topic",
                "topic": "future_only_topic",
                "views": 1_000_000,
            },
        ]
    )
    with_future = pd.concat([base_posts, future_rows], ignore_index=True)
    result_with_future = trend_scout(with_future, as_of=as_of)

    pd.testing.assert_frame_equal(baseline, result_with_future)
    assert "future_only_topic" not in set(result_with_future["topic"])


def test_trend_scout_directions_growth_and_schema() -> None:
    posts = _build_fixture_posts()
    trends = trend_scout(posts, as_of="2019-07-01")

    assert list(trends.columns) == TRENDS_COLUMNS
    assert set(trends["direction"]).issubset(VALID_DIRECTIONS)
    assert (trends["as_of"] == "2019-07-01").all()

    by_topic = trends.set_index("topic")
    assert by_topic.loc["sunscreen", "direction"] == "rising"
    assert by_topic.loc["sunscreen", "growth"] == pytest.approx(1.0)
    assert by_topic.loc["fitness", "direction"] == "falling"
    assert by_topic.loc["fitness", "growth"] == pytest.approx(-0.5)
    assert by_topic.loc["skincare", "direction"] == "flat"
    assert abs(float(by_topic.loc["skincare", "growth"])) < 0.10
    assert by_topic.loc["shampoo", "direction"] == "unsure"
    assert pd.isna(by_topic.loc["shampoo", "growth"])

    # Plain-language evidence must mention the 4-week projection for decisive topics.
    assert "4w linear projection" in str(by_topic.loc["sunscreen", "evidence"])
    assert "Too little" in str(by_topic.loc["shampoo", "evidence"])


def test_creator_normalization_prevents_mega_creator_bias() -> None:
    # A small creator (1k typical views) and a mega creator (1M typical views)
    # both perform right at their normal baseline; shifting mix must stay "flat".
    rows: list[dict[str, object]] = []
    # Earlier window: mostly mega creator at normal 1M views
    rows.extend(_make_posts("mega", "beauty", "2019-03-11", 8, [1_000_000, 1_000_000]))
    # Recent window: mostly small creator at normal 1k views (raw median drops 1000x!)
    rows.extend(_make_posts("small", "beauty", "2019-05-06", 8, [1_000, 1_000]))

    trends = trend_scout(pd.DataFrame(rows), as_of="2019-07-01")
    row = trends.iloc[0]
    assert row["topic"] == "beauty"
    assert row["direction"] == "flat"
    assert row["growth"] == pytest.approx(0.0)


def test_trend_scout_handles_empty_and_missing_columns() -> None:
    empty_df = pd.DataFrame(columns=["creator_id", "published_at", "topic", "views"])
    out = trend_scout(empty_df, as_of="2019-07-01")
    assert list(out.columns) == TRENDS_COLUMNS
    assert out.empty

    with pytest.raises(ValueError):
        trend_scout(pd.DataFrame({"topic": ["skincare"]}), as_of="2019-07-01")

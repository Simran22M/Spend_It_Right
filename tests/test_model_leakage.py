"""Tests ensuring causal features, target, and Baseline 1 never leak same/later posts."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from model.baseline import evaluate_baseline, predict_recent_average
from model.config import REPO_ROOT
from model.features import (
    NUMERIC_HISTORY_FEATURES,
    TEXT_FEATURES,
    TIME_FEATURES,
    audit_post_publish_fields,
    build_features,
    load_posts,
    split_by_date,
)


def _make_synthetic_posts(
    n_creators: int = 3,
    posts_per_creator: int = 15,
    include_same_timestamp: bool = False,
) -> pd.DataFrame:
    """Create deterministic synthetic posts spanning > 10 posts per creator."""
    rng = np.random.default_rng(42)
    topics = ["skincare", "sunscreen", "fitness"]
    base_time = pd.Timestamp("2026-01-01T10:00:00Z")
    rows = []
    post_num = 1
    for c in range(n_creators):
        creator_id = f"creator_{c + 1:03d}"
        for k in range(posts_per_creator):
            # Interleave dates across creators and optionally duplicate a timestamp.
            ts = base_time + pd.Timedelta(days=k * 3 + c, hours=(k * 5) % 24)
            if include_same_timestamp and c == 0 and k == 6:
                ts = rows[-1]["published_at"]
            views = int(rng.integers(10_000, 200_000))
            likes = int(views * rng.uniform(0.02, 0.12))
            comments = int(likes * rng.uniform(0.02, 0.10))
            rows.append(
                {
                    "creator_id": creator_id,
                    "post_id": f"post_{post_num:04d}",
                    "published_at": ts,
                    "text": f"Post {post_num} about {topics[k % len(topics)]} routine!"
                    if k % 2 == 0
                    else f"How to pick {topics[k % len(topics)]} #2?",
                    "topic": topics[k % len(topics)],
                    "views": views,
                    "likes": likes,
                    "comments": comments,
                    "followers": 100_000 + k * 5_000,
                    "stats_recorded_at": ts + pd.Timedelta(days=1),
                }
            )
            post_num += 1
    return pd.DataFrame(rows)


def _assert_frames_equal(a: pd.DataFrame, b: pd.DataFrame, cols: list[str]) -> None:
    pd.testing.assert_frame_equal(
        a[cols].reset_index(drop=True),
        b[cols].reset_index(drop=True),
        check_dtype=False,
        rtol=1e-12,
        atol=1e-12,
    )


def test_mutating_post_metrics_does_not_leak_to_self_or_earlier_posts() -> None:
    """Changing views/likes/comments/followers of post k must not change any
    history feature or Baseline 1 prediction for post k or any earlier/equal
    timestamp post, and must not change target for earlier/equal posts."""
    posts = _make_synthetic_posts(n_creators=2, posts_per_creator=14)
    base_feat = build_features(posts)
    base_pred = predict_recent_average(base_feat)

    history_and_pred_cols = list(NUMERIC_HISTORY_FEATURES) + ["recent_avg_views"]
    pre_publish_cols = list(TEXT_FEATURES) + list(TIME_FEATURES) + ["topic"]

    # Pick a mid-history post with both earlier and later posts by the same creator.
    target_row = base_feat[
        (base_feat["creator_id"] == "creator_001") & (base_feat["n_past_posts"] == 10)
    ].iloc[0]
    cutoff_id = target_row["post_id"]
    cutoff_ts = target_row["published_at"]

    # For post k itself: mutating views/likes/comments/followers (post-publish)
    # must leave every history feature — including prev_same_topic_* — identical.
    mut_metrics_only = posts.copy()
    mask = mut_metrics_only["post_id"] == cutoff_id
    mut_metrics_only.loc[mask, "views"] = 999_999_999
    mut_metrics_only.loc[mask, "likes"] = 888_888_888
    mut_metrics_only.loc[mask, "comments"] = 777_777_777
    mut_metrics_only.loc[mask, "followers"] = 555_555_555

    mut_m_feat = build_features(mut_metrics_only)
    mut_m_pred = predict_recent_average(mut_m_feat)

    self_base = base_feat[base_feat["post_id"] == cutoff_id]
    self_mut_m = mut_m_feat[mut_m_feat["post_id"] == cutoff_id]
    _assert_frames_equal(self_base, self_mut_m, history_and_pred_cols)
    _assert_frames_equal(
        base_pred[base_pred["post_id"] == cutoff_id],
        mut_m_pred[mut_m_pred["post_id"] == cutoff_id],
        ["pred_views", "pred_log_views", "pred_target"],
    )

    # Also mutate text and topic (pre-publish fields of post k):
    # topic-agnostic history features for post k stay identical, and EVERY
    # feature/target/prediction for all earlier or same-timestamp posts stays identical.
    mutated = mut_metrics_only.copy()
    mutated.loc[mask, "text"] = "COMPLETELY CHANGED TEXT 12345??!!"
    mutated.loc[mask, "topic"] = "totally_new_topic"

    mut_feat = build_features(mutated)
    mut_pred = predict_recent_average(mut_feat)

    topic_agnostic_history = [
        col
        for col in history_and_pred_cols
        if col not in ("prev_same_topic_count", "prev_same_topic_views_mean")
    ]
    self_mut = mut_feat[mut_feat["post_id"] == cutoff_id]
    _assert_frames_equal(self_base, self_mut, topic_agnostic_history)
    _assert_frames_equal(
        base_pred[base_pred["post_id"] == cutoff_id],
        mut_pred[mut_pred["post_id"] == cutoff_id],
        ["pred_views", "pred_log_views", "pred_target"],
    )

    # For all posts strictly earlier than or at the same timestamp: everything MUST stay identical.
    earlier_ids = base_feat[
        (base_feat["published_at"] <= cutoff_ts) & (base_feat["post_id"] != cutoff_id)
    ]["post_id"]
    _assert_frames_equal(
        base_feat[base_feat["post_id"].isin(earlier_ids)],
        mut_feat[mut_feat["post_id"].isin(earlier_ids)],
        history_and_pred_cols + pre_publish_cols + ["target"],
    )
    _assert_frames_equal(
        base_pred[base_pred["post_id"].isin(earlier_ids)],
        mut_pred[mut_pred["post_id"].isin(earlier_ids)],
        ["pred_views", "pred_log_views", "pred_target"],
    )

    # Sanity: post k's OWN target MUST change when its views changed.
    assert self_base["target"].iloc[0] != self_mut["target"].iloc[0]


def test_appending_future_posts_does_not_change_earlier_features() -> None:
    """Adding new future posts must not alter any feature, target, or baseline
    prediction for existing earlier posts."""
    posts = _make_synthetic_posts(n_creators=2, posts_per_creator=12)
    base_feat = build_features(posts)
    base_pred = predict_recent_average(base_feat)

    max_ts = posts["published_at"].max()
    future_rows = pd.DataFrame(
        [
            {
                "creator_id": "creator_001",
                "post_id": "future_001",
                "published_at": max_ts + pd.Timedelta(days=2),
                "text": "Future viral post",
                "topic": "skincare",
                "views": 50_000_000,
                "likes": 5_000_000,
                "comments": 500_000,
                "followers": 9_000_000,
                "stats_recorded_at": max_ts + pd.Timedelta(days=3),
            },
            {
                "creator_id": "creator_002",
                "post_id": "future_002",
                "published_at": max_ts + pd.Timedelta(days=5),
                "text": "Future flop post",
                "topic": "fitness",
                "views": 1,
                "likes": 0,
                "comments": 0,
                "followers": 100,
                "stats_recorded_at": max_ts + pd.Timedelta(days=6),
            },
        ]
    )
    extended = pd.concat([posts, future_rows], ignore_index=True)
    ext_feat = build_features(extended)
    ext_pred = predict_recent_average(ext_feat)

    orig_ids = set(base_feat["post_id"])
    check_cols = (
        list(NUMERIC_HISTORY_FEATURES)
        + list(TIME_FEATURES)
        + list(TEXT_FEATURES)
        + ["topic", "recent_avg_views", "target"]
    )
    _assert_frames_equal(
        base_feat,
        ext_feat[ext_feat["post_id"].isin(orig_ids)],
        check_cols,
    )
    _assert_frames_equal(
        base_pred,
        ext_pred[ext_pred["post_id"].isin(orig_ids)],
        ["pred_views", "pred_log_views", "pred_target"],
    )


def test_same_timestamp_posts_do_not_leak_into_each_other() -> None:
    """Two posts by the same creator with identical published_at must see the
    exact same prior history and must not use each other's metrics."""
    posts = _make_synthetic_posts(
        n_creators=1, posts_per_creator=10, include_same_timestamp=True
    )
    feat = build_features(posts)
    tie_ts = posts["published_at"].iloc[5]
    tied = feat[feat["published_at"] == tie_ts].sort_values("post_id")
    assert len(tied) == 2

    hist_cols = list(NUMERIC_HISTORY_FEATURES) + ["recent_avg_views"]
    # The two tied posts have different topics, so compare topic-agnostic history directly.
    topic_agnostic_cols = [
        col
        for col in hist_cols
        if col not in ("prev_same_topic_count", "prev_same_topic_views_mean")
    ]
    for col in topic_agnostic_cols:
        assert tied[col].iloc[0] == pytest.approx(tied[col].iloc[1], nan_ok=True)

    # Mutate the first tied post wildly (metrics + topic); the second tied post must remain identical.
    first_id = tied["post_id"].iloc[0]
    second_id = tied["post_id"].iloc[1]
    mutated = posts.copy()
    mut_mask = mutated["post_id"] == first_id
    mutated.loc[mut_mask, ["views", "likes", "comments"]] = [
        123_456_789,
        99_999_999,
        88_888_888,
    ]
    mutated.loc[mut_mask, "topic"] = tied["topic"].iloc[1]
    mut_feat = build_features(mutated)
    _assert_frames_equal(
        feat[feat["post_id"] == second_id],
        mut_feat[mut_feat["post_id"] == second_id],
        hist_cols + ["target"],
    )


def test_rolling_window_of_10_and_target_formula() -> None:
    """Verify exact 10-post rolling median/mean and log((v+1)/(med+1)) target."""
    base = pd.Timestamp("2026-01-01T12:00:00Z")
    views = [100 * i for i in range(1, 13)]  # 100..1200 (12 posts)
    rows = [
        {
            "creator_id": "creator_001",
            "post_id": f"p_{i:02d}",
            "published_at": base + pd.Timedelta(days=i),
            "text": "hello world",
            "topic": "skincare",
            "views": v,
            "likes": 10,
            "comments": 2,
            "stats_recorded_at": base + pd.Timedelta(days=i + 1),
        }
        for i, v in enumerate(views)
    ]
    feat = build_features(pd.DataFrame(rows))

    # Post 0: cold start -> no prior posts, NaN median and target.
    assert feat.loc[0, "n_past_posts"] == 0
    assert np.isnan(feat.loc[0, "prev_views_median_10"])
    assert np.isnan(feat.loc[0, "target"])

    # Post 11 (views=1200): strictly earlier 10 posts are indices 1..10 (views 200..1100).
    expected_med = np.median(views[1:11])  # 650.0
    expected_avg = np.mean(views[1:11])  # 650.0
    expected_target = np.log((1200 + 1) / (expected_med + 1))

    assert feat.loc[11, "n_past_posts"] == 11
    assert feat.loc[11, "prev_views_median_10"] == pytest.approx(expected_med)
    assert feat.loc[11, "recent_avg_views"] == pytest.approx(expected_avg)
    assert feat.loc[11, "target"] == pytest.approx(expected_target)


def test_chronological_split_ordering_and_no_overlap() -> None:
    """Train must be strictly oldest, val middle, test newest with zero overlap."""
    posts = _make_synthetic_posts(n_creators=3, posts_per_creator=15)
    feat = build_features(posts)
    split = split_by_date(feat, train_frac=0.70, val_frac=0.15)

    assert len(split.train) + len(split.val) + len(split.test) == len(feat)
    assert split.train["published_at"].max() < split.val["published_at"].min()
    assert split.val["published_at"].max() < split.test["published_at"].min()

    train_ids = set(split.train["post_id"])
    val_ids = set(split.val["post_id"])
    test_ids = set(split.test["post_id"])
    assert not (train_ids & val_ids)
    assert not (val_ids & test_ids)
    assert not (train_ids & test_ids)


def test_late_recorded_stats_audit_counts_and_excludes_followers() -> None:
    """audit_post_publish_fields must flag late-recorded stats and keep followers excluded.

    In data/clean.py, followers are looked up from before each post (missing on
    49,745/113,242 rows), while views/likes carry the Oct-Nov 2019 crawl timestamp.
    """
    base = pd.Timestamp("2026-01-01T00:00:00Z")
    posts = pd.DataFrame(
        [
            {
                "creator_id": "c1",
                "post_id": "p1",
                "published_at": base,
                "text": "a",
                "topic": "t",
                "views": 100,
                "likes": 10,
                "comments": 1,
                "followers": 1000,
                # Recorded AFTER p2 is published -> leaks into p2's prior stats.
                "stats_recorded_at": base + pd.Timedelta(days=10),
            },
            {
                "creator_id": "c1",
                "post_id": "p2",
                "published_at": base + pd.Timedelta(days=5),
                "text": "b",
                "topic": "t",
                "views": 200,
                "likes": 20,
                "comments": 2,
                "followers": 1200,
                "stats_recorded_at": base + pd.Timedelta(days=6),
            },
            {
                "creator_id": "c1",
                "post_id": "p3",
                "published_at": base + pd.Timedelta(days=15),
                "text": "c",
                "topic": "t",
                "views": 300,
                "likes": 30,
                "comments": 3,
                "followers": 1500,
                # Recorded promptly relative to future posts, but earlier p1 & p2 were before p3.
                "stats_recorded_at": base + pd.Timedelta(days=16),
            },
        ]
    )
    audit = audit_post_publish_fields(posts)
    assert audit.own_stats_recorded_after_publish == 3
    assert audit.rows_with_prior_posts == 2
    # p2 has p1 recorded at day 10 > day 5 (late). p3 has p1 (day 10) and p2 (day 6) <= day 15 (ok).
    assert audit.rows_with_late_prior_stats_any == 1
    assert audit.rows_with_late_prior_stats_window == 1
    assert audit.followers_excluded_by_default is True

    feat = build_features(posts)
    assert "followers" not in feat.attrs["feature_columns"]


def test_sample_posts_smoke_and_late_stats_detection() -> None:
    """Smoke test on shared/samples/posts.csv (FAKE data)."""
    sample_path = REPO_ROOT / "shared" / "samples" / "posts.csv"
    posts = load_posts(sample_path)
    assert posts.attrs["is_fake_sample"] is True

    audit = audit_post_publish_fields(posts)
    assert audit.own_stats_recorded_after_publish == 10
    assert audit.rows_with_prior_posts == 5
    assert audit.rows_with_late_prior_stats_any == 5
    assert audit.followers_excluded_by_default is True

    feat = build_features(posts)
    split = split_by_date(feat)
    report = evaluate_baseline(split.val)
    assert report.n_total_rows == len(split.val)
    assert report.n_evaluated_rows + report.n_cold_start_rows + report.n_missing_actual_rows == len(
        split.val
    )


"""Unit tests for conformal calibration (model/calibrate.py) and predict() (model/predict.py)."""

from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from model.calibrate import apply_conformal_offsets, finite_sample_quantile, fit_conformal_offsets
from model.predict import (
    ALLOWED_RELATED_TOPICS,
    PREDICTION_SCHEMA_COLUMNS,
    build_future_feature_rows,
    predict,
    validate_topics,
)
from planner.llm import RELATED_TOPICS


def _make_mini_artifacts(tmp_path: Path) -> Path:
    art_dir = tmp_path / "artifacts"
    art_dir.mkdir()
    num_cols = [
        "n_past_posts",
        "prev_views_median_10",
        "prev_views_mean_10",
        "prev_views_std_10",
        "prev_views_min_10",
        "prev_views_max_10",
        "prev_views_last",
        "prev_log_views_mean_10",
        "prev_likes_mean_10",
        "prev_like_rate_mean_10",
        "days_since_prev_post",
        "posts_last_30d",
        "prev_same_topic_count",
        "prev_same_topic_views_mean",
        "weekday",
        "is_weekend",
        "text_char_len",
        "text_word_count",
        "text_has_question",
        "text_has_number",
        "text_exclamation_count",
        "text_uppercase_ratio",
    ]
    cat_cols = ["topic"]
    topics = ["skincare", "sunscreen", "fitness"]
    rng = np.random.default_rng(123)
    x = pd.DataFrame({c: rng.normal(loc=1.0, scale=0.5, size=60).astype(np.float32) for c in num_cols})
    x["topic"] = pd.Categorical([topics[i % 3] for i in range(60)], categories=topics)
    y = rng.normal(loc=0.0, scale=0.3, size=60)
    ds = lgb.Dataset(x, label=y, categorical_feature=cat_cols, params={"verbose": -1})

    for label, alpha in (("q10", 0.1), ("q50", 0.5), ("q90", 0.9)):
        booster = lgb.train(
            {
                "objective": "quantile",
                "alpha": alpha,
                "num_leaves": 4,
                "min_data_in_leaf": 5,
                "verbose": -1,
            },
            ds,
            num_boost_round=5,
        )
        booster.save_model(str(art_dir / f"lgbm_{label}.txt"))

    meta = {
        "smoothing": 1.0,
        "median_window": 10,
        "recent_avg_window": 10,
        "features": {
            "numeric": num_cols,
            "categorical": cat_cols,
            "categories": {"topic": topics},
        },
    }
    cal = {"q_lo": 0.25, "q_hi": 0.05, "alpha": 0.2, "target_coverage": 0.8}
    (art_dir / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    (art_dir / "calibration.json").write_text(json.dumps(cal), encoding="utf-8")
    return art_dir


def _make_sample_posts() -> pd.DataFrame:
    base = pd.Timestamp("2019-06-01T00:00:00Z")
    rows = []
    # Creator 1: posts before 2019-07-01, plus a huge future post AT/AFTER 2019-07-01.
    for i in range(6):
        ts = base + pd.Timedelta(days=i * 3)  # weekdays vary deterministically
        rows.append(
            {
                "creator_id": "creator_001",
                "post_id": f"c1_p{i}",
                "published_at": ts,
                "text": "Hello WORLD!" if i % 2 == 0 else "Simple tip?",
                "topic": "skincare" if i < 4 else "sunscreen",
                "views": 10_000 + i * 1_000,
                "likes": 500 + i * 20,
                "comments": np.nan,
                "followers": 100_000,
                "stats_recorded_at": ts + pd.Timedelta(days=40),
            }
        )
    # Creator 2: only posts before 2019-07-01.
    for i in range(4):
        ts = base + pd.Timedelta(days=i * 5)
        rows.append(
            {
                "creator_id": "creator_002",
                "post_id": f"c2_p{i}",
                "published_at": ts,
                "text": "Workout 101!",
                "topic": "fitness",
                "views": 25_000,
                "likes": 1_200,
                "comments": np.nan,
                "followers": 200_000,
                "stats_recorded_at": ts + pd.Timedelta(days=40),
            }
        )
    return pd.DataFrame(rows)


def test_conformal_offsets_achieve_nominal_coverage_and_monotonicity() -> None:
    rng = np.random.default_rng(0)
    n = 1000
    y = rng.normal(loc=0.0, scale=1.0, size=n)
    # Deliberately too-narrow lower tail and slightly wide upper tail.
    raw_q10 = np.full(n, -0.5)
    raw_q50 = np.full(n, 0.0)
    raw_q90 = np.full(n, 1.5)

    offsets = fit_conformal_offsets(y, raw_q10, raw_q50, raw_q90, alpha=0.20)
    assert offsets["q_lo"] > 0  # must widen lower tail
    assert offsets["q_hi"] < 0  # can tighten upper tail

    lo, mid, hi = apply_conformal_offsets(raw_q10, raw_q50, raw_q90, offsets["q_lo"], offsets["q_hi"])
    assert np.all(lo <= mid)
    assert np.all(mid <= hi)
    assert np.mean(y < lo) <= 0.105
    assert np.mean(y > hi) <= 0.105
    assert np.mean((y >= lo) & (y <= hi)) >= 0.795

    # Even with extreme negative offsets, ordering low <= expected <= high holds.
    lo2, mid2, hi2 = apply_conformal_offsets(np.array([2.0]), np.array([1.0]), np.array([0.0]), -5.0, -5.0)
    assert lo2[0] <= mid2[0] <= hi2[0]


def test_finite_sample_quantile_handles_boundary() -> None:
    scores = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    assert finite_sample_quantile(scores, 0.5) == 3.0
    assert finite_sample_quantile(scores, 0.99) == 5.0
    with pytest.raises(ValueError):
        finite_sample_quantile(np.array([]), 0.5)


def test_validate_topics_matches_related_topics() -> None:
    all_related = set(RELATED_TOPICS.keys()) | {v for vals in RELATED_TOPICS.values() for v in vals}
    assert ALLOWED_RELATED_TOPICS == all_related
    assert validate_topics(["Sunscreen", "SKINCARE"], ["skincare", "sunscreen"]) == [
        "sunscreen",
        "skincare",
    ]
    with pytest.raises(ValueError, match="RELATED_TOPICS"):
        validate_topics(["not_a_real_topic"], ["skincare", "sunscreen"])


def test_predict_strict_as_of_cutoff_and_exact_schema(tmp_path: Path) -> None:
    art_dir = _make_mini_artifacts(tmp_path)
    posts = _make_sample_posts()
    out_path = tmp_path / "predictions.csv"

    base_preds = predict(
        as_of="2019-07-01",
        topics=["skincare", "sunscreen", "fitness"],
        artifacts_dir=art_dir,
        output_path=out_path,
        posts_df=posts,
    )
    assert list(base_preds.columns) == list(PREDICTION_SCHEMA_COLUMNS)
    assert len(base_preds) == 2 * 3  # 2 creators x 3 topics
    assert (base_preds["p10_views"] >= 0).all()
    assert (base_preds["p10_views"] <= base_preds["p50_views"]).all()
    assert (base_preds["p50_views"] <= base_preds["p90_views"]).all()
    assert (base_preds["n_past_posts"] >= 0).all()
    assert out_path.exists()

    # Add posts AT and AFTER as_of with extreme views; predictions MUST stay identical.
    future_rows = pd.DataFrame(
        [
            {
                "creator_id": "creator_001",
                "post_id": "future_at_cutoff",
                "published_at": pd.Timestamp("2019-07-01T00:00:00Z"),
                "text": "MASSIVE VIRAL POST 99999!!",
                "topic": "skincare",
                "views": 999_999_999,
                "likes": 99_999_999,
                "comments": np.nan,
                "followers": 9_000_000,
                "stats_recorded_at": pd.Timestamp("2019-07-02T00:00:00Z"),
            },
            {
                "creator_id": "creator_003_future_only",
                "post_id": "future_after_cutoff",
                "published_at": pd.Timestamp("2019-07-05T00:00:00Z"),
                "text": "Future creator",
                "topic": "fitness",
                "views": 50_000_000,
                "likes": 5_000_000,
                "comments": np.nan,
                "followers": 5_000_000,
                "stats_recorded_at": pd.Timestamp("2019-07-06T00:00:00Z"),
            },
        ]
    )
    extended = pd.concat([posts, future_rows], ignore_index=True)
    ext_preds = predict(
        as_of="2019-07-01",
        topics=["skincare", "sunscreen", "fitness"],
        artifacts_dir=art_dir,
        output_path=tmp_path / "predictions_ext.csv",
        posts_df=extended,
    )
    pd.testing.assert_frame_equal(base_preds, ext_preds)


def test_build_future_features_fills_caption_and_weekday_from_creator_history_only() -> None:
    posts = _make_sample_posts()
    feat = build_future_feature_rows(
        history_posts=posts,
        as_of_ts=pd.Timestamp("2019-07-01T00:00:00Z"),
        topics=["skincare", "fitness"],
    )
    c1_skin = feat[(feat["creator_id"] == "creator_001") & (feat["topic"] == "skincare")].iloc[0]
    c2_fit = feat[(feat["creator_id"] == "creator_002") & (feat["topic"] == "fitness")].iloc[0]

    assert c1_skin["n_past_posts"] == 6
    assert c1_skin["prev_same_topic_count"] == 4
    assert c2_fit["n_past_posts"] == 4
    assert c2_fit["prev_same_topic_count"] == 4
    assert c1_skin["text_char_len"] != c2_fit["text_char_len"]
    assert 0 <= c1_skin["weekday"] <= 6
    assert c1_skin["is_weekend"] == (1.0 if c1_skin["weekday"] >= 5 else 0.0)
    assert c1_skin["text_has_question"] == pytest.approx(0.5)  # 3 of 6 posts have '?'
    assert c2_fit["text_has_question"] == pytest.approx(0.0)

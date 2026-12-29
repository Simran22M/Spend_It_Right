"""Unit tests for model/evaluate.py (mocked LLM, synthetic data, no live calls)."""

from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from model.evaluate import run_evaluation


def _make_synthetic_dataset(tmp_path: Path) -> tuple[Path, Path]:
    rng = np.random.default_rng(11)
    base = pd.Timestamp("2018-01-01T00:00:00Z")
    topics = ["skincare", "sunscreen", "fitness"]
    rows = []
    # Span across train, val, and test (including 2018-10-01 to 2019-05-01).
    for i in range(180):
        ts = base + pd.Timedelta(days=i * 3)
        cid = f"creator_{i % 6:03d}"
        rows.append(
            {
                "creator_id": cid,
                "post_id": f"post_{i:04d}",
                "published_at": ts.isoformat(),
                "text": "Tip about skincare!" if i % 2 == 0 else "Daily workout?",
                "topic": topics[i % 3],
                "views": int(rng.integers(5_000, 60_000)),
                "likes": int(rng.integers(100, 3_000)),
                "comments": np.nan,
                "followers": 100_000 + (i % 6) * 50_000,
                "stats_recorded_at": (ts + pd.Timedelta(days=600)).isoformat(),
            }
        )
    csv_path = tmp_path / "posts.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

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
    x = pd.DataFrame({c: rng.normal(size=45).astype(np.float32) for c in num_cols})
    x["topic"] = pd.Categorical([topics[i % 3] for i in range(45)], categories=topics)
    y = rng.normal(scale=0.3, size=45)
    ds = lgb.Dataset(x, label=y, categorical_feature=cat_cols, params={"verbose": -1})
    for label, alpha in (("q10", 0.1), ("q50", 0.5), ("q90", 0.9)):
        b = lgb.train(
            {"objective": "quantile", "alpha": alpha, "num_leaves": 4, "min_data_in_leaf": 5, "verbose": -1},
            ds,
            num_boost_round=5,
        )
        b.save_model(str(art_dir / f"lgbm_{label}.txt"))

    meta = {
        "smoothing": 1.0,
        "median_window": 10,
        "recent_avg_window": 10,
        "split": {"train_frac": 0.50, "val_frac": 0.20, "test_frac": 0.30, "val_end": "2019-01-15T00:00:00Z"},
        "features": {"numeric": num_cols, "categorical": cat_cols, "categories": {"topic": topics}},
    }
    cal = {"method": "asymmetric_two_sided_cqr", "q_lo": 0.2, "q_hi": 0.05}
    (art_dir / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    (art_dir / "calibration.json").write_text(json.dumps(cal), encoding="utf-8")
    return csv_path, art_dir


def test_run_evaluation_executes_all_four_checks_and_caches_llm(tmp_path: Path) -> None:
    csv_path, art_dir = _make_synthetic_dataset(tmp_path)
    cache_path = tmp_path / "llm_test_cache.jsonl"
    results_path = tmp_path / "eval_results.json"
    plan_results_path = tmp_path / "plan_results.json"

    calls = 0

    def fake_llm(prompt: str) -> str:
        nonlocal calls
        calls += 1
        assert "creator_" not in prompt
        return '{"predicted_views": 25000}'

    # Pick a start date strictly inside the synthetic test period.
    res1 = run_evaluation(
        input_path=csv_path,
        artifacts_dir=art_dir,
        llm_cache_path=cache_path,
        results_path=results_path,
        plan_results_path=plan_results_path,
        llm_sample_size=5,
        seed=42,
        llm_delay=0.0,
        start_dates=["2019-03-01"],
        price_formulas=["blended", "cpm", "followers"],
        budget=200_000.0,
        horizon_days=30,
        llm_fn=fake_llm,
        sleep_fn=lambda _: None,
    )
    assert calls == 5
    assert res1["check_1_later_post_test"]["models"]["lgbm_p50"]["mae_log_views"] >= 0.0
    assert res1["check_2_llm_test_sample"]["n_answered"] == 5
    cal_stats = res1["check_3_interval_test"]["calibrated"]
    assert 0.0 <= cal_stats["in_interval_80"] <= 1.0
    assert res1["check_4_plan_test"]["audit_use_llm"] is False
    assert res1["check_4_plan_test"]["summary"]["total_runs"] == 3
    assert results_path.exists()

    # Second run reuses LLM cache completely (0 new calls).
    res2 = run_evaluation(
        input_path=csv_path,
        artifacts_dir=art_dir,
        llm_cache_path=cache_path,
        results_path=results_path,
        plan_results_path=plan_results_path,
        llm_sample_size=5,
        seed=42,
        llm_delay=0.0,
        start_dates=["2019-03-01"],
        price_formulas=["blended", "cpm", "followers"],
        budget=200_000.0,
        horizon_days=30,
        llm_fn=fake_llm,
        sleep_fn=lambda _: None,
    )
    assert calls == 5
    assert res2["check_2_llm_test_sample"]["n_cached"] == 5
    assert res2["check_2_llm_test_sample"]["n_new_calls"] == 0

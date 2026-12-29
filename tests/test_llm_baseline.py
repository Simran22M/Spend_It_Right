"""Unit tests for model/llm_baseline.py (no live API calls)."""

from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from model.llm_baseline import (
    build_prompt,
    compute_comparison,
    load_cache,
    parse_predicted_views,
    run_llm_baseline,
    select_validation_sample,
)


def _make_fake_artifacts(tmp_path: Path, feature_cols: list[str]) -> Path:
    art_dir = tmp_path / "artifacts"
    art_dir.mkdir()
    num_cols = [c for c in feature_cols if c != "topic"]
    cat_cols = ["topic"] if "topic" in feature_cols else []
    rng = np.random.default_rng(7)
    x = pd.DataFrame(
        {c: rng.normal(size=40).astype(np.float32) for c in num_cols}
    )
    if cat_cols:
        x["topic"] = pd.Categorical(["skincare"] * 40, categories=["skincare", "fitness"])
    y = rng.normal(scale=0.1, size=40)
    ds = lgb.Dataset(x, label=y, categorical_feature=cat_cols, params={"verbose": -1})
    booster = lgb.train(
        {"objective": "quantile", "alpha": 0.5, "num_leaves": 4, "min_data_in_leaf": 5, "verbose": -1},
        ds,
        num_boost_round=5,
    )
    booster.save_model(str(art_dir / "lgbm_q50.txt"))
    meta = {
        "smoothing": 1.0,
        "features": {
            "numeric": num_cols,
            "categorical": cat_cols,
            "categories": {"topic": ["skincare", "fitness"]} if cat_cols else {},
        },
    }
    (art_dir / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    return art_dir


def _make_posts_csv(tmp_path: Path, n_rows: int = 80) -> Path:
    rng = np.random.default_rng(12)
    base = pd.Timestamp("2026-01-01T00:00:00Z")
    rows = []
    for i in range(n_rows):
        ts = base + pd.Timedelta(days=i)
        rows.append(
            {
                "creator_id": f"SECRET_CREATOR_{i % 3}",
                "post_id": f"post_{i:04d}",
                "published_at": ts.isoformat(),
                "text": "SECRET RAW CAPTION WITH @handle https://example.com",
                "topic": "skincare" if i % 2 == 0 else "fitness",
                "views": int(rng.integers(5_000, 50_000)),
                "likes": int(rng.integers(100, 2_000)),
                "comments": np.nan,
                "followers": 999_999,
                "stats_recorded_at": (ts + pd.Timedelta(days=30)).isoformat(),
            }
        )
    csv_path = tmp_path / "posts.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    return csv_path


def test_build_prompt_excludes_creator_id_raw_text_and_actuals() -> None:
    row = pd.Series(
        {
            "creator_id": "SECRET_CREATOR_999",
            "post_id": "post_9999",
            "text": "PRIVATE CAPTION @alice",
            "views": 777_777,
            "likes": 88_888,
            "comments": np.nan,
            "followers": 555_555,
            "target": 1.2345,
            "topic": "skincare",
            "weekday": 2,
            "is_weekend": 0.0,
            "prev_views_median_10": 12000.0,
            "prev_likes_mean_10": np.nan,
        }
    )
    prompt = build_prompt(
        row, ["topic", "weekday", "is_weekend", "prev_views_median_10", "prev_likes_mean_10"]
    )
    assert "SECRET_CREATOR_999" not in prompt
    assert "post_9999" not in prompt
    assert "PRIVATE CAPTION" not in prompt
    assert "777777" not in prompt and "777,777" not in prompt
    assert "88888" not in prompt
    assert "555555" not in prompt
    assert "1.2345" not in prompt
    assert "topic: skincare" in prompt
    assert "weekday: 2 (Wednesday)" in prompt
    assert "prev_likes_mean_10: missing" in prompt

    with pytest.raises(ValueError, match="forbidden"):
        build_prompt(row, ["creator_id", "topic"])
    with pytest.raises(ValueError, match="forbidden"):
        build_prompt(row, ["views", "topic"])


def test_parse_predicted_views_variants_and_rejections() -> None:
    assert parse_predicted_views('{"predicted_views": 12500}') == pytest.approx(12500.0)
    assert parse_predicted_views('```json\n{"predicted_views": "1,234.5"}\n```') == pytest.approx(1234.5)
    assert parse_predicted_views("42,000") == pytest.approx(42000.0)
    assert parse_predicted_views("0") == pytest.approx(0.0)

    for bad in ("", "I think maybe 1000 views", '{"other": 5}', '{"predicted_views": -5}', '{"predicted_views": true}', "NaN"):
        with pytest.raises(ValueError):
            parse_predicted_views(bad)


def test_select_validation_sample_is_deterministic() -> None:
    val = pd.DataFrame(
        {
            "post_id": [f"p_{i:03d}" for i in range(100)],
            "target": np.linspace(-1, 1, 100),
            "views": np.arange(100, 200),
        }
    )
    s1 = select_validation_sample(val, sample_size=50, seed=42)
    s2 = select_validation_sample(val.sample(frac=1.0, random_state=99), sample_size=50, seed=42)
    assert len(s1) == 50
    assert s1["post_id"].tolist() == s2["post_id"].tolist()


def test_run_llm_baseline_caches_resumes_and_handles_errors(tmp_path: Path) -> None:
    csv_path = _make_posts_csv(tmp_path, n_rows=80)
    feature_cols = ["prev_views_median_10", "prev_views_mean_10", "n_past_posts", "weekday", "topic"]
    art_dir = _make_fake_artifacts(tmp_path, feature_cols)
    cache_path = tmp_path / "cache.jsonl"
    results_path = tmp_path / "results.json"

    calls: list[str] = []
    sleeps: list[float] = []

    def fake_llm_first(prompt: str) -> str:
        calls.append(prompt)
        # Verify no secret creator/actual values leaked.
        assert "SECRET_CREATOR" not in prompt
        assert "SECRET RAW CAPTION" not in prompt
        if len(calls) == 2:
            raise ValueError("simulated bad reply")
        if len(calls) == 3:
            return "not a number at all"
        return '{"predicted_views": 15000}'

    res1 = run_llm_baseline(
        input_path=csv_path,
        artifacts_dir=art_dir,
        cache_path=cache_path,
        results_path=results_path,
        sample_size=5,
        seed=42,
        delay_seconds=3.0,
        max_retries=0,
        llm_fn=fake_llm_first,
        sleep_fn=sleeps.append,
    )
    assert res1["n_answered"] == 3
    assert res1["n_errors"] == 2
    assert res1["n_new_calls"] == 5
    assert len(sleeps) == 4  # waited between the 5 live calls
    assert len(res1["comparison"]["models"]) == 4

    # Ensure cache contains no creator IDs or raw captions.
    cache_text = cache_path.read_text(encoding="utf-8")
    assert "SECRET_CREATOR" not in cache_text
    assert "SECRET RAW CAPTION" not in cache_text

    # Second run resumes: skips the 3 cached OK answers and retries only the 2 errors.
    calls_second: list[str] = []

    def fake_llm_resume(prompt: str) -> str:
        calls_second.append(prompt)
        return '{"predicted_views": 16000}'

    res2 = run_llm_baseline(
        input_path=csv_path,
        artifacts_dir=art_dir,
        cache_path=cache_path,
        results_path=results_path,
        sample_size=5,
        seed=42,
        delay_seconds=3.0,
        max_retries=0,
        llm_fn=fake_llm_resume,
        sleep_fn=sleeps.append,
    )
    assert res2["n_cached"] == 3
    assert res2["n_new_calls"] == 2
    assert res2["n_answered"] == 5
    assert res2["n_errors"] == 0
    assert len(calls_second) == 2
    assert len(load_cache(cache_path)) == 5


def test_compute_comparison_aligns_on_exact_answered_rows() -> None:
    df = pd.DataFrame(
        {
            "post_id": ["p1", "p2"],
            "creator_id": ["c1", "c2"],
            "published_at": pd.to_datetime(["2026-01-01T00:00:00Z", "2026-01-02T00:00:00Z"]),
            "views": [1000.0, 2000.0],
            "prev_views_median_10": [1000.0, 2000.0],
            "recent_avg_views": [1200.0, 2400.0],
        }
    )
    comp = compute_comparison(
        df,
        llm_pred_views=np.array([1000.0, 2000.0]),
        lgbm_pred_log_views=np.log1p(np.array([1000.0, 2000.0])),
    )
    assert comp["n_answered"] == 2
    by_name = {m["model"]: m for m in comp["models"]}
    assert by_name["LLM baseline"]["mae_log_views"] == pytest.approx(0.0)
    assert by_name["LightGBM p50"]["mae_log_views"] == pytest.approx(0.0)
    assert by_name["Prev-10 median"]["mae_log_views"] == pytest.approx(0.0)
    assert by_name["Baseline 1 (recent mean)"]["mae_log_views"] > 0.0

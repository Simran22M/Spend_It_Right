"""One-command reproducible test-set evaluation for Spend It Right (no retuning).

Loads saved LightGBM quantile boosters (q10, q50, q90) and validation-only
conformal calibration (``calibration.json``) and runs all four final checks:
  1. Later-post test on the held-out test set: LightGBM p50 vs previous-10
     median and Baseline 1 (recent 10-post mean), including p50 bias and slice
     error breakdowns (creator size, topic, history length).
  2. Zero-shot LLM baseline on a fixed random sample of 50 test posts (cached
     in ``model/artifacts/llm_test_cache.jsonl`` so reruns resume with 0 extra
     calls), compared on the exact same answered posts with all methods.
  3. Coverage, tail rates, width, pinball losses, and crossings of the 80%
     interval (raw vs conformal-calibrated) on the test set.
  4. Test-period plan backtest (``make_plan`` balanced vs most-followed under
     identical budget, prices, and limits; ``audit`` run with ``use_llm=False``).

Saves all numbers to ``model/artifacts/evaluate_results.json`` (never
overwrites ``docs/report_results.md`` so narrative notes stay preserved).

Usage:
    python -m model.evaluate --input data/processed/posts.csv
"""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd

from agents.audit import DEFAULT_CACHE_PATH as DEFAULT_AUDIT_CACHE_PATH
from model.baseline import pinball_loss, predict_recent_average
from model.calibrate import apply_conformal_offsets
from model.config import (
    MEDIAN_WINDOW,
    RANDOM_SEED,
    REAL_DATA_PATH,
    RECENT_AVG_WINDOW,
    TARGET_SMOOTHING,
    TRAIN_FRAC,
    VAL_FRAC,
    resolve_input_path,
)
from model.features import audit_post_publish_fields, build_features, load_posts, split_by_date
from model.llm_baseline import (
    DEFAULT_DELAY_SECONDS,
    DEFAULT_MAX_RETRIES,
    DEFAULT_SAMPLE_SIZE,
    append_cache,
    build_prompt,
    call_with_retry,
    compute_comparison,
    load_cache,
    make_cache_key,
    parse_predicted_views,
)
from model.plan_test import (
    DEFAULT_BUDGET_INR,
    DEFAULT_HORIZON_DAYS,
    DEFAULT_PRICE_FORMULAS,
    DEFAULT_START_DATES,
    run_plan_backtest,
)
from planner.plan import (
    DEFAULT_MAX_CREATOR_SHARE,
    DEFAULT_MAX_POSTS_PER_CREATOR,
    DEFAULT_RISK_PENALTY,
    DEFAULT_WIDE_RANGE_THRESHOLD,
)
from model.train_lgbm import (
    DEFAULT_OUTPUT_DIR,
    _bucket_creator_size,
    _bucket_history_len,
    _slice_comparison_table,
    prepare_matrix,
    target_to_views,
)
from shared.llm import call_llm

DEFAULT_LLM_TEST_CACHE = DEFAULT_OUTPUT_DIR / "llm_test_cache.jsonl"
DEFAULT_EVAL_RESULTS_PATH = DEFAULT_OUTPUT_DIR / "evaluate_results.json"
DEFAULT_PLAN_RESULTS_PATH = DEFAULT_OUTPUT_DIR / "plan_test_results.json"


def _point_metrics(y_lv: np.ndarray, p_lv: np.ndarray) -> dict[str, float]:
    diff = p_lv - y_lv  # positive = over-prediction
    return {
        "mae_log_views": float(np.mean(np.abs(diff))),
        "rmse_log_views": float(np.sqrt(np.mean(diff ** 2))),
        "pinball_q50_log_views": pinball_loss(y_lv, p_lv, 0.5),
        "mean_bias_pred_minus_actual": float(np.mean(diff)),
        "median_bias_pred_minus_actual": float(np.median(diff)),
        "p_actual_le_pred": float(np.mean(y_lv <= p_lv)),
    }


def _interval_stats(
    y_lv: np.ndarray,
    lo_lv: np.ndarray,
    mid_lv: np.ndarray,
    hi_lv: np.ndarray,
) -> dict[str, float]:
    width = hi_lv - lo_lv
    return {
        "below_low": float(np.mean(y_lv < lo_lv)),
        "below_p50": float(np.mean(y_lv <= mid_lv)),
        "above_high": float(np.mean(y_lv > hi_lv)),
        "in_interval_80": float(np.mean((y_lv >= lo_lv) & (y_lv <= hi_lv))),
        "mean_width_log_views": float(np.mean(width)),
        "median_width_log_views": float(np.median(width)),
        "pinball_q10": pinball_loss(y_lv, lo_lv, 0.1),
        "pinball_q50": pinball_loss(y_lv, mid_lv, 0.5),
        "pinball_q90": pinball_loss(y_lv, hi_lv, 0.9),
    }


def _select_test_sample(
    test_df: pd.DataFrame,
    sample_size: int,
    seed: int,
) -> pd.DataFrame:
    eligible = test_df.sort_values("post_id", kind="mergesort").reset_index(drop=True)
    if eligible.empty:
        raise ValueError("No valid test rows available for LLM baseline sampling.")
    k = min(sample_size, len(eligible))
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(eligible), size=k, replace=False))
    return eligible.iloc[idx].reset_index(drop=True)


def _run_llm_on_test_sample(
    sample_df: pd.DataFrame,
    feature_cols: list[str],
    lgbm_lv_sample: np.ndarray,
    cache_path: Path,
    delay_seconds: float,
    max_retries: int,
    llm_fn: Callable[[str], str],
    sleep_fn: Callable[[float], None],
    skip_llm_calls: bool,
) -> dict[str, Any]:
    model_tag = (
        f"{os.getenv('LLM_PROVIDER', 'gemini').strip().lower()}:"
        f"{os.getenv('LLM_MODEL', 'default').strip()}"
    )
    cache = load_cache(cache_path)

    answered_idx: list[int] = []
    answered_views: list[float] = []
    n_cached = 0
    n_new = 0
    n_errors = 0
    n_pending = 0
    stopped_early: str | None = None
    made_call = False

    for i in range(len(sample_df)):
        row = sample_df.iloc[i]
        prompt = build_prompt(row, feature_cols)
        key = make_cache_key(str(row["post_id"]), prompt, model_tag)

        existing = cache.get(key)
        if existing is not None and existing.get("status") == "ok" and existing.get("pred_views") is not None:
            answered_idx.append(i)
            answered_views.append(float(existing["pred_views"]))
            n_cached += 1
            continue

        if skip_llm_calls or stopped_early is not None:
            n_pending += 1
            continue

        if made_call and delay_seconds > 0:
            sleep_fn(delay_seconds)

        print(f"  [LLM test {i + 1}/{len(sample_df)}] Calling LLM...", end=" ", flush=True)
        reply, err, should_stop = call_with_retry(
            prompt, llm_fn=llm_fn, max_retries=max_retries
        )
        made_call = True
        n_new += 1
        now_iso = datetime.now(timezone.utc).isoformat()

        if err is not None:
            entry = {
                "cache_key": key,
                "status": "error",
                "pred_views": None,
                "raw_reply": None,
                "error": err[:300],
                "timestamp": now_iso,
            }
            append_cache(cache_path, entry)
            cache[key] = entry
            n_errors += 1
            print(f"ERROR ({err[:90]})")
            if should_stop:
                stopped_early = err[:300]
                print(f"  Stopping early: {stopped_early}")
            continue

        try:
            pred_val = parse_predicted_views(reply or "")
        except ValueError as exc:
            entry = {
                "cache_key": key,
                "status": "error",
                "pred_views": None,
                "raw_reply": (reply or "")[:200],
                "error": f"ParseError: {exc}",
                "timestamp": now_iso,
            }
            append_cache(cache_path, entry)
            cache[key] = entry
            n_errors += 1
            print(f"PARSE ERROR ({exc})")
            continue

        entry = {
            "cache_key": key,
            "status": "ok",
            "pred_views": pred_val,
            "raw_reply": (reply or "")[:200],
            "error": None,
            "timestamp": now_iso,
        }
        append_cache(cache_path, entry)
        cache[key] = entry
        answered_idx.append(i)
        answered_views.append(pred_val)
        print(f"OK (pred={pred_val:,.0f})")

    answered_df = sample_df.iloc[answered_idx].reset_index(drop=True)
    comparison = compute_comparison(
        answered_df=answered_df,
        llm_pred_views=np.asarray(answered_views, dtype=np.float64),
        lgbm_pred_log_views=lgbm_lv_sample[answered_idx],
    )
    return {
        "model_tag": model_tag,
        "cache_path": str(cache_path),
        "sample_size": int(len(sample_df)),
        "n_answered": int(comparison["n_answered"]),
        "n_cached": int(n_cached),
        "n_new_calls": int(n_new),
        "n_errors": int(n_errors),
        "n_pending": int(n_pending),
        "stopped_early_reason": stopped_early,
        "comparison": comparison,
    }


def run_evaluation(
    input_path: Path = REAL_DATA_PATH,
    artifacts_dir: Path = DEFAULT_OUTPUT_DIR,
    llm_cache_path: Path = DEFAULT_LLM_TEST_CACHE,
    results_path: Path = DEFAULT_EVAL_RESULTS_PATH,
    plan_results_path: Path = DEFAULT_PLAN_RESULTS_PATH,
    llm_sample_size: int = DEFAULT_SAMPLE_SIZE,
    seed: int = RANDOM_SEED,
    llm_delay: float = DEFAULT_DELAY_SECONDS,
    max_retries: int = DEFAULT_MAX_RETRIES,
    start_dates: Sequence[str] = DEFAULT_START_DATES,
    price_formulas: Sequence[str] = DEFAULT_PRICE_FORMULAS,
    budget: float = DEFAULT_BUDGET_INR,
    horizon_days: int = DEFAULT_HORIZON_DAYS,
    skip_llm_calls: bool = False,
    llm_fn: Callable[[str], str] = call_llm,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Execute all four reproducible evaluation checks using saved models only."""
    t_start = time.perf_counter()
    meta_path = artifacts_dir / "metadata.json"
    cal_path = artifacts_dir / "calibration.json"
    if not meta_path.exists() or not cal_path.exists():
        raise FileNotFoundError(
            f"Missing saved artifacts in {artifacts_dir}. Run train_lgbm and calibrate first."
        )

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    cal = json.loads(cal_path.read_text(encoding="utf-8"))

    num_cols: list[str] = meta["features"]["numeric"]
    cat_cols: list[str] = meta["features"]["categorical"]
    categories: dict[str, list[str]] = meta["features"]["categories"]
    feature_cols = num_cols + cat_cols
    smoothing = float(meta.get("smoothing", TARGET_SMOOTHING))
    train_frac = float(meta["split"].get("train_frac", TRAIN_FRAC))
    val_frac = float(meta["split"].get("val_frac", VAL_FRAC))
    q_lo = float(cal["q_lo"])
    q_hi = float(cal["q_hi"])

    posts = load_posts(input_path)
    audit = audit_post_publish_fields(posts, window=int(meta.get("median_window", MEDIAN_WINDOW)))
    featured = build_features(
        posts,
        median_window=int(meta.get("median_window", MEDIAN_WINDOW)),
        recent_avg_window=int(meta.get("recent_avg_window", RECENT_AVG_WINDOW)),
        smoothing=smoothing,
        include_followers=False,
    )
    split = split_by_date(featured, train_frac=train_frac, val_frac=val_frac)
    test_raw = split.test
    val_end = split.val_end
    train_end = split.train_end

    # Confirm no overlap between val and test.
    assert split.val["published_at"].max() < test_raw["published_at"].min()

    test_df = test_raw[test_raw["target"].notna() & test_raw["views"].notna()].copy()
    x_test = prepare_matrix(test_df, num_cols, cat_cols, categories)
    prev_med = test_df["prev_views_median_10"].to_numpy(dtype=np.float64)
    y_views = test_df["views"].to_numpy(dtype=np.float64)
    y_lv = np.log1p(np.maximum(y_views, 0.0))

    raw_q10 = lgb.Booster(model_file=str(artifacts_dir / "lgbm_q10.txt")).predict(x_test)
    raw_q50 = lgb.Booster(model_file=str(artifacts_dir / "lgbm_q50.txt")).predict(x_test)
    raw_q90 = lgb.Booster(model_file=str(artifacts_dir / "lgbm_q90.txt")).predict(x_test)

    cross_10_50 = int(np.sum(raw_q10 > raw_q50))
    cross_50_90 = int(np.sum(raw_q50 > raw_q90))
    cross_any = int(np.sum((raw_q10 > raw_q50) | (raw_q50 > raw_q90)))

    def _to_lv(q_arr: np.ndarray) -> np.ndarray:
        return np.log1p(target_to_views(q_arr, prev_med, smoothing=smoothing))

    # --- Check 1: Later-post test on full test set ---
    lgbm_p50_lv = _to_lv(raw_q50)
    med10_lv = np.log1p(np.maximum(prev_med, 0.0))
    b1_lv = predict_recent_average(test_df, smoothing=smoothing)["pred_log_views"].to_numpy(
        dtype=np.float64
    )

    check1_models = {
        "lgbm_p50": _point_metrics(y_lv, lgbm_p50_lv),
        "prev_10_median": _point_metrics(y_lv, med10_lv),
        "baseline_1_recent_mean": _point_metrics(y_lv, b1_lv),
    }

    slice_df = pd.DataFrame(
        {
            "y_log_views": y_lv,
            "lgbm_p50_log_views": lgbm_p50_lv,
            "b1_log_views": b1_lv,
            "med10_log_views": med10_lv,
            "creator_size": _bucket_creator_size(test_df["prev_views_median_10"]),
            "topic": test_df["topic"].astype(str),
            "history_len": _bucket_history_len(test_df["n_past_posts"]),
        },
        index=test_df.index,
    )
    by_size = _slice_comparison_table(
        slice_df, "creator_size", group_order=["<1k", "1k-5k", "5k-20k", "20k-100k", ">=100k"]
    )
    by_topic = sorted(
        _slice_comparison_table(slice_df, "topic"),
        key=lambda r: r["diff_vs_med10"],
        reverse=True,
    )
    by_history = _slice_comparison_table(
        slice_df, "history_len", group_order=["1-9", "10-49", "50-199", "200-499", "500+"]
    )

    # --- Check 3: Coverage and width of the 80% range on test ---
    raw_lo, raw_mid, raw_hi = apply_conformal_offsets(raw_q10, raw_q50, raw_q90, 0.0, 0.0)
    cal_lo, cal_mid, cal_hi = apply_conformal_offsets(raw_q10, raw_q50, raw_q90, q_lo, q_hi)
    assert np.all(cal_lo <= cal_mid) and np.all(cal_mid <= cal_hi)

    check3_interval = {
        "calibration_offsets": {"q_lo": q_lo, "q_hi": q_hi, "method": cal.get("method")},
        "raw": _interval_stats(y_lv, _to_lv(raw_lo), _to_lv(raw_mid), _to_lv(raw_hi)),
        "calibrated": _interval_stats(y_lv, _to_lv(cal_lo), _to_lv(cal_mid), _to_lv(cal_hi)),
        "raw_quantile_crossings": {
            "p10_gt_p50": cross_10_50,
            "p50_gt_p90": cross_50_90,
            "any": cross_any,
            "total_rows": int(len(test_df)),
        },
    }

    # --- Check 2: LLM baseline on fixed 50-post test sample (cached) ---
    test_with_pred = test_df.copy()
    test_with_pred["_lgbm_p50_lv"] = lgbm_p50_lv
    sample_df = _select_test_sample(test_with_pred, sample_size=llm_sample_size, seed=seed)
    print(f"\n=== Check 2: LLM Baseline on {len(sample_df)} Test Posts (seed={seed}) ===")
    check2_llm = _run_llm_on_test_sample(
        sample_df=sample_df,
        feature_cols=feature_cols,
        lgbm_lv_sample=sample_df["_lgbm_p50_lv"].to_numpy(dtype=np.float64),
        cache_path=llm_cache_path,
        delay_seconds=llm_delay,
        max_retries=max_retries,
        llm_fn=llm_fn,
        sleep_fn=sleep_fn,
        skip_llm_calls=skip_llm_calls,
    )

    # --- Check 4: Plan test (audit without LLM) ---
    print("\n=== Check 4: Plan Backtest (audit use_llm=False) ===")
    check4_plan = run_plan_backtest(
        input_path=input_path,
        artifacts_dir=artifacts_dir,
        start_dates=start_dates,
        price_formulas=price_formulas,
        budget=budget,
        horizon_days=horizon_days,
        seed=seed,
        audit_use_llm=False,
        audit_cache_path=DEFAULT_AUDIT_CACHE_PATH,
        results_path=plan_results_path,
    )

    # Data-quality summary facts from the dataset (no creator IDs/text).
    n_comments_missing = int(posts["comments"].isna().sum()) if "comments" in posts.columns else len(posts)
    n_likes_missing = int(posts["likes"].isna().sum()) if "likes" in posts.columns else len(posts)
    n_followers_missing = int(posts["followers"].isna().sum()) if "followers" in posts.columns else len(posts)
    all_midnight_utc = bool(
        (posts["published_at"].dt.hour == 0).all()
        and (posts["published_at"].dt.minute == 0).all()
        and (posts["published_at"].dt.second == 0).all()
    )
    same_ts_pairs = int(posts.duplicated(subset=["creator_id", "published_at"]).sum())

    stats_min = None
    stats_max = None
    if "stats_recorded_at" in posts.columns and posts["stats_recorded_at"].notna().any():
        stats_min = posts["stats_recorded_at"].min().date().isoformat()
        stats_max = posts["stats_recorded_at"].max().date().isoformat()

    elapsed = time.perf_counter() - t_start
    payload: dict[str, Any] = {
        "input_path": str(input_path),
        "seed": seed,
        "planner_settings": {
            "risk_penalty": DEFAULT_RISK_PENALTY,
            "wide_range_threshold": DEFAULT_WIDE_RANGE_THRESHOLD,
            "max_creator_share": DEFAULT_MAX_CREATOR_SHARE,
            "max_posts_per_creator": DEFAULT_MAX_POSTS_PER_CREATOR,
        },
        "dataset": {
            "total_rows": int(len(posts)),
            "creators": int(posts["creator_id"].nunique()),
            "topics": int(posts["topic"].nunique()),
            "min_date": posts["published_at"].min().date().isoformat(),
            "max_date": posts["published_at"].max().date().isoformat(),
            "stats_recorded_at_min": stats_min,
            "stats_recorded_at_max": stats_max,
            "comments_missing": n_comments_missing,
            "likes_missing": n_likes_missing,
            "followers_missing": n_followers_missing,
            "followers_note": (
                f"Confirmed in data/clean.py: followers come from strictly before each post, "
                f"but are missing for {n_followers_missing}/{len(posts)} rows. "
                "Views and likes were recorded in Oct-Nov 2019."
            ),
            "all_timestamps_midnight_utc": all_midnight_utc,
            "same_creator_same_timestamp_pairs": same_ts_pairs,
            "own_stats_recorded_after_publish": int(audit.own_stats_recorded_after_publish),
            "rows_with_prior_posts": int(audit.rows_with_prior_posts),
            "rows_with_late_prior_stats_any": int(audit.rows_with_late_prior_stats_any),
            "rows_with_late_prior_stats_window": int(audit.rows_with_late_prior_stats_window),
        },
        "split": {
            "train_end": train_end.date().isoformat(),
            "val_end": val_end.date().isoformat(),
            "test_min_date": test_raw["published_at"].min().date().isoformat(),
            "test_max_date": test_raw["published_at"].max().date().isoformat(),
            "test_rows_total": int(len(test_raw)),
            "test_rows_evaluated": int(len(test_df)),
            "test_cold_start_skipped": int(len(test_raw) - len(test_df)),
        },
        "check_1_later_post_test": {
            "models": check1_models,
            "by_creator_size": by_size,
            "by_topic": by_topic,
            "by_history_len": by_history,
        },
        "check_2_llm_test_sample": check2_llm,
        "check_3_interval_test": check3_interval,
        "check_4_plan_test": check4_plan,
        "elapsed_seconds": round(elapsed, 2),
    }

    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n=== Check 1 Summary (Test Set) ===")
    for name, m in check1_models.items():
        print(
            f"  {name:<24s} MAE={m['mae_log_views']:.4f} RMSE={m['rmse_log_views']:.4f} "
            f"PB50={m['pinball_q50_log_views']:.4f} bias={m['mean_bias_pred_minus_actual']:+.4f} "
            f"P(y<=p)={m['p_actual_le_pred']:.3f}"
        )

    print("\n=== Check 3 Summary (80% Range on Test Set) ===")
    for k in ("raw", "calibrated"):
        s = check3_interval[k]
        print(
            f"  {k:<12s} P(y<lo)={s['below_low']:.3f} P(y<=p50)={s['below_p50']:.3f} "
            f"P(y>hi)={s['above_high']:.3f} cover80={s['in_interval_80']:.3f} "
            f"width={s['mean_width_log_views']:.3f} PB10={s['pinball_q10']:.4f} PB90={s['pinball_q90']:.4f}"
        )

    print(f"\nSaved full evaluation payload to {results_path} in {elapsed:.2f}s")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Reproduce all four final test-set evaluation checks with one command."
    )
    parser.add_argument("--input", type=str, default=str(REAL_DATA_PATH))
    parser.add_argument("--artifacts-dir", type=str, default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--llm-cache", type=str, default=str(DEFAULT_LLM_TEST_CACHE))
    parser.add_argument("--results-path", type=str, default=str(DEFAULT_EVAL_RESULTS_PATH))
    parser.add_argument("--llm-sample-size", type=int, default=DEFAULT_SAMPLE_SIZE)
    parser.add_argument("--llm-delay", type=float, default=DEFAULT_DELAY_SECONDS)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument(
        "--skip-llm-calls",
        action="store_true",
        help="Use cached LLM answers only without making new API calls.",
    )
    args = parser.parse_args(argv)

    run_evaluation(
        input_path=resolve_input_path(args.input),
        artifacts_dir=Path(args.artifacts_dir),
        llm_cache_path=Path(args.llm_cache),
        results_path=Path(args.results_path),
        llm_sample_size=args.llm_sample_size,
        seed=args.seed,
        llm_delay=args.llm_delay,
        skip_llm_calls=args.skip_llm_calls,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

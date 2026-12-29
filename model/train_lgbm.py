"""Train, tune (on validation only), evaluate, and save LightGBM quantile models.

Trains three quantile regressors (p10, p50, p90) for the log-ratio target:
    target = log((views + smoothing) / (prev_views_median_10 + smoothing))

Guardrails:
- Uses chronological split from ``model.features.split_by_date``.
- Immediately discards ``split.test`` — test is never inspected or scored.
- Drops ``hour``, comment features, and any column that is all-empty or constant
  on the training split (``followers`` is already excluded by default).
- Fixed seeds and deterministic settings for reproducible training.
- Saves native LightGBM text boosters and JSON metadata only (no creator IDs,
  names, handles, raw text, or test metrics).

Usage:
    python -m model.train_lgbm --input data/processed/posts.csv
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from model.baseline import pinball_loss, predict_recent_average
from model.config import (
    MEDIAN_WINDOW,
    RANDOM_SEED,
    REAL_DATA_PATH,
    RECENT_AVG_WINDOW,
    TARGET_SMOOTHING,
    TEST_FRAC,
    TRAIN_FRAC,
    VAL_FRAC,
    is_fake_sample_path,
    resolve_input_path,
)
from model.features import (
    CATEGORICAL_FEATURES,
    DEFAULT_NUMERIC_FEATURES,
    audit_post_publish_fields,
    build_features,
    load_posts,
    split_by_date,
)

QUANTILES: tuple[float, ...] = (0.1, 0.5, 0.9)
QUANTILE_LABELS: dict[float, str] = {0.1: "q10", 0.5: "q50", 0.9: "q90"}

# Explicitly drop hour (constant date-only timestamps) and comment features (all empty).
EXPLICIT_DROP_FEATURES: tuple[str, ...] = (
    "hour",
    "prev_comments_mean_10",
    "prev_comment_rate_mean_10",
)

DEFAULT_OUTPUT_DIR = Path("model/artifacts")

# Small, fast tuning grid evaluated on validation pinball loss only.
PARAM_GRID: tuple[dict[str, Any], ...] = (
    {
        "num_leaves": 31,
        "min_child_samples": 100,
        "learning_rate": 0.05,
        "feature_fraction": 0.85,
        "bagging_fraction": 0.85,
        "bagging_freq": 1,
        "reg_lambda": 5.0,
    },
    {
        "num_leaves": 63,
        "min_child_samples": 100,
        "learning_rate": 0.05,
        "feature_fraction": 0.85,
        "bagging_fraction": 0.85,
        "bagging_freq": 1,
        "reg_lambda": 5.0,
    },
    {
        "num_leaves": 31,
        "min_child_samples": 200,
        "learning_rate": 0.05,
        "feature_fraction": 0.80,
        "bagging_fraction": 0.80,
        "bagging_freq": 1,
        "reg_lambda": 10.0,
    },
    {
        "num_leaves": 15,
        "min_child_samples": 150,
        "learning_rate": 0.05,
        "feature_fraction": 0.85,
        "bagging_fraction": 0.85,
        "bagging_freq": 1,
        "reg_lambda": 5.0,
    },
    {
        "num_leaves": 63,
        "min_child_samples": 250,
        "learning_rate": 0.03,
        "feature_fraction": 0.75,
        "bagging_fraction": 0.80,
        "bagging_freq": 1,
        "reg_lambda": 10.0,
    },
    {
        "num_leaves": 31,
        "min_child_samples": 50,
        "learning_rate": 0.03,
        "feature_fraction": 0.90,
        "bagging_fraction": 0.90,
        "bagging_freq": 1,
        "reg_lambda": 1.0,
    },
)


def select_features(
    train_df: pd.DataFrame,
) -> tuple[list[str], list[str], dict[str, str]]:
    """Select active numeric + categorical features using training data only.

    Returns ``(numeric_cols, categorical_cols, dropped_reasons)``.
    """
    dropped: dict[str, str] = {}
    numeric_cols: list[str] = []

    for col in DEFAULT_NUMERIC_FEATURES:
        if col in EXPLICIT_DROP_FEATURES:
            reason = (
                "explicitly dropped (constant/date-only)"
                if col == "hour"
                else "explicitly dropped (all empty)"
            )
            dropped[col] = reason
            continue
        series = train_df[col]
        if series.isna().all():
            dropped[col] = "all empty on train"
            continue
        if series.nunique(dropna=True) <= 1:
            dropped[col] = "constant on train"
            continue
        numeric_cols.append(col)

    categorical_cols: list[str] = []
    for col in CATEGORICAL_FEATURES:
        series = train_df[col]
        if series.isna().all():
            dropped[col] = "all empty on train"
            continue
        if series.nunique(dropna=True) <= 1:
            dropped[col] = "constant on train"
            continue
        categorical_cols.append(col)

    return numeric_cols, categorical_cols, dropped


def prepare_matrix(
    df: pd.DataFrame,
    numeric_cols: list[str],
    categorical_cols: list[str],
    categories: dict[str, list[str]],
) -> pd.DataFrame:
    """Build feature DataFrame with fixed categorical levels learned from train."""
    cols = numeric_cols + categorical_cols
    x = df[cols].copy()
    for col in numeric_cols:
        x[col] = pd.to_numeric(x[col], errors="coerce").astype(np.float32)
    for col in categorical_cols:
        x[col] = pd.Categorical(
            x[col].fillna("unknown").astype(str),
            categories=categories[col],
        )
    return x


def target_to_views(
    pred_target: np.ndarray,
    prev_median: np.ndarray,
    smoothing: float = TARGET_SMOOTHING,
) -> np.ndarray:
    """Convert log-ratio target predictions back into non-negative view counts."""
    # Clip exponent defensively to avoid inf on extreme synthetic outliers.
    ratio = np.exp(np.clip(pred_target, -30.0, 30.0))
    return np.maximum(0.0, (prev_median + smoothing) * ratio - smoothing)


def _base_lgb_params(alpha: float, seed: int, num_threads: int) -> dict[str, Any]:
    return {
        "objective": "quantile",
        "alpha": alpha,
        "metric": "quantile",
        "boosting_type": "gbdt",
        "seed": seed,
        "feature_fraction_seed": seed + 1,
        "bagging_seed": seed + 2,
        "data_random_seed": seed + 3,
        "deterministic": True,
        "force_col_wise": True,
        "feature_pre_filter": False,
        "num_threads": num_threads,
        "verbose": -1,
    }


def tune_quantile_model(
    alpha: float,
    dtrain: lgb.Dataset,
    dval: lgb.Dataset,
    y_val: np.ndarray,
    x_val: pd.DataFrame,
    seed: int = RANDOM_SEED,
    num_boost_round: int = 800,
    early_stopping_rounds: int = 50,
    num_threads: int = 4,
) -> tuple[lgb.Booster, dict[str, Any], int, float]:
    """Tune a single LightGBM quantile booster using validation pinball loss."""
    best_booster: lgb.Booster | None = None
    best_params: dict[str, Any] = {}
    best_iter = 0
    best_loss = float("inf")

    for cfg_idx, cfg in enumerate(PARAM_GRID):
        params = _base_lgb_params(alpha, seed=seed, num_threads=num_threads)
        params.update(cfg)

        booster = lgb.train(
            params,
            dtrain,
            num_boost_round=num_boost_round,
            valid_sets=[dval],
            callbacks=[lgb.early_stopping(early_stopping_rounds, verbose=False)],
        )
        iter_used = booster.best_iteration or booster.num_trees()
        pred = booster.predict(x_val, num_iteration=iter_used)
        loss = pinball_loss(y_val, pred, alpha)

        if loss < best_loss:
            best_loss = loss
            best_booster = booster
            best_params = params
            best_iter = iter_used

    assert best_booster is not None
    return best_booster, best_params, best_iter, best_loss


def _metrics_for_point_pred(
    y_log_views: np.ndarray,
    p_log_views: np.ndarray,
    y_target: np.ndarray,
    p_target: np.ndarray,
) -> dict[str, float]:
    return {
        "mae_log_views": float(np.mean(np.abs(y_log_views - p_log_views))),
        "rmse_log_views": float(np.sqrt(np.mean((y_log_views - p_log_views) ** 2))),
        "pinball_q50_log_views": pinball_loss(y_log_views, p_log_views, 0.5),
        "mae_target": float(np.mean(np.abs(y_target - p_target))),
        "pinball_q50_target": pinball_loss(y_target, p_target, 0.5),
    }


def _slice_comparison_table(
    eval_df: pd.DataFrame,
    group_col: str,
    group_order: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Compare LightGBM p50 vs Baseline 1 and prev-10 median per slice."""
    rows: list[dict[str, Any]] = []
    grouped = eval_df.groupby(group_col, observed=True, sort=False)
    keys = group_order if group_order is not None else sorted(grouped.groups.keys())

    for key in keys:
        if key not in grouped.groups:
            continue
        g = grouped.get_group(key)
        n = len(g)
        if n == 0:
            continue
        y_lv = g["y_log_views"].to_numpy()
        mae_lgbm = float(np.mean(np.abs(y_lv - g["lgbm_p50_log_views"].to_numpy())))
        mae_b1 = float(np.mean(np.abs(y_lv - g["b1_log_views"].to_numpy())))
        mae_med = float(np.mean(np.abs(y_lv - g["med10_log_views"].to_numpy())))
        rows.append(
            {
                "slice": str(key),
                "n": int(n),
                "mae_lgbm_p50": mae_lgbm,
                "mae_b1_mean10": mae_b1,
                "mae_prev_med10": mae_med,
                "diff_vs_b1": mae_lgbm - mae_b1,
                "diff_vs_med10": mae_lgbm - mae_med,
                "lgbm_pinball_q50": pinball_loss(y_lv, g["lgbm_p50_log_views"].to_numpy(), 0.5),
                "worse_than_med10": bool(mae_lgbm > mae_med),
                "worse_than_b1": bool(mae_lgbm > mae_b1),
            }
        )
    return rows


def _print_slice_table(title: str, rows: list[dict[str, Any]]) -> None:
    print(f"\n--- {title} (positive diff = LightGBM WORSE) ---")
    print(
        f"{'slice':<22s} {'n':>6s} {'lgbm_MAE':>9s} {'b1_MAE':>9s} {'med10_MAE':>10s} "
        f"{'vs_b1':>8s} {'vs_med10':>9s}"
    )
    for r in rows:
        flag = "  <-- worse" if r["worse_than_med10"] else ""
        print(
            f"{r['slice']:<22s} {r['n']:>6d} {r['mae_lgbm_p50']:>9.4f} "
            f"{r['mae_b1_mean10']:>9.4f} {r['mae_prev_med10']:>10.4f} "
            f"{r['diff_vs_b1']:>+8.4f} {r['diff_vs_med10']:>+9.4f}{flag}"
        )


def _bucket_creator_size(prev_median: pd.Series) -> pd.Categorical:
    bins = [-np.inf, 1_000, 5_000, 20_000, 100_000, np.inf]
    labels = ["<1k", "1k-5k", "5k-20k", "20k-100k", ">=100k"]
    return pd.cut(prev_median, bins=bins, labels=labels, right=False)


def _bucket_history_len(n_past_posts: pd.Series) -> pd.Categorical:
    bins = [0, 10, 50, 200, 500, np.inf]
    labels = ["1-9", "10-49", "50-199", "200-499", "500+"]
    return pd.cut(n_past_posts, bins=bins, labels=labels, right=False)


def train_and_evaluate(
    input_path: Path,
    output_dir: Path,
    seed: int = RANDOM_SEED,
    num_threads: int = 4,
    train_frac: float = TRAIN_FRAC,
    val_frac: float = VAL_FRAC,
) -> dict[str, Any]:
    """Run full train + validation-tuning + evaluation + artifact save pipeline."""
    t_start = time.perf_counter()
    np.random.seed(seed)

    posts = load_posts(input_path)
    is_fake = is_fake_sample_path(input_path)
    audit = audit_post_publish_fields(posts, window=MEDIAN_WINDOW)

    featured = build_features(
        posts,
        median_window=MEDIAN_WINDOW,
        recent_avg_window=RECENT_AVG_WINDOW,
        smoothing=TARGET_SMOOTHING,
        include_followers=False,
    )
    split = split_by_date(featured, train_frac=train_frac, val_frac=val_frac)
    train_end = split.train_end
    val_end = split.val_end
    train_raw = split.train
    val_raw = split.val
    test_row_count = len(split.test)
    # Explicitly discard test split so it is never read, inspected, or scored.
    del split

    # Sanity check: strict chronological separation between train and val.
    assert train_raw["published_at"].max() < val_raw["published_at"].min()

    train_df = train_raw[train_raw["target"].notna() & train_raw["views"].notna()].copy()
    val_df = val_raw[val_raw["target"].notna() & val_raw["views"].notna()].copy()

    numeric_cols, categorical_cols, dropped_features = select_features(train_df)
    feature_cols = numeric_cols + categorical_cols

    categories: dict[str, list[str]] = {
        col: sorted(train_df[col].fillna("unknown").astype(str).unique().tolist())
        for col in categorical_cols
    }

    x_train = prepare_matrix(train_df, numeric_cols, categorical_cols, categories)
    y_train = train_df["target"].to_numpy(dtype=np.float64)
    x_val = prepare_matrix(val_df, numeric_cols, categorical_cols, categories)
    y_val = val_df["target"].to_numpy(dtype=np.float64)

    dtrain = lgb.Dataset(
        x_train,
        label=y_train,
        categorical_feature=categorical_cols,
        params={"data_random_seed": seed + 3, "feature_pre_filter": False, "verbose": -1},
        free_raw_data=False,
    )
    dval = lgb.Dataset(
        x_val,
        label=y_val,
        reference=dtrain,
        categorical_feature=categorical_cols,
        params={"data_random_seed": seed + 3, "feature_pre_filter": False, "verbose": -1},
        free_raw_data=False,
    )

    print("=== Spend It Right: LightGBM Quantile Training (p10, p50, p90) ===")
    print(f"Input: {input_path}")
    if is_fake:
        print(
            "WARNING: FAKE SAMPLE DATA (shared/samples/) — smoke test only. "
            "Do NOT report as real results."
        )
    print(
        f"Train valid rows: {len(train_df)}/{len(train_raw)} (<= {train_end.isoformat()})"
    )
    print(
        f"Val valid rows:   {len(val_df)}/{len(val_raw)} "
        f"({train_end.isoformat()} < t <= {val_end.isoformat()})"
    )
    print(f"Test rows:        {test_row_count} (UNTOUCHED — discarded before training)")
    print(f"Active features ({len(feature_cols)}): {feature_cols}")
    print("Dropped features:")
    for col, reason in dropped_features.items():
        print(f"  - {col}: {reason}")
    if audit.followers_excluded_by_default:
        print("  - followers: excluded by default (recorded after publish)")

    output_dir.mkdir(parents=True, exist_ok=True)
    boosters: dict[str, lgb.Booster] = {}
    best_iters: dict[str, int] = {}
    best_configs: dict[str, dict[str, Any]] = {}
    train_target_preds: dict[str, np.ndarray] = {}
    val_target_preds_raw: dict[str, np.ndarray] = {}
    feature_importances: dict[str, list[dict[str, Any]]] = {}

    print("\n--- Tuning on Validation Pinball Loss (target log-ratio) ---")
    for alpha in QUANTILES:
        label = QUANTILE_LABELS[alpha]
        t0 = time.perf_counter()
        booster, params, best_iter, best_loss = tune_quantile_model(
            alpha=alpha,
            dtrain=dtrain,
            dval=dval,
            y_val=y_val,
            x_val=x_val,
            seed=seed,
            num_threads=num_threads,
        )
        elapsed = time.perf_counter() - t0
        boosters[label] = booster
        best_iters[label] = best_iter
        best_configs[label] = {
            k: v
            for k, v in params.items()
            if k
            in (
                "num_leaves",
                "min_child_samples",
                "learning_rate",
                "feature_fraction",
                "bagging_fraction",
                "bagging_freq",
                "reg_lambda",
                "seed",
            )
        }
        train_target_preds[label] = booster.predict(x_train, num_iteration=best_iter)
        val_target_preds_raw[label] = booster.predict(x_val, num_iteration=best_iter)

        # Save booster in native text format (portable, safe, compact).
        model_path = output_dir / f"lgbm_{label}.txt"
        booster.save_model(str(model_path), num_iteration=best_iter)

        gains = booster.feature_importance(importance_type="gain")
        gain_sum = float(np.sum(gains)) or 1.0
        imp = sorted(
            [
                {"feature": feat, "gain": float(g), "gain_share": float(g / gain_sum)}
                for feat, g in zip(feature_cols, gains)
            ],
            key=lambda item: item["gain"],
            reverse=True,
        )
        feature_importances[label] = imp

        tr_loss = pinball_loss(y_train, train_target_preds[label], alpha)
        print(
            f"  {label} (alpha={alpha:.1f}): val_pinball={best_loss:.4f} | "
            f"train_pinball={tr_loss:.4f} | best_iter={best_iter} | "
            f"leaves={params['num_leaves']} min_child={params['min_child_samples']} "
            f"lr={params['learning_rate']} reg_l2={params['reg_lambda']} | {elapsed:.2f}s"
        )

    # Check raw quantile crossings before sorting.
    raw_q10 = val_target_preds_raw["q10"]
    raw_q50 = val_target_preds_raw["q50"]
    raw_q90 = val_target_preds_raw["q90"]
    cross_10_50 = int(np.sum(raw_q10 > raw_q50))
    cross_50_90 = int(np.sum(raw_q50 > raw_q90))
    cross_any = int(np.sum((raw_q10 > raw_q50) | (raw_q50 > raw_q90)))

    # Convert predictions to views and log1p(views).
    prev_med_val = val_df["prev_views_median_10"].to_numpy(dtype=np.float64)
    y_views_val = val_df["views"].to_numpy(dtype=np.float64)
    y_log_views_val = np.log1p(np.maximum(y_views_val, 0.0))

    val_views_raw = {
        k: target_to_views(v, prev_med_val, smoothing=TARGET_SMOOTHING)
        for k, v in val_target_preds_raw.items()
    }
    val_log_views_raw = {
        k: np.log1p(np.maximum(v, 0.0)) for k, v in val_views_raw.items()
    }

    # Sorted (non-crossing) version for downstream interval metrics.
    stacked_target = np.sort(np.vstack([raw_q10, raw_q50, raw_q90]), axis=0)
    sorted_target = {"q10": stacked_target[0], "q50": stacked_target[1], "q90": stacked_target[2]}
    sorted_log_views = {
        k: np.log1p(target_to_views(v, prev_med_val, smoothing=TARGET_SMOOTHING))
        for k, v in sorted_target.items()
    }

    # Baselines on the exact same validation rows.
    b1_df = predict_recent_average(val_df, smoothing=TARGET_SMOOTHING)
    b1_log_views = b1_df["pred_log_views"].to_numpy(dtype=np.float64)
    b1_target = b1_df["pred_target"].to_numpy(dtype=np.float64)

    med10_log_views = np.log1p(np.maximum(prev_med_val, 0.0))
    med10_target = np.zeros_like(y_val)

    lgbm_p50_metrics = _metrics_for_point_pred(
        y_log_views_val, val_log_views_raw["q50"], y_val, raw_q50
    )
    b1_metrics = _metrics_for_point_pred(
        y_log_views_val, b1_log_views, y_val, b1_target
    )
    med10_metrics = _metrics_for_point_pred(
        y_log_views_val, med10_log_views, y_val, med10_target
    )

    quantile_metrics = {
        label: {
            "pinball_target_raw": pinball_loss(y_val, val_target_preds_raw[label], alpha),
            "pinball_log_views_raw": pinball_loss(
                y_log_views_val, val_log_views_raw[label], alpha
            ),
            "pinball_target_sorted": pinball_loss(y_val, sorted_target[label], alpha),
            "pinball_log_views_sorted": pinball_loss(
                y_log_views_val, sorted_log_views[label], alpha
            ),
        }
        for alpha, label in QUANTILE_LABELS.items()
    }

    # Calibration checks (raw and sorted intervals).
    coverage = {
        "raw_below_p10": float(np.mean(y_log_views_val < val_log_views_raw["q10"])),
        "raw_below_p50": float(np.mean(y_log_views_val <= val_log_views_raw["q50"])),
        "raw_below_p90": float(np.mean(y_log_views_val <= val_log_views_raw["q90"])),
        "raw_in_p10_p90": float(
            np.mean(
                (y_log_views_val >= val_log_views_raw["q10"])
                & (y_log_views_val <= val_log_views_raw["q90"])
            )
        ),
        "sorted_in_p10_p90": float(
            np.mean(
                (y_log_views_val >= sorted_log_views["q10"])
                & (y_log_views_val <= sorted_log_views["q90"])
            )
        ),
        "mean_interval_width_log_views": float(
            np.mean(sorted_log_views["q90"] - sorted_log_views["q10"])
        ),
        "median_interval_width_log_views": float(
            np.median(sorted_log_views["q90"] - sorted_log_views["q10"])
        ),
    }

    print("\n--- Validation Comparison (same 16,933 rows / all valid val rows) ---")
    print(f"Rows evaluated: {len(val_df)}")
    print(
        f"{'Model':<26s} {'MAE_log_views':>14s} {'RMSE_log_views':>15s} "
        f"{'Pinball_q50_lv':>15s} {'Pinball_q50_tgt':>16s}"
    )
    for name, m in (
        ("LightGBM p50 (raw)", lgbm_p50_metrics),
        ("Baseline 1 (recent mean)", b1_metrics),
        ("Prev-10 median (tgt=0)", med10_metrics),
    ):
        print(
            f"{name:<26s} {m['mae_log_views']:>14.4f} {m['rmse_log_views']:>15.4f} "
            f"{m['pinball_q50_log_views']:>15.4f} {m['pinball_q50_target']:>16.4f}"
        )

    print("\n--- LightGBM Quantile Pinball Losses (Validation) ---")
    for alpha, label in QUANTILE_LABELS.items():
        qm = quantile_metrics[label]
        print(
            f"  {label} (q={alpha:.1f}): "
            f"pinball_log_views={qm['pinball_log_views_raw']:.4f} (sorted={qm['pinball_log_views_sorted']:.4f}) | "
            f"pinball_target={qm['pinball_target_raw']:.4f} (sorted={qm['pinball_target_sorted']:.4f})"
        )

    print("\n--- Calibration & Quantile Crossings (Validation) ---")
    print(
        f"  P(y < p10) = {coverage['raw_below_p10']:.3f} (ideal 0.100) | "
        f"P(y <= p50) = {coverage['raw_below_p50']:.3f} (ideal 0.500) | "
        f"P(y <= p90) = {coverage['raw_below_p90']:.3f} (ideal 0.900)"
    )
    print(
        f"  80% interval coverage: raw={coverage['raw_in_p10_p90']:.3f}, "
        f"sorted={coverage['sorted_in_p10_p90']:.3f} (ideal 0.800)"
    )
    print(
        f"  Interval width (log1p views): mean={coverage['mean_interval_width_log_views']:.3f}, "
        f"median={coverage['median_interval_width_log_views']:.3f}"
    )
    print(
        f"  Raw quantile crossings: p10>p50={cross_10_50}, p50>p90={cross_50_90}, "
        f"any={cross_any}/{len(val_df)} ({100.0 * cross_any / len(val_df):.2f}%)"
    )

    # Error breakdown tables.
    eval_df = pd.DataFrame(
        {
            "y_log_views": y_log_views_val,
            "lgbm_p50_log_views": val_log_views_raw["q50"],
            "b1_log_views": b1_log_views,
            "med10_log_views": med10_log_views,
            "creator_size": _bucket_creator_size(val_df["prev_views_median_10"]),
            "topic": val_df["topic"].astype(str),
            "history_len": _bucket_history_len(val_df["n_past_posts"]),
        },
        index=val_df.index,
    )

    size_order = ["<1k", "1k-5k", "5k-20k", "20k-100k", ">=100k"]
    hist_order = ["1-9", "10-49", "50-199", "200-499", "500+"]

    by_size = _slice_comparison_table(eval_df, "creator_size", group_order=size_order)
    by_topic = sorted(
        _slice_comparison_table(eval_df, "topic"),
        key=lambda r: r["diff_vs_med10"],
        reverse=True,
    )
    by_hist = _slice_comparison_table(eval_df, "history_len", group_order=hist_order)

    _print_slice_table("By Creator Size (prev_views_median_10)", by_size)
    _print_slice_table("By Topic (sorted worst vs prev-10 median first)", by_topic)
    _print_slice_table("By History Length (n_past_posts)", by_hist)

    # Top feature importances (leakage inspection).
    print("\n--- Top 10 Features by Gain (q50) ---")
    for item in feature_importances["q50"][:10]:
        print(
            f"  {item['feature']:<30s} gain_share={100.0 * item['gain_share']:5.2f}%"
        )

    # Simple automatic leakage alert check.
    top_gain_share = feature_importances["q50"][0]["gain_share"]
    rel_gain_vs_med10 = (
        (med10_metrics["mae_log_views"] - lgbm_p50_metrics["mae_log_views"])
        / med10_metrics["mae_log_views"]
        if med10_metrics["mae_log_views"] > 0
        else 0.0
    )
    print("\n--- Leakage Sanity Check ---")
    print(
        f"  Relative MAE improvement over prev-10 median: {100.0 * rel_gain_vs_med10:.2f}% "
        f"| Top feature gain share: {100.0 * top_gain_share:.2f}%"
    )
    if rel_gain_vs_med10 > 0.35:
        print("  WARNING: Improvement >35% over prev-10 median — inspect for leakage!")
    if top_gain_share > 0.50:
        print(
            f"  WARNING: Single feature '{feature_importances['q50'][0]['feature']}' "
            "holds >50% of gain — inspect for leakage!"
        )
    if audit.rows_with_late_prior_stats_any > 0:
        print(
            f"  SNAPSHOT CAVEAT: {audit.rows_with_late_prior_stats_any}/{audit.rows_with_prior_posts} "
            "rows with history rely on earlier posts whose stats_recorded_at > current published_at."
        )

    elapsed_total = time.perf_counter() - t_start
    metadata: dict[str, Any] = {
        "input_path": str(input_path),
        "is_fake_sample": is_fake,
        "seed": seed,
        "smoothing": TARGET_SMOOTHING,
        "median_window": MEDIAN_WINDOW,
        "recent_avg_window": RECENT_AVG_WINDOW,
        "split": {
            "train_frac": train_frac,
            "val_frac": val_frac,
            "test_frac": TEST_FRAC,
            "train_end": train_end.isoformat(),
            "val_end": val_end.isoformat(),
            "train_rows_total": int(len(train_raw)),
            "train_rows_used": int(len(train_df)),
            "val_rows_total": int(len(val_raw)),
            "val_rows_used": int(len(val_df)),
            "test_rows_untouched": int(test_row_count),
        },
        "features": {
            "numeric": numeric_cols,
            "categorical": categorical_cols,
            "categories": categories,
            "dropped": dropped_features,
            "followers_excluded": bool(audit.followers_excluded_by_default),
        },
        "models": {
            label: {
                "file": f"lgbm_{label}.txt",
                "alpha": alpha,
                "best_iteration": int(best_iters[label]),
                "params": best_configs[label],
                "top_features_gain": feature_importances[label][:10],
            }
            for alpha, label in QUANTILE_LABELS.items()
        },
        "validation_metrics": {
            "lgbm_p50_raw": lgbm_p50_metrics,
            "baseline_1_recent_mean": b1_metrics,
            "prev_10_median": med10_metrics,
            "quantiles": quantile_metrics,
            "calibration": coverage,
            "raw_quantile_crossings": {
                "p10_gt_p50": cross_10_50,
                "p50_gt_p90": cross_50_90,
                "any": cross_any,
                "total_rows": int(len(val_df)),
            },
        },
        "error_breakdowns": {
            "by_creator_size": by_size,
            "by_topic": by_topic,
            "by_history_len": by_hist,
        },
        "audit_notes": list(audit.notes),
        "elapsed_seconds": round(elapsed_total, 2),
    }

    meta_path = output_dir / "metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"\nSaved models & metadata to {output_dir} in {elapsed_total:.2f}s")
    return metadata


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Train LightGBM quantile models (p10, p50, p90) on train, tune on val."
    )
    parser.add_argument(
        "--input",
        type=str,
        default=str(REAL_DATA_PATH),
        help="Path to posts.csv (default: data/processed/posts.csv).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(DEFAULT_OUTPUT_DIR),
        help="Directory to save LightGBM models and metadata.json.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=RANDOM_SEED,
        help=f"Random seed (default: {RANDOM_SEED}).",
    )
    parser.add_argument(
        "--num-threads",
        type=int,
        default=4,
        help="Number of CPU threads for LightGBM (default: 4).",
    )
    args = parser.parse_args(argv)

    train_and_evaluate(
        input_path=resolve_input_path(args.input),
        output_dir=Path(args.output_dir),
        seed=args.seed,
        num_threads=args.num_threads,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

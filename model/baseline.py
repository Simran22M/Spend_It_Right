"""Baseline 1: creator's recent average views over strictly earlier posts.

The baseline uses only ``recent_avg_views`` computed from each creator's
strictly earlier posts (``published_at < current published_at`` over the
trailing 10-post window, or all available prior posts if fewer than 10 exist).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from model.config import TARGET_SMOOTHING


@dataclass(frozen=True)
class BaselineReport:
    """Validation error metrics for Baseline 1."""

    n_total_rows: int
    n_evaluated_rows: int
    n_cold_start_rows: int
    n_missing_actual_rows: int
    mae_log_views: float | None
    rmse_log_views: float | None
    mae_target_ratio: float | None
    pinball_loss_q50_target: float | None
    pinball_loss_q50_log_views: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_total_rows": self.n_total_rows,
            "n_evaluated_rows": self.n_evaluated_rows,
            "n_cold_start_rows": self.n_cold_start_rows,
            "n_missing_actual_rows": self.n_missing_actual_rows,
            "mae_log_views": self.mae_log_views,
            "rmse_log_views": self.rmse_log_views,
            "mae_target_ratio": self.mae_target_ratio,
            "pinball_loss_q50_target": self.pinball_loss_q50_target,
            "pinball_loss_q50_log_views": self.pinball_loss_q50_log_views,
        }


def pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, quantile: float) -> float:
    """Compute mean pinball (quantile) loss."""
    diff = y_true - y_pred
    return float(np.mean(np.maximum(quantile * diff, (quantile - 1.0) * diff)))


def predict_recent_average(
    featured_df: pd.DataFrame,
    smoothing: float = TARGET_SMOOTHING,
) -> pd.DataFrame:
    """Return Baseline 1 predictions aligned to *featured_df*.

    Produces both raw view space (``pred_views``) and target log-ratio space
    (``pred_target`` = ``log((recent_avg_views + smoothing) / (prev_views_median_10 + smoothing))``).
    Rows with no strictly earlier posts receive ``NaN`` (cold start).
    """
    pred_views = pd.to_numeric(featured_df["recent_avg_views"], errors="coerce")
    prev_med = pd.to_numeric(featured_df["prev_views_median_10"], errors="coerce")

    pred_target = pd.Series(np.nan, index=featured_df.index, dtype=float)
    valid = pred_views.notna() & prev_med.notna() & (pred_views >= 0) & (prev_med >= 0)
    pred_target.loc[valid] = np.log(
        (pred_views.loc[valid] + smoothing) / (prev_med.loc[valid] + smoothing)
    )

    return pd.DataFrame(
        {
            "post_id": featured_df["post_id"],
            "creator_id": featured_df["creator_id"],
            "published_at": featured_df["published_at"],
            "pred_views": pred_views,
            "pred_log_views": np.where(pred_views.notna(), np.log1p(np.maximum(pred_views, 0.0)), np.nan),
            "pred_target": pred_target,
        },
        index=featured_df.index,
    )


def evaluate_baseline(
    val_df: pd.DataFrame,
    smoothing: float = TARGET_SMOOTHING,
) -> BaselineReport:
    """Evaluate Baseline 1 on a validation slice only.

    Cold-start rows (0 strictly earlier posts) are counted separately rather
    than imputed with information from other splits or future posts.
    """
    preds = predict_recent_average(val_df, smoothing=smoothing)

    actual_views = pd.to_numeric(val_df["views"], errors="coerce")
    actual_target = pd.to_numeric(val_df["target"], errors="coerce")

    n_total = len(val_df)
    n_missing_actual = int(actual_views.isna().sum())
    n_cold_start = int(preds["pred_views"].isna().sum())

    eval_mask = (
        actual_views.notna()
        & actual_target.notna()
        & preds["pred_views"].notna()
        & preds["pred_target"].notna()
    )
    n_eval = int(eval_mask.sum())

    if n_eval == 0:
        return BaselineReport(
            n_total_rows=n_total,
            n_evaluated_rows=0,
            n_cold_start_rows=n_cold_start,
            n_missing_actual_rows=n_missing_actual,
            mae_log_views=None,
            rmse_log_views=None,
            mae_target_ratio=None,
            pinball_loss_q50_target=None,
            pinball_loss_q50_log_views=None,
        )

    y_log_views = np.log1p(np.maximum(actual_views.loc[eval_mask].to_numpy(dtype=float), 0.0))
    p_log_views = preds.loc[eval_mask, "pred_log_views"].to_numpy(dtype=float)

    y_target = actual_target.loc[eval_mask].to_numpy(dtype=float)
    p_target = preds.loc[eval_mask, "pred_target"].to_numpy(dtype=float)

    mae_log_views = float(np.mean(np.abs(y_log_views - p_log_views)))
    rmse_log_views = float(np.sqrt(np.mean((y_log_views - p_log_views) ** 2)))
    mae_target = float(np.mean(np.abs(y_target - p_target)))

    return BaselineReport(
        n_total_rows=n_total,
        n_evaluated_rows=n_eval,
        n_cold_start_rows=n_cold_start,
        n_missing_actual_rows=n_missing_actual,
        mae_log_views=mae_log_views,
        rmse_log_views=rmse_log_views,
        mae_target_ratio=mae_target,
        pinball_loss_q50_target=pinball_loss(y_target, p_target, 0.5),
        pinball_loss_q50_log_views=pinball_loss(y_log_views, p_log_views, 0.5),
    )


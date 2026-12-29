"""Split conformal calibration (CQR) for the p10-p90 prediction interval.

Calibrates the saved LightGBM quantile boosters (q10, q50, q90) on the
validation split ONLY. The test split is immediately discarded and never read,
inspected, or used for calibration.

Computes both:
- Asymmetric two-sided CQR offsets (``q_lo``, ``q_hi``): adjusts the lower and
  upper tails separately so P(y < low) ~= 0.10 and P(y > high) ~= 0.10 without
  unnecessarily inflating an already well-calibrated upper tail.
- Symmetric CQR offset (``q_sym``): logged for comparison.

Guaranteed monotonicity when applied:
    low  = min(raw_q10 - q_lo, raw_q50)
    mid  = raw_q50
    high = max(raw_q90 + q_hi, raw_q50)

Usage:
    python -m model.calibrate --input data/processed/posts.csv
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np

from model.baseline import pinball_loss
from model.config import (
    MEDIAN_WINDOW,
    REAL_DATA_PATH,
    RECENT_AVG_WINDOW,
    TARGET_SMOOTHING,
    TRAIN_FRAC,
    VAL_FRAC,
    resolve_input_path,
)
from model.features import build_features, load_posts, split_by_date
from model.train_lgbm import DEFAULT_OUTPUT_DIR, prepare_matrix, target_to_views

DEFAULT_ALPHA = 0.20  # 80% nominal interval coverage (p10 to p90)
DEFAULT_CALIBRATION_PATH = DEFAULT_OUTPUT_DIR / "calibration.json"


def finite_sample_quantile(scores: np.ndarray, level: float) -> float:
    """Compute conformal finite-sample quantile at ``ceil((n + 1) * level) / n``."""
    arr = np.asarray(scores, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = arr.size
    if n == 0:
        raise ValueError("Cannot compute conformal quantile on empty score array.")
    if not (0.0 < level < 1.0):
        raise ValueError(f"level must be in (0, 1), got {level}.")
    rank = min(n, int(math.ceil((n + 1) * level)))
    return float(np.sort(arr)[rank - 1])


def fit_conformal_offsets(
    y_true: np.ndarray,
    raw_q10: np.ndarray,
    raw_q50: np.ndarray,
    raw_q90: np.ndarray,
    alpha: float = DEFAULT_ALPHA,
) -> dict[str, float]:
    """Fit symmetric and asymmetric CQR offsets in target log-ratio space."""
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}.")

    # Ensure raw quantiles are ordered before computing nonconformity scores.
    ordered = np.sort(np.vstack([raw_q10, raw_q50, raw_q90]), axis=0)
    q10, _, q90 = ordered[0], ordered[1], ordered[2]

    # Standard symmetric CQR score: max(q10 - y, y - q90).
    sym_scores = np.maximum(q10 - y_true, y_true - q90)
    q_sym = finite_sample_quantile(sym_scores, level=1.0 - alpha)

    # Asymmetric two-sided CQR scores (each tail targets alpha / 2).
    tail_level = 1.0 - (alpha / 2.0)
    q_lo = finite_sample_quantile(q10 - y_true, level=tail_level)
    q_hi = finite_sample_quantile(y_true - q90, level=tail_level)

    return {
        "alpha": float(alpha),
        "target_coverage": float(1.0 - alpha),
        "q_lo": float(q_lo),
        "q_hi": float(q_hi),
        "q_sym": float(q_sym),
    }


def apply_conformal_offsets(
    raw_q10: np.ndarray,
    raw_q50: np.ndarray,
    raw_q90: np.ndarray,
    q_lo: float,
    q_hi: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply conformal offsets while strictly guaranteeing ``low <= expected <= high``."""
    r10 = np.asarray(raw_q10, dtype=np.float64)
    r50 = np.asarray(raw_q50, dtype=np.float64)
    r90 = np.asarray(raw_q90, dtype=np.float64)

    mid = r50.copy()
    lo = np.minimum(r10 - float(q_lo), mid)
    hi = np.maximum(r90 + float(q_hi), mid)
    return lo, mid, hi


def _coverage_stats(
    y_lv: np.ndarray,
    lo_lv: np.ndarray,
    mid_lv: np.ndarray,
    hi_lv: np.ndarray,
) -> dict[str, float]:
    return {
        "below_low": float(np.mean(y_lv < lo_lv)),
        "below_expected": float(np.mean(y_lv <= mid_lv)),
        "above_high": float(np.mean(y_lv > hi_lv)),
        "in_interval": float(np.mean((y_lv >= lo_lv) & (y_lv <= hi_lv))),
        "mean_width_log_views": float(np.mean(hi_lv - lo_lv)),
        "median_width_log_views": float(np.median(hi_lv - lo_lv)),
        "pinball_q10": pinball_loss(y_lv, lo_lv, 0.1),
        "pinball_q50": pinball_loss(y_lv, mid_lv, 0.5),
        "pinball_q90": pinball_loss(y_lv, hi_lv, 0.9),
    }


def calibrate_models(
    input_path: Path = REAL_DATA_PATH,
    artifacts_dir: Path = DEFAULT_OUTPUT_DIR,
    alpha: float = DEFAULT_ALPHA,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Run split conformal calibration on validation only and save calibration.json."""
    meta_path = artifacts_dir / "metadata.json"
    if not meta_path.exists():
        raise FileNotFoundError(
            f"Missing metadata.json in {artifacts_dir}. Run `python -m model.train_lgbm` first."
        )
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    num_cols: list[str] = meta["features"]["numeric"]
    cat_cols: list[str] = meta["features"]["categorical"]
    categories: dict[str, list[str]] = meta["features"]["categories"]
    smoothing = float(meta.get("smoothing", TARGET_SMOOTHING))
    train_frac = float(meta["split"].get("train_frac", TRAIN_FRAC))
    val_frac = float(meta["split"].get("val_frac", VAL_FRAC))

    posts = load_posts(input_path)
    featured = build_features(
        posts,
        median_window=int(meta.get("median_window", MEDIAN_WINDOW)),
        recent_avg_window=int(meta.get("recent_avg_window", RECENT_AVG_WINDOW)),
        smoothing=smoothing,
        include_followers=False,
    )
    split = split_by_date(featured, train_frac=train_frac, val_frac=val_frac)
    val_raw = split.val
    train_end = split.train_end
    val_end = split.val_end
    test_rows_untouched = len(split.test)
    # Explicitly discard test split so it is never used for calibration.
    del split

    val_df = val_raw[val_raw["target"].notna() & val_raw["views"].notna()].copy()
    x_val = prepare_matrix(val_df, num_cols, cat_cols, categories)
    y_val = val_df["target"].to_numpy(dtype=np.float64)
    prev_med = val_df["prev_views_median_10"].to_numpy(dtype=np.float64)
    y_lv = np.log1p(np.maximum(val_df["views"].to_numpy(dtype=np.float64), 0.0))

    raw_preds: dict[str, np.ndarray] = {}
    for label in ("q10", "q50", "q90"):
        booster = lgb.Booster(model_file=str(artifacts_dir / f"lgbm_{label}.txt"))
        raw_preds[label] = booster.predict(x_val)

    offsets = fit_conformal_offsets(
        y_true=y_val,
        raw_q10=raw_preds["q10"],
        raw_q50=raw_preds["q50"],
        raw_q90=raw_preds["q90"],
        alpha=alpha,
    )

    def _to_lv(q_arr: np.ndarray) -> np.ndarray:
        return np.log1p(target_to_views(q_arr, prev_med, smoothing=smoothing))

    # Compare raw vs symmetric CQR vs asymmetric two-sided CQR.
    raw_lo, raw_mid, raw_hi = apply_conformal_offsets(
        raw_preds["q10"], raw_preds["q50"], raw_preds["q90"], q_lo=0.0, q_hi=0.0
    )
    sym_lo, sym_mid, sym_hi = apply_conformal_offsets(
        raw_preds["q10"],
        raw_preds["q50"],
        raw_preds["q90"],
        q_lo=offsets["q_sym"],
        q_hi=offsets["q_sym"],
    )
    asym_lo, asym_mid, asym_hi = apply_conformal_offsets(
        raw_preds["q10"],
        raw_preds["q50"],
        raw_preds["q90"],
        q_lo=offsets["q_lo"],
        q_hi=offsets["q_hi"],
    )

    assert np.all(asym_lo <= asym_mid) and np.all(asym_mid <= asym_hi)

    raw_stats = _coverage_stats(y_lv, _to_lv(raw_lo), _to_lv(raw_mid), _to_lv(raw_hi))
    sym_stats = _coverage_stats(y_lv, _to_lv(sym_lo), _to_lv(sym_mid), _to_lv(sym_hi))
    asym_stats = _coverage_stats(y_lv, _to_lv(asym_lo), _to_lv(asym_mid), _to_lv(asym_hi))

    result: dict[str, Any] = {
        "method": "asymmetric_two_sided_cqr",
        "alpha": offsets["alpha"],
        "target_coverage": offsets["target_coverage"],
        "q_lo": offsets["q_lo"],
        "q_hi": offsets["q_hi"],
        "q_sym_reference": offsets["q_sym"],
        "calibration_split": {
            "source": "validation_only",
            "train_end": train_end.isoformat(),
            "val_end": val_end.isoformat(),
            "n_val_rows": int(len(val_df)),
            "test_rows_untouched": int(test_rows_untouched),
        },
        "caveat": (
            "Conformal offsets were fit on the validation split also used for "
            "early stopping/hyperparameter selection; test was not touched."
        ),
        "validation_stats": {
            "raw": raw_stats,
            "symmetric_cqr": sym_stats,
            "asymmetric_cqr": asym_stats,
        },
    }

    dest = output_path if output_path is not None else artifacts_dir / "calibration.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(result, indent=2), encoding="utf-8")

    print("=== Spend It Right: Conformal Calibration (Validation Only) ===")
    print(f"Validation rows: {len(val_df)} | Test rows untouched: {test_rows_untouched}")
    print(
        f"Offsets (log-ratio target space): q_lo={offsets['q_lo']:+.4f}, "
        f"q_hi={offsets['q_hi']:+.4f} (symmetric ref q_sym={offsets['q_sym']:+.4f})"
    )
    print(
        f"\n{'Method':<20s} {'P(y<lo)':>8s} {'P(y<=p50)':>10s} {'P(y>hi)':>8s} "
        f"{'Cover80':>8s} {'Width':>7s} {'PB_q10':>7s} {'PB_q90':>7s}"
    )
    for name, s in (
        ("Raw (uncalibrated)", raw_stats),
        ("Symmetric CQR", sym_stats),
        ("Asymmetric CQR *", asym_stats),
    ):
        print(
            f"{name:<20s} {s['below_low']:>8.3f} {s['below_expected']:>10.3f} "
            f"{s['above_high']:>8.3f} {s['in_interval']:>8.3f} "
            f"{s['mean_width_log_views']:>7.3f} {s['pinball_q10']:>7.4f} {s['pinball_q90']:>7.4f}"
        )
    print(f"\nSaved calibration to {dest}")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fit conformal calibration offsets for p10-p90 on validation only."
    )
    parser.add_argument(
        "--input",
        type=str,
        default=str(REAL_DATA_PATH),
        help="Path to posts.csv (default: data/processed/posts.csv).",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=str,
        default=str(DEFAULT_OUTPUT_DIR),
        help=f"Directory with saved models & metadata (default: {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=DEFAULT_ALPHA,
        help=f"Target miscoverage rate (default: {DEFAULT_ALPHA} for 80%% coverage).",
    )
    args = parser.parse_args(argv)

    calibrate_models(
        input_path=resolve_input_path(args.input),
        artifacts_dir=Path(args.artifacts_dir),
        alpha=args.alpha,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

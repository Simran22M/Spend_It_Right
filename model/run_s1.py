"""CLI runner for S1: chronological split, causal features, and Baseline 1.

Reports validation metrics only and leaves the test split untouched.

Usage:
    python -m model.run_s1
    python -m model.run_s1 --input data/processed/posts.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

from model.baseline import evaluate_baseline
from model.config import (
    MEDIAN_WINDOW,
    RECENT_AVG_WINDOW,
    TARGET_SMOOTHING,
    TEST_FRAC,
    TRAIN_FRAC,
    VAL_FRAC,
    is_fake_sample_path,
    resolve_input_path,
)
from model.features import (
    audit_post_publish_fields,
    build_features,
    load_posts,
    split_by_date,
)


def _fmt_metric(value: float | None) -> str:
    return "N/A" if value is None else f"{value:.4f}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run S1 split, causal feature checks, and Baseline 1 on validation only."
    )
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Path to posts.csv (defaults to model/config.py DEFAULT_INPUT_PATH).",
    )
    parser.add_argument(
        "--train-frac",
        type=float,
        default=TRAIN_FRAC,
        help=f"Chronological train fraction (default: {TRAIN_FRAC}).",
    )
    parser.add_argument(
        "--val-frac",
        type=float,
        default=VAL_FRAC,
        help=f"Chronological validation fraction (default: {VAL_FRAC}).",
    )
    args = parser.parse_args(argv)

    input_path: Path = resolve_input_path(args.input)
    posts = load_posts(input_path)
    is_fake = is_fake_sample_path(input_path)

    print("=== Spend It Right: S1 Split & Baseline 1 ===")
    print(f"Input path: {input_path}")
    if is_fake:
        print(
            "WARNING: FAKE SAMPLE DATA (shared/samples/) — smoke test only. "
            "Do NOT report any numbers below as real results."
        )

    print(
        f"Rows: {len(posts)} | Creators: {posts['creator_id'].nunique()} | "
        f"Topics: {posts['topic'].nunique()}"
    )
    print(
        "Target formula: log((views + 1) / (prev_views_median_10 + 1)) "
        "[note: +1 smoothing is our own choice for zero-safety, not specified in the playbook]"
    )

    # Audit fields recorded after publishing (including earlier posts' stats).
    audit = audit_post_publish_fields(posts, window=MEDIAN_WINDOW)
    print("\n--- Post-Publish Field Audit ---")
    print(f"stats_recorded_at present: {audit.has_stats_recorded_at_col}")
    print(
        f"Rows with own stats_recorded_at > published_at: "
        f"{audit.own_stats_recorded_after_publish}/{audit.n_rows}"
    )
    print(
        f"Rows with prior history whose earlier posts have stats_recorded_at > current published_at "
        f"(any earlier post): {audit.rows_with_late_prior_stats_any}/{audit.rows_with_prior_posts}"
    )
    print(
        f"Rows with prior history whose last-{MEDIAN_WINDOW} earlier posts have "
        f"stats_recorded_at > current published_at: "
        f"{audit.rows_with_late_prior_stats_window}/{audit.rows_with_prior_posts}"
    )
    if audit.rows_with_missing_prior_stats_time > 0:
        print(
            f"Rows with prior history missing stats_recorded_at on >=1 earlier post: "
            f"{audit.rows_with_missing_prior_stats_time}/{audit.rows_with_prior_posts}"
        )
    print(f"followers excluded from default features: {audit.followers_excluded_by_default}")
    for note in audit.notes:
        print(f"  - {note}")

    featured = build_features(
        posts,
        median_window=MEDIAN_WINDOW,
        recent_avg_window=RECENT_AVG_WINDOW,
        smoothing=TARGET_SMOOTHING,
        include_followers=False,
    )
    split = split_by_date(featured, train_frac=args.train_frac, val_frac=args.val_frac)

    test_frac = max(0.0, 1.0 - args.train_frac - args.val_frac)
    print("\n--- Chronological Split (train / val / test) ---")
    print(
        f"Requested fractions: {args.train_frac:.2f} / {args.val_frac:.2f} / "
        f"{test_frac:.2f} (config default test={TEST_FRAC:.2f})"
    )
    print(f"train: {len(split.train)} rows (published_at <= {split.train_end.isoformat()})")
    print(
        f"val:   {len(split.val)} rows ({split.train_end.isoformat()} < published_at <= "
        f"{split.val_end.isoformat()})"
    )
    print(
        f"test:  {len(split.test)} rows (published_at > {split.val_end.isoformat()}; "
        "UNTOUCHED — not inspected or scored)"
    )

    feature_cols = featured.attrs["feature_columns"]
    print(f"\nCausal feature count: {len(feature_cols)}")
    print(
        f"train missing target (cold-start/no prior post): "
        f"{int(split.train['target'].isna().sum())}/{len(split.train)}"
    )
    print(
        f"val missing target (cold-start/no prior post):   "
        f"{int(split.val['target'].isna().sum())}/{len(split.val)}"
    )

    report = evaluate_baseline(split.val, smoothing=TARGET_SMOOTHING)
    print("\n--- Baseline 1 Validation Errors ONLY (creator recent average, window=10) ---")
    if is_fake:
        print("Label: FAKE SAMPLE SMOKE TEST (NOT REAL EVALUATION)")
    print(
        f"Validation rows evaluated: {report.n_evaluated_rows}/{report.n_total_rows} "
        f"(cold-start skipped: {report.n_cold_start_rows}, "
        f"missing actual views: {report.n_missing_actual_rows})"
    )
    print(f"MAE (log1p views):         {_fmt_metric(report.mae_log_views)}")
    print(f"RMSE (log1p views):        {_fmt_metric(report.rmse_log_views)}")
    print(f"Pinball q50 (log1p views): {_fmt_metric(report.pinball_loss_q50_log_views)}")
    print(f"MAE (target log-ratio):    {_fmt_metric(report.mae_target_ratio)}")
    print(f"Pinball q50 (target):      {_fmt_metric(report.pinball_loss_q50_target)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


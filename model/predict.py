"""Generate schema-compliant creator/topic view forecasts as of a given date.

Produces ``model/artifacts/predictions.csv`` matching ``shared/schema.md``:
    creator_id, topic, p10_views, p50_views, p90_views, recent_avg_views, n_past_posts

How unknown future-post fields are filled (strictly from each creator's own
posts with ``published_at < as_of`` — never global stats or future posts):
- **Caption / text features** (``text_char_len``, ``text_word_count``,
  ``text_has_question``, ``text_has_number``, ``text_exclamation_count``,
  ``text_uppercase_ratio``): mean over that creator's trailing ``median_window``
  (default 10) posts strictly before ``as_of``.
- **Posting date features** (``weekday``, ``is_weekend``): mode of ``weekday``
  over that creator's trailing ``median_window`` (default 10) posts strictly
  before ``as_of`` (ties resolved deterministically to the smallest weekday
  index ``0..6``), with ``is_weekend = 1.0 if weekday >= 5 else 0.0``.
- **Timing relative to ``as_of``**: ``days_since_prev_post`` is measured from
  the creator's most recent post strictly before ``as_of`` to ``as_of``;
  ``posts_last_30d`` counts posts in ``[as_of - 30 days, as_of)``.
- **Topic-specific history**: ``prev_same_topic_count`` and
  ``prev_same_topic_views_mean`` are computed from the creator's earlier posts
  strictly before ``as_of`` whose topic matches the target ``topic``.
- **Conformal calibration**: applies ``q_lo`` / ``q_hi`` from
  ``model/artifacts/calibration.json`` (fit on validation only; test never used)
  and guarantees ``0 <= p10_views <= p50_views <= p90_views`` after converting
  log-ratio targets back to view counts.

Topics are validated against ``RELATED_TOPICS`` in ``planner/llm.py``.

Usage:
    python -m model.predict
    python -m model.predict --as-of 2019-07-01 --topics sunscreen skincare
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd

from model.calibrate import apply_conformal_offsets
from model.config import (
    MEDIAN_WINDOW,
    REAL_DATA_PATH,
    RECENT_ACTIVITY_DAYS,
    RECENT_AVG_WINDOW,
    TARGET_SMOOTHING,
    resolve_input_path,
)
from model.features import (
    TEXT_FEATURES,
    _extract_text_features,
    load_posts,
)
from model.train_lgbm import DEFAULT_OUTPUT_DIR, prepare_matrix, target_to_views
from planner.llm import RELATED_TOPICS

DEFAULT_AS_OF = "2019-07-01"
DEFAULT_PREDICTIONS_PATH = DEFAULT_OUTPUT_DIR / "predictions.csv"

# Canonical set of all topic names defined in planner/llm.py RELATED_TOPICS.
ALLOWED_RELATED_TOPICS: frozenset[str] = frozenset(RELATED_TOPICS.keys()) | frozenset(
    rel for rels in RELATED_TOPICS.values() for rel in rels
)

PREDICTION_SCHEMA_COLUMNS: tuple[str, ...] = (
    "creator_id",
    "topic",
    "p10_views",
    "p50_views",
    "p90_views",
    "recent_avg_views",
    "n_past_posts",
)


def _normalize_topic(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.strip().lower()).strip("_")


def _parse_as_of_utc(as_of: str | pd.Timestamp) -> pd.Timestamp:
    ts = pd.Timestamp(as_of)
    if pd.isna(ts):
        raise ValueError(f"Invalid as_of date: {as_of!r}")
    if ts.tzinfo is None:
        return ts.tz_localize("UTC")
    return ts.tz_convert("UTC")


def validate_topics(
    topics: Sequence[str] | None,
    trained_topics: list[str],
) -> list[str]:
    """Validate requested topics against ``RELATED_TOPICS`` in ``planner/llm.py``."""
    if topics is None:
        selected = sorted(trained_topics)
    else:
        if isinstance(topics, str):
            topics = [topics]
        selected = []
        seen: set[str] = set()
        for raw in topics:
            slug = _normalize_topic(str(raw))
            if not slug or slug in seen:
                continue
            selected.append(slug)
            seen.add(slug)
        if not selected:
            raise ValueError("topics must contain at least one valid topic name.")

    not_in_related = [t for t in selected if t not in ALLOWED_RELATED_TOPICS]
    if not_in_related:
        raise ValueError(
            f"Topic(s) not found in planner/llm.py RELATED_TOPICS: {not_in_related}. "
            f"Allowed topics: {sorted(ALLOWED_RELATED_TOPICS)}"
        )
    return selected


def _safe_nanmean(arr: np.ndarray) -> float:
    valid = arr[~np.isnan(arr)]
    return float(np.mean(valid)) if valid.size > 0 else np.nan


def _safe_nanmedian(arr: np.ndarray) -> float:
    valid = arr[~np.isnan(arr)]
    return float(np.median(valid)) if valid.size > 0 else np.nan


def _safe_nanstd(arr: np.ndarray) -> float:
    valid = arr[~np.isnan(arr)]
    return float(np.std(valid, ddof=1)) if valid.size >= 2 else np.nan


def _safe_nanmin(arr: np.ndarray) -> float:
    valid = arr[~np.isnan(arr)]
    return float(np.min(valid)) if valid.size > 0 else np.nan


def _safe_nanmax(arr: np.ndarray) -> float:
    valid = arr[~np.isnan(arr)]
    return float(np.max(valid)) if valid.size > 0 else np.nan


def _mode_weekday(weekdays: np.ndarray) -> float:
    """Deterministic mode over integer weekdays 0..6 (ties pick lowest index)."""
    counts = np.bincount(weekdays.astype(int), minlength=7)
    return float(int(np.argmax(counts)))


def build_future_feature_rows(
    history_posts: pd.DataFrame,
    as_of_ts: pd.Timestamp,
    topics: list[str],
    median_window: int = MEDIAN_WINDOW,
    recent_avg_window: int = RECENT_AVG_WINDOW,
    activity_days: int = RECENT_ACTIVITY_DAYS,
) -> pd.DataFrame:
    """Build one leak-free future-post feature row per ``(creator_id, topic)``.

    Uses ONLY posts strictly earlier than ``as_of_ts``. Unknown future caption
    features are filled with each creator's trailing-window mean; unknown future
    ``weekday`` is filled with each creator's trailing-window mode (and
    ``is_weekend`` derived from it).
    """
    past = history_posts[history_posts["published_at"] < as_of_ts].copy()
    if past.empty:
        raise ValueError(f"No posts found strictly before as_of={as_of_ts.isoformat()}.")

    past = past.sort_values(["published_at", "post_id"], kind="mergesort").reset_index(
        drop=True
    )
    past["views"] = pd.to_numeric(past["views"], errors="coerce")
    past["likes"] = pd.to_numeric(past["likes"], errors="coerce")
    past["topic"] = past["topic"].fillna("unknown").astype(str)
    past["creator_id"] = past["creator_id"].astype(str)

    # Precompute stateless text features & weekday once for all historical posts.
    text_feats = _extract_text_features(past["text"])
    text_matrix = text_feats[list(TEXT_FEATURES)].to_numpy(dtype=np.float64)
    weekdays_all = past["published_at"].dt.day_of_week.to_numpy(dtype=int)

    as_of_ns = int(as_of_ts.value)
    cutoff_30d_ns = as_of_ns - int(activity_days * 86400 * 1_000_000_000)

    records: list[dict[str, object]] = []
    for creator_id, idx_obj in past.groupby("creator_id", sort=True).groups.items():
        idxs = np.asarray(idx_obj, dtype=int)
        idxs.sort()

        pub_ns = past["published_at"].iloc[idxs].to_numpy(dtype="datetime64[ns]").astype(np.int64)
        views = past["views"].iloc[idxs].to_numpy(dtype=float)
        likes = past["likes"].iloc[idxs].to_numpy(dtype=float)
        c_topics = past["topic"].iloc[idxs].to_numpy()
        c_text = text_matrix[idxs]
        c_weekdays = weekdays_all[idxs]

        n_past = len(idxs)
        med_start = max(0, n_past - median_window)
        avg_start = max(0, n_past - recent_avg_window)

        win_views = views[med_start:n_past]
        avg_views = views[avg_start:n_past]
        win_likes = likes[med_start:n_past]
        like_rate = np.where((win_views > 0) & ~np.isnan(win_likes), win_likes / win_views, np.nan)

        valid_views = win_views[~np.isnan(win_views)]
        prev_log_views_mean = (
            float(np.mean(np.log1p(np.maximum(valid_views, 0.0))))
            if valid_views.size > 0
            else np.nan
        )

        # Fill unknown future caption features from this creator's recent posts.
        win_text_means = np.mean(c_text[med_start:n_past], axis=0)
        # Fill unknown future posting weekday with this creator's recent mode.
        future_weekday = _mode_weekday(c_weekdays[med_start:n_past])
        future_is_weekend = 1.0 if future_weekday >= 5 else 0.0

        # Per-topic past stats strictly before as_of.
        topic_counts: dict[str, int] = {}
        topic_valid_counts: dict[str, int] = {}
        topic_sums: dict[str, float] = {}
        for t_key, v_val in zip(c_topics, views):
            topic_counts[t_key] = topic_counts.get(t_key, 0) + 1
            if not np.isnan(v_val):
                topic_valid_counts[t_key] = topic_valid_counts.get(t_key, 0) + 1
                topic_sums[t_key] = topic_sums.get(t_key, 0.0) + float(v_val)

        base_row: dict[str, object] = {
            "creator_id": str(creator_id),
            "has_history": 1.0,
            "n_past_posts": int(n_past),
            "prev_views_median_10": _safe_nanmedian(win_views),
            "prev_views_mean_10": _safe_nanmean(win_views),
            "prev_views_std_10": _safe_nanstd(win_views),
            "prev_views_min_10": _safe_nanmin(win_views),
            "prev_views_max_10": _safe_nanmax(win_views),
            "prev_views_last": float(views[-1]),
            "prev_log_views_mean_10": prev_log_views_mean,
            "prev_likes_mean_10": _safe_nanmean(win_likes),
            "prev_like_rate_mean_10": _safe_nanmean(like_rate),
            "days_since_prev_post": float((as_of_ns - pub_ns[-1]) / (86400 * 1_000_000_000)),
            "posts_last_30d": float(np.sum(pub_ns >= cutoff_30d_ns)),
            "recent_avg_views": _safe_nanmean(avg_views),
            "weekday": future_weekday,
            "is_weekend": future_is_weekend,
        }
        for col_idx, col_name in enumerate(TEXT_FEATURES):
            base_row[col_name] = float(win_text_means[col_idx])

        for topic in topics:
            row = dict(base_row)
            row["topic"] = topic
            t_cnt = topic_counts.get(topic, 0)
            t_v_cnt = topic_valid_counts.get(topic, 0)
            row["prev_same_topic_count"] = float(t_cnt)
            row["prev_same_topic_views_mean"] = (
                topic_sums[topic] / t_v_cnt if t_v_cnt > 0 else np.nan
            )
            records.append(row)

    return pd.DataFrame(records)


def predict(
    as_of: str | pd.Timestamp = DEFAULT_AS_OF,
    topics: Sequence[str] | None = None,
    *,
    input_path: str | Path = REAL_DATA_PATH,
    artifacts_dir: str | Path = DEFAULT_OUTPUT_DIR,
    output_path: str | Path | None = None,
    posts_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Predict calibrated (p10, p50, p90) views per creator/topic strictly before ``as_of``.

    Saves ``predictions.csv`` matching ``shared/schema.md`` to
    ``model/artifacts/predictions.csv`` (unless ``output_path`` is overridden).
    """
    art_dir = Path(artifacts_dir)
    meta_path = art_dir / "metadata.json"
    cal_path = art_dir / "calibration.json"
    if not meta_path.exists():
        raise FileNotFoundError(
            f"Missing metadata.json in {art_dir}. Run `python -m model.train_lgbm` first."
        )
    if not cal_path.exists():
        raise FileNotFoundError(
            f"Missing calibration.json in {art_dir}. Run `python -m model.calibrate` first."
        )

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    cal = json.loads(cal_path.read_text(encoding="utf-8"))

    num_cols: list[str] = meta["features"]["numeric"]
    cat_cols: list[str] = meta["features"]["categorical"]
    categories: dict[str, list[str]] = meta["features"]["categories"]
    trained_topics: list[str] = categories.get("topic", [])
    smoothing = float(meta.get("smoothing", TARGET_SMOOTHING))
    median_window = int(meta.get("median_window", MEDIAN_WINDOW))
    recent_avg_window = int(meta.get("recent_avg_window", RECENT_AVG_WINDOW))
    q_lo = float(cal["q_lo"])
    q_hi = float(cal["q_hi"])

    as_of_ts = _parse_as_of_utc(as_of)
    selected_topics = validate_topics(topics, trained_topics=trained_topics)

    if posts_df is None:
        posts = load_posts(resolve_input_path(input_path))
    else:
        posts = posts_df.copy()
        posts["published_at"] = pd.to_datetime(posts["published_at"], utc=True, errors="coerce")
        if posts["published_at"].isna().any():
            raise ValueError("All rows must have valid published_at timestamps.")

    feat_rows = build_future_feature_rows(
        history_posts=posts,
        as_of_ts=as_of_ts,
        topics=selected_topics,
        median_window=median_window,
        recent_avg_window=recent_avg_window,
    )

    x_pred = prepare_matrix(feat_rows, num_cols, cat_cols, categories)
    raw_q10 = lgb.Booster(model_file=str(art_dir / "lgbm_q10.txt")).predict(x_pred)
    raw_q50 = lgb.Booster(model_file=str(art_dir / "lgbm_q50.txt")).predict(x_pred)
    raw_q90 = lgb.Booster(model_file=str(art_dir / "lgbm_q90.txt")).predict(x_pred)

    cal_q10, cal_q50, cal_q90 = apply_conformal_offsets(
        raw_q10, raw_q50, raw_q90, q_lo=q_lo, q_hi=q_hi
    )

    prev_med = feat_rows["prev_views_median_10"].to_numpy(dtype=np.float64)
    p10_views = target_to_views(cal_q10, prev_med, smoothing=smoothing)
    p50_views = target_to_views(cal_q50, prev_med, smoothing=smoothing)
    p90_views = target_to_views(cal_q90, prev_med, smoothing=smoothing)

    # Defensive monotonicity enforcement after view-space rounding/conversion.
    p10_views = np.minimum(p10_views, p50_views)
    p90_views = np.maximum(p90_views, p50_views)

    out = pd.DataFrame(
        {
            "creator_id": feat_rows["creator_id"].astype(str),
            "topic": feat_rows["topic"].astype(str),
            "p10_views": np.round(p10_views, 2),
            "p50_views": np.round(p50_views, 2),
            "p90_views": np.round(p90_views, 2),
            "recent_avg_views": np.round(
                feat_rows["recent_avg_views"].to_numpy(dtype=np.float64), 2
            ),
            "n_past_posts": feat_rows["n_past_posts"].astype(int),
        }
    )

    # Re-enforce exact non-crossing after rounding to 2 decimals.
    out["p10_views"] = np.minimum(out["p10_views"], out["p50_views"])
    out["p90_views"] = np.maximum(out["p90_views"], out["p50_views"])

    assert list(out.columns) == list(PREDICTION_SCHEMA_COLUMNS)
    assert (out["p10_views"] >= 0).all()
    assert (out["p10_views"] <= out["p50_views"]).all()
    assert (out["p50_views"] <= out["p90_views"]).all()
    assert (out["n_past_posts"] >= 0).all()

    dest = Path(output_path) if output_path is not None else art_dir / "predictions.csv"
    dest.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(dest, index=False)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate calibrated predictions.csv matching shared/schema.md."
    )
    parser.add_argument(
        "--as-of",
        type=str,
        default=DEFAULT_AS_OF,
        help=f"Cutoff date ISO-8601 (default: {DEFAULT_AS_OF}). Only posts < as_of are used.",
    )
    parser.add_argument(
        "--topics",
        nargs="*",
        default=None,
        help="Optional list of topics (must match planner/llm.py RELATED_TOPICS).",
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
        help=f"Directory with saved models & calibration (default: {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help=f"Output CSV path (default: {DEFAULT_PREDICTIONS_PATH}).",
    )
    args = parser.parse_args(argv)

    out = predict(
        as_of=args.as_of,
        topics=args.topics,
        input_path=args.input,
        artifacts_dir=args.artifacts_dir,
        output_path=args.output,
    )
    dest = Path(args.output) if args.output is not None else Path(args.artifacts_dir) / "predictions.csv"
    print("=== Spend It Right: Calibrated Predictions ===")
    print(f"as_of: {args.as_of} (strictly earlier posts only)")
    print(
        f"Rows: {len(out)} | Creators: {out['creator_id'].nunique()} | "
        f"Topics: {out['topic'].nunique()}"
    )
    print(
        f"Constraints OK: min p10={out['p10_views'].min():.2f}, "
        f"max p90={out['p90_views'].max():.2f}, "
        f"min n_past_posts={int(out['n_past_posts'].min())}"
    )
    print(f"Saved {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

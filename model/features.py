"""Chronological splitting, post-publish audits, and causal feature building.

Guardrails (per docs/RULES.md and shared/schema.md):
- Every history feature and target denominator for post ``i`` uses ONLY posts
  by the same creator with ``published_at < published_at[i]`` (strictly
  earlier timestamp, so same-timestamp and later posts cannot leak).
- Target formula: ``log((views + 1) / (prev_views_median_10 + 1))``.
  The ``+1`` smoothing is our own choice (not specified in the playbook) to
  keep the log finite when observed views or the prior median is zero.
- Known leakage limit: in ``data/clean.py``, ``stats_recorded_at`` records
  when ``views`` and ``likes`` were crawled (Oct-Nov 2019, after publishing).
  Earlier posts' ``views`` and ``likes`` therefore reflect later-accumulated
  snapshot counts. By contrast, ``followers`` is looked up strictly before
  each post (``datetime < published_at``), though it is missing for 49,745 of
  113,242 rows; it remains excluded from default features.
  ``audit_post_publish_fields`` measures and reports late-recorded stats so
  this limitation stays visible.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from model.config import (
    MEDIAN_WINDOW,
    RECENT_ACTIVITY_DAYS,
    RECENT_AVG_WINDOW,
    REQUIRED_POST_COLUMNS,
    TARGET_SMOOTHING,
    TRAIN_FRAC,
    VAL_FRAC,
    is_fake_sample_path,
)

# Pre-publish / strictly causal numeric feature columns used by models.
NUMERIC_HISTORY_FEATURES = (
    "has_history",
    "n_past_posts",
    "prev_views_median_10",
    "prev_views_mean_10",
    "prev_views_std_10",
    "prev_views_min_10",
    "prev_views_max_10",
    "prev_views_last",
    "prev_log_views_mean_10",
    "prev_likes_mean_10",
    "prev_comments_mean_10",
    "prev_like_rate_mean_10",
    "prev_comment_rate_mean_10",
    "days_since_prev_post",
    "posts_last_30d",
    "prev_same_topic_count",
    "prev_same_topic_views_mean",
)

TIME_FEATURES = (
    "weekday",
    "hour",
    "is_weekend",
)

TEXT_FEATURES = (
    "text_char_len",
    "text_word_count",
    "text_has_question",
    "text_has_number",
    "text_exclamation_count",
    "text_uppercase_ratio",
)

CATEGORICAL_FEATURES = ("topic",)

# Default model feature list deliberately excludes `followers` when
# stats_recorded_at > published_at (see audit_post_publish_fields).
DEFAULT_NUMERIC_FEATURES = NUMERIC_HISTORY_FEATURES + TIME_FEATURES + TEXT_FEATURES


@dataclass(frozen=True)
class PostPublishAudit:
    """Summary of fields recorded after publishing (leakage limits)."""

    n_rows: int
    has_stats_recorded_at_col: bool
    has_followers_col: bool
    own_stats_recorded_after_publish: int
    own_stats_recorded_missing: int
    rows_with_prior_posts: int
    # Rows whose strictly earlier posts include stats (views/likes/comments)
    # recorded after the current post's published_at.
    rows_with_late_prior_stats_any: int
    rows_with_late_prior_stats_window: int
    rows_with_missing_prior_stats_time: int
    followers_excluded_by_default: bool
    notes: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_rows": self.n_rows,
            "has_stats_recorded_at_col": self.has_stats_recorded_at_col,
            "has_followers_col": self.has_followers_col,
            "own_stats_recorded_after_publish": self.own_stats_recorded_after_publish,
            "own_stats_recorded_missing": self.own_stats_recorded_missing,
            "rows_with_prior_posts": self.rows_with_prior_posts,
            "rows_with_late_prior_stats_any": self.rows_with_late_prior_stats_any,
            "rows_with_late_prior_stats_window": self.rows_with_late_prior_stats_window,
            "rows_with_missing_prior_stats_time": self.rows_with_missing_prior_stats_time,
            "followers_excluded_by_default": self.followers_excluded_by_default,
            "notes": list(self.notes),
        }


@dataclass(frozen=True)
class ChronologicalSplit:
    """Chronological train/validation/test split metadata and frames."""

    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    train_end: pd.Timestamp
    val_end: pd.Timestamp


def load_posts(path: str | Path) -> pd.DataFrame:
    """Load posts CSV, validate required columns, parse timestamps, and sort."""
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Posts file not found: {csv_path}. "
            "Pass --input or update DEFAULT_INPUT_PATH in model/config.py."
        )

    df = pd.read_csv(csv_path)
    missing_cols = [col for col in REQUIRED_POST_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns in {csv_path}: {missing_cols}")

    out = df.copy()
    out["published_at"] = pd.to_datetime(out["published_at"], utc=True, errors="coerce")
    if out["published_at"].isna().any():
        bad = int(out["published_at"].isna().sum())
        raise ValueError(f"{bad} rows have missing or invalid published_at timestamps.")

    if "stats_recorded_at" in out.columns:
        out["stats_recorded_at"] = pd.to_datetime(
            out["stats_recorded_at"], utc=True, errors="coerce"
        )

    for col in ("views", "likes", "comments"):
        out[col] = pd.to_numeric(out[col], errors="coerce")
    if "followers" in out.columns:
        out["followers"] = pd.to_numeric(out["followers"], errors="coerce")

    out["text"] = out["text"].fillna("").astype(str)
    out["topic"] = out["topic"].fillna("unknown").astype(str)
    out["creator_id"] = out["creator_id"].astype(str)
    out["post_id"] = out["post_id"].astype(str)

    if out["post_id"].duplicated().any():
        dup_count = int(out["post_id"].duplicated().sum())
        raise ValueError(f"Found {dup_count} duplicate post_id values.")

    out = out.sort_values(["published_at", "post_id"], kind="mergesort").reset_index(
        drop=True
    )
    out.attrs["source_path"] = str(csv_path)
    out.attrs["is_fake_sample"] = is_fake_sample_path(csv_path)
    return out


def audit_post_publish_fields(
    posts: pd.DataFrame,
    window: int = MEDIAN_WINDOW,
) -> PostPublishAudit:
    """Flag fields recorded after publishing, including late prior-post stats.

    Checks two distinct issues using ``stats_recorded_at``:
    1. A post's own ``stats_recorded_at`` recorded after its own
       ``published_at`` (in ``data/clean.py`` this tracks when ``views`` and
       ``likes`` were crawled, while ``followers`` comes from strictly before
       each post and is missing on many rows). ``followers`` still remains
       excluded from default features.
    2. An earlier post's ``views``, ``likes``, or ``comments`` recorded after a
       *later* post's ``published_at``. Because creator history features and the
       baseline use those earlier posts' metrics, this is a real-world leakage
       limit when datasets only provide snapshot stats collected later.
    """
    n_rows = len(posts)
    has_stats_ts = "stats_recorded_at" in posts.columns
    has_followers = "followers" in posts.columns

    own_after = 0
    own_missing = n_rows if not has_stats_ts else 0
    rows_with_prior = 0
    late_prior_any = 0
    late_prior_window = 0
    missing_prior_time = 0

    if has_stats_ts:
        pub_s = pd.to_datetime(posts["published_at"], utc=True, errors="coerce")
        rec_s = pd.to_datetime(posts["stats_recorded_at"], utc=True, errors="coerce")
        own_missing = int(rec_s.isna().sum())
        own_after = int((rec_s.notna() & pub_s.notna() & (rec_s > pub_s)).sum())

    ordered = posts.sort_values(["published_at", "post_id"], kind="mergesort")
    for _, group in ordered.groupby("creator_id", sort=False):
        pub_ns = pd.to_datetime(group["published_at"], utc=True).to_numpy(
            dtype="datetime64[ns]"
        )
        if has_stats_ts:
            rec_vals = pd.to_datetime(
                group["stats_recorded_at"], utc=True, errors="coerce"
            ).to_numpy(dtype="datetime64[ns]")
        else:
            rec_vals = np.full(len(group), np.datetime64("NaT"), dtype="datetime64[ns]")

        end_idx = 0
        for i in range(len(group)):
            cur_pub = pub_ns[i]
            while end_idx < i and pub_ns[end_idx] < cur_pub:
                end_idx += 1
            if end_idx == 0:
                continue

            rows_with_prior += 1
            prior_rec = rec_vals[:end_idx]
            prior_rec_missing = np.isnat(prior_rec)
            if prior_rec_missing.any():
                missing_prior_time += 1
            if (~prior_rec_missing & (prior_rec > cur_pub)).any():
                late_prior_any += 1

            win_start = max(0, end_idx - window)
            win_rec = rec_vals[win_start:end_idx]
            win_rec_missing = np.isnat(win_rec)
            if (~win_rec_missing & (win_rec > cur_pub)).any():
                late_prior_window += 1

    followers_excluded = has_followers and (not has_stats_ts or own_after > 0 or own_missing > 0)
    notes: list[str] = []
    if not has_stats_ts:
        notes.append(
            "stats_recorded_at column is absent: cannot verify when followers, views, "
            "likes, or comments were recorded; followers excluded by default."
        )
    else:
        if own_after > 0:
            notes.append(
                f"{own_after}/{n_rows} rows have stats_recorded_at > published_at "
                "(views/likes crawl timestamp); followers comes from before each post "
                "in data/clean.py (missing where unavailable) and stays excluded from default features."
            )
        if own_missing > 0:
            notes.append(
                f"{own_missing}/{n_rows} rows are missing stats_recorded_at."
            )
        if late_prior_any > 0:
            notes.append(
                f"LEAKAGE LIMIT: {late_prior_any}/{rows_with_prior} rows with prior history "
                f"({late_prior_window} within the last-{window} window) rely on earlier posts "
                "whose views/likes/comments were recorded AFTER the current post was published. "
                "Later engagement accumulation on those earlier posts is not strictly knowable "
                "at publish time."
            )
        if missing_prior_time > 0:
            notes.append(
                f"LEAKAGE LIMIT: {missing_prior_time}/{rows_with_prior} rows with prior history "
                "have at least one earlier post missing stats_recorded_at."
            )

    return PostPublishAudit(
        n_rows=n_rows,
        has_stats_recorded_at_col=has_stats_ts,
        has_followers_col=has_followers,
        own_stats_recorded_after_publish=own_after,
        own_stats_recorded_missing=own_missing,
        rows_with_prior_posts=rows_with_prior,
        rows_with_late_prior_stats_any=late_prior_any,
        rows_with_late_prior_stats_window=late_prior_window,
        rows_with_missing_prior_stats_time=missing_prior_time,
        followers_excluded_by_default=followers_excluded,
        notes=tuple(notes),
    )


_NON_ASCII_RE = re.compile(r"[^\x00-\x7f]+")
_DEL_NON_UPPER_ASCII = bytes(c for c in range(128) if not chr(c).isupper())
_DEL_NON_ALPHA_ASCII = bytes(c for c in range(128) if not chr(c).isalpha())


def _extract_text_features(text_series: pd.Series) -> pd.DataFrame:
    """Compute stateless pre-publish features from post text only."""
    texts = text_series.fillna("").astype(str)
    char_len = texts.str.len().astype(float)
    word_count = texts.str.split().str.len().astype(float)
    has_question = texts.str.contains(r"\?", regex=True).astype(float)
    has_number = texts.str.contains(r"\d", regex=True).astype(float)
    excl_count = texts.str.count(r"!").astype(float)

    n = len(texts)
    upper_counts = np.empty(n, dtype=float)
    alpha_counts = np.empty(n, dtype=float)
    for i, s in enumerate(texts.tolist()):
        asc = s.encode("ascii", "ignore")
        u = len(asc.translate(None, _DEL_NON_UPPER_ASCII))
        a = len(asc.translate(None, _DEL_NON_ALPHA_ASCII))
        if not s.isascii():
            for chunk in _NON_ASCII_RE.findall(s):
                for ch in chunk:
                    if ch.isupper():
                        u += 1
                    if ch.isalpha():
                        a += 1
        upper_counts[i] = u
        alpha_counts[i] = a

    upper_ratio = np.where(alpha_counts > 0, upper_counts / alpha_counts, 0.0)

    return pd.DataFrame(
        {
            "text_char_len": char_len.to_numpy(),
            "text_word_count": word_count.to_numpy(),
            "text_has_question": has_question.to_numpy(),
            "text_has_number": has_number.to_numpy(),
            "text_exclamation_count": excl_count.to_numpy(),
            "text_uppercase_ratio": upper_ratio,
        },
        index=text_series.index,
    )


def _safe_nanmean(arr: np.ndarray) -> float:
    valid = arr[~np.isnan(arr)]
    if valid.size == 0:
        return np.nan
    return float(np.mean(valid))


def _safe_nanmedian(arr: np.ndarray) -> float:
    valid = arr[~np.isnan(arr)]
    if valid.size == 0:
        return np.nan
    return float(np.median(valid))


def _safe_nanstd(arr: np.ndarray) -> float:
    valid = arr[~np.isnan(arr)]
    if valid.size < 2:
        return np.nan
    return float(np.std(valid, ddof=1))


def _safe_nanmin(arr: np.ndarray) -> float:
    valid = arr[~np.isnan(arr)]
    if valid.size == 0:
        return np.nan
    return float(np.min(valid))


def _safe_nanmax(arr: np.ndarray) -> float:
    valid = arr[~np.isnan(arr)]
    if valid.size == 0:
        return np.nan
    return float(np.max(valid))


def build_features(
    posts: pd.DataFrame,
    median_window: int = MEDIAN_WINDOW,
    recent_avg_window: int = RECENT_AVG_WINDOW,
    activity_days: int = RECENT_ACTIVITY_DAYS,
    smoothing: float = TARGET_SMOOTHING,
    include_followers: bool = False,
) -> pd.DataFrame:
    """Build strictly causal features and target for every post.

    For each post ``i``, creator history features and ``prev_views_median_10``
    are computed only from that creator's posts with ``published_at < published_at[i]``.
    Same-timestamp and later posts are never included.

    Target:
        ``target = log((views + smoothing) / (prev_views_median_10 + smoothing))``
    Note: ``smoothing = 1.0`` (the ``+1`` term) is our own choice to handle
    zero view counts/medians safely; it is not specified by the playbook.

    ``followers`` is excluded unless ``include_followers=True`` (in
    ``data/clean.py``, followers come from before each post but are missing
    for 49,745 of 113,242 rows; see ``audit_post_publish_fields``).
    """
    if median_window < 1 or recent_avg_window < 1:
        raise ValueError("Window sizes must be >= 1.")

    df = posts.copy()
    df["published_at"] = pd.to_datetime(df["published_at"], utc=True, errors="coerce")
    if df["published_at"].isna().any():
        raise ValueError("All rows must have valid published_at timestamps.")

    df["text"] = df["text"].fillna("").astype(str)
    df["topic"] = df["topic"].fillna("unknown").astype(str)
    df["creator_id"] = df["creator_id"].astype(str)
    df["post_id"] = df["post_id"].astype(str)
    for col in ("views", "likes", "comments"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if "followers" in df.columns:
        df["followers"] = pd.to_numeric(df["followers"], errors="coerce")

    df = df.sort_values(["published_at", "post_id"], kind="mergesort").reset_index(
        drop=True
    )

    n = len(df)
    history_arrays: dict[str, np.ndarray] = {
        "has_history": np.zeros(n, dtype=float),
        "n_past_posts": np.zeros(n, dtype=float),
        "prev_views_median_10": np.full(n, np.nan, dtype=float),
        "prev_views_mean_10": np.full(n, np.nan, dtype=float),
        "prev_views_std_10": np.full(n, np.nan, dtype=float),
        "prev_views_min_10": np.full(n, np.nan, dtype=float),
        "prev_views_max_10": np.full(n, np.nan, dtype=float),
        "prev_views_last": np.full(n, np.nan, dtype=float),
        "prev_log_views_mean_10": np.full(n, np.nan, dtype=float),
        "prev_likes_mean_10": np.full(n, np.nan, dtype=float),
        "prev_comments_mean_10": np.full(n, np.nan, dtype=float),
        "prev_like_rate_mean_10": np.full(n, np.nan, dtype=float),
        "prev_comment_rate_mean_10": np.full(n, np.nan, dtype=float),
        "days_since_prev_post": np.full(n, np.nan, dtype=float),
        "posts_last_30d": np.zeros(n, dtype=float),
        "prev_same_topic_count": np.zeros(n, dtype=float),
        "prev_same_topic_views_mean": np.full(n, np.nan, dtype=float),
        "recent_avg_views": np.full(n, np.nan, dtype=float),
    }

    activity_delta_ns = int(activity_days * 86400 * 1_000_000_000)

    for _, idx_obj in df.groupby("creator_id", sort=False).groups.items():
        idxs = np.asarray(idx_obj, dtype=int)
        # Preserve global chronological order (already sorted by published_at, post_id).
        idxs.sort()

        pub_ns = df["published_at"].iloc[idxs].to_numpy(dtype="datetime64[ns]").astype(
            np.int64
        )
        views = df["views"].iloc[idxs].to_numpy(dtype=float)
        likes = df["likes"].iloc[idxs].to_numpy(dtype=float)
        comments = df["comments"].iloc[idxs].to_numpy(dtype=float)
        topics = df["topic"].iloc[idxs].to_numpy()

        # Precompute safe per-post rates from each post's own stats; these are
        # only ever sliced with [:end_idx] where pub_ns[j] < pub_ns[i].
        has_likes = bool((~np.isnan(likes)).any())
        has_comments = bool((~np.isnan(comments)).any())
        like_rate = (
            np.where((views > 0) & ~np.isnan(likes), likes / views, np.nan)
            if has_likes
            else None
        )
        comment_rate = (
            np.where((views > 0) & ~np.isnan(comments), comments / views, np.nan)
            if has_comments
            else None
        )

        # Two-pointer advance guarantees strictly earlier timestamps only.
        end_idx = 0
        left_idx = 0
        # Maps topic -> [total_count, valid_view_count, valid_view_sum].
        topic_views_stats: dict[str, list[float]] = {}
        committed_idx = 0

        for pos in range(len(idxs)):
            cur_pub = pub_ns[pos]
            while end_idx < pos and pub_ns[end_idx] < cur_pub:
                end_idx += 1

            while committed_idx < end_idx:
                t_key = topics[committed_idx]
                v_val = views[committed_idx]
                stats = topic_views_stats.get(t_key)
                if stats is None:
                    stats = [0.0, 0.0, 0.0]
                    topic_views_stats[t_key] = stats
                stats[0] += 1.0
                if not np.isnan(v_val):
                    stats[1] += 1.0
                    stats[2] += float(v_val)
                committed_idx += 1

            row_idx = idxs[pos]
            if end_idx == 0:
                continue

            history_arrays["has_history"][row_idx] = 1.0
            history_arrays["n_past_posts"][row_idx] = float(end_idx)

            med_start = max(0, end_idx - median_window)
            avg_start = max(0, end_idx - recent_avg_window)

            win_views = views[med_start:end_idx]
            avg_views = views[avg_start:end_idx]

            history_arrays["prev_views_median_10"][row_idx] = _safe_nanmedian(win_views)
            history_arrays["prev_views_mean_10"][row_idx] = _safe_nanmean(win_views)
            history_arrays["prev_views_std_10"][row_idx] = _safe_nanstd(win_views)
            history_arrays["prev_views_min_10"][row_idx] = _safe_nanmin(win_views)
            history_arrays["prev_views_max_10"][row_idx] = _safe_nanmax(win_views)
            history_arrays["prev_views_last"][row_idx] = float(views[end_idx - 1])
            history_arrays["recent_avg_views"][row_idx] = _safe_nanmean(avg_views)

            valid_views = win_views[~np.isnan(win_views)]
            if valid_views.size > 0:
                history_arrays["prev_log_views_mean_10"][row_idx] = float(
                    np.mean(np.log1p(np.maximum(valid_views, 0.0)))
                )

            if has_likes:
                history_arrays["prev_likes_mean_10"][row_idx] = _safe_nanmean(
                    likes[med_start:end_idx]
                )
                history_arrays["prev_like_rate_mean_10"][row_idx] = _safe_nanmean(
                    like_rate[med_start:end_idx]
                )
            if has_comments:
                history_arrays["prev_comments_mean_10"][row_idx] = _safe_nanmean(
                    comments[med_start:end_idx]
                )
                history_arrays["prev_comment_rate_mean_10"][row_idx] = _safe_nanmean(
                    comment_rate[med_start:end_idx]
                )

            history_arrays["days_since_prev_post"][row_idx] = float(
                (cur_pub - pub_ns[end_idx - 1]) / (86400 * 1_000_000_000)
            )

            cutoff_ns = cur_pub - activity_delta_ns
            while left_idx < end_idx and pub_ns[left_idx] < cutoff_ns:
                left_idx += 1
            history_arrays["posts_last_30d"][row_idx] = float(end_idx - left_idx)

            stats = topic_views_stats.get(topics[pos])
            if stats is not None:
                history_arrays["prev_same_topic_count"][row_idx] = stats[0]
                if stats[1] > 0.0:
                    history_arrays["prev_same_topic_views_mean"][row_idx] = (
                        stats[2] / stats[1]
                    )

    history_df = pd.DataFrame(history_arrays, index=df.index)

    # Pre-publish timestamp features (UTC).
    weekday = df["published_at"].dt.day_of_week.astype(float)
    hour = df["published_at"].dt.hour.astype(float)
    time_df = pd.DataFrame(
        {
            "weekday": weekday,
            "hour": hour,
            "is_weekend": (weekday >= 5).astype(float),
        },
        index=df.index,
    )

    text_df = _extract_text_features(df["text"])

    out = pd.concat([df, history_df, time_df, text_df], axis=1)

    # Target: log((views + smoothing) / (prev_views_median_10 + smoothing)).
    # smoothing = 1.0 is our own choice for zero-safety (not specified in playbook).
    prev_med = out["prev_views_median_10"]
    valid_target = (
        out["views"].notna()
        & prev_med.notna()
        & (out["views"] >= 0)
        & (prev_med >= 0)
    )
    out["target"] = np.nan
    out.loc[valid_target, "target"] = np.log(
        (out.loc[valid_target, "views"] + smoothing)
        / (prev_med.loc[valid_target] + smoothing)
    )

    # Track exact feature column list on attrs for downstream scripts.
    feature_cols = list(DEFAULT_NUMERIC_FEATURES) + list(CATEGORICAL_FEATURES)
    if include_followers and "followers" in out.columns:
        feature_cols.append("followers")
    out.attrs["feature_columns"] = feature_cols
    out.attrs["target_smoothing"] = smoothing
    out.attrs["source_path"] = posts.attrs.get("source_path")
    out.attrs["is_fake_sample"] = posts.attrs.get("is_fake_sample", False)
    return out


def split_by_date(
    df: pd.DataFrame,
    train_frac: float = TRAIN_FRAC,
    val_frac: float = VAL_FRAC,
) -> ChronologicalSplit:
    """Split posts chronologically into oldest (train), middle (val), newest (test).

    Boundary timestamps stay together so identical ``published_at`` values never
    straddle two splits.
    """
    if not (0 < train_frac < 1 and 0 < val_frac < 1 and train_frac + val_frac < 1):
        raise ValueError("train_frac and val_frac must be in (0, 1) and sum to < 1.")

    ordered = df.sort_values(["published_at", "post_id"], kind="mergesort").reset_index(
        drop=True
    )
    n = len(ordered)
    if n < 3:
        raise ValueError(f"Need at least 3 rows for train/val/test split, got {n}.")

    train_idx = max(0, min(n - 3, int(n * train_frac) - 1))
    val_idx = max(train_idx + 1, min(n - 2, int(n * (train_frac + val_frac)) - 1))

    train_end = pd.Timestamp(ordered["published_at"].iloc[train_idx])
    val_end = pd.Timestamp(ordered["published_at"].iloc[val_idx])

    train = ordered[ordered["published_at"] <= train_end].copy()
    val = ordered[
        (ordered["published_at"] > train_end) & (ordered["published_at"] <= val_end)
    ].copy()
    test = ordered[ordered["published_at"] > val_end].copy()

    if val.empty or test.empty or train.empty:
        raise ValueError(
            "Chronological split produced an empty partition due to tied timestamps "
            f"(train={len(train)}, val={len(val)}, test={len(test)})."
        )

    for part in (train, val, test):
        part.attrs = dict(df.attrs)

    return ChronologicalSplit(
        train=train,
        val=val,
        test=test,
        train_end=train_end,
        val_end=val_end,
    )


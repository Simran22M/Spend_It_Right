"""Trend Scout agent for Spend It Right.

Produces topic trajectory summaries matching ``shared/schema.md``:
    topic, direction, growth, evidence, as_of

Guardrails:
    - Strictly no data leakage: only posts published strictly before ``as_of``
      (``published_at < as_of_utc``) are used for topic discovery, creator
      view baselines, weekly counts, relative-view growth, and projections.
    - Creator-normalized relative views: each post's views are divided by its
      creator's own pre-``as_of`` median views so creator-mix shifts do not
      masquerade as topic trends.
    - Plain-language evidence citing only numbers computed directly from the
      filtered real posts.
"""

from __future__ import annotations

import argparse
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_POSTS_PATH = Path("data/processed/posts.csv")
DEFAULT_TRENDS_PATH = Path("data/processed/trends.csv")
DEFAULT_AS_OF = "2019-07-01"

TRENDS_COLUMNS: list[str] = ["topic", "direction", "growth", "evidence", "as_of"]
REQUIRED_POST_COLUMNS = frozenset({"creator_id", "published_at", "topic", "views"})
VALID_DIRECTIONS = frozenset({"rising", "flat", "falling", "unsure"})


def _parse_as_of(as_of: str | date | datetime | pd.Timestamp) -> tuple[pd.Timestamp, str]:
    """Parse ``as_of`` as a UTC cutoff timestamp and ``YYYY-MM-DD`` date label."""
    if isinstance(as_of, pd.Timestamp):
        ts = as_of.tz_localize("UTC") if as_of.tzinfo is None else as_of.tz_convert("UTC")
    elif isinstance(as_of, datetime):
        ts = pd.Timestamp(as_of)
        ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
    elif isinstance(as_of, date):
        ts = pd.Timestamp(as_of.year, as_of.month, as_of.day, tz="UTC")
    elif isinstance(as_of, str):
        raw = as_of.strip()
        if not raw:
            raise ValueError("as_of must not be empty.")
        ts = pd.Timestamp(raw)
        ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
    else:
        raise TypeError(f"Unsupported as_of type: {type(as_of).__name__}.")

    return ts, ts.strftime("%Y-%m-%d")


def _linear_forecast_avg(x: np.ndarray, y: np.ndarray, future_x: np.ndarray) -> float:
    """Fit a simple straight-line trend and return its clamped average on ``future_x``."""
    if len(x) == 0:
        return 0.0
    if len(x) < 2 or np.allclose(x, x[0]):
        return max(0.0, float(np.mean(y)))
    slope, intercept = np.polyfit(x.astype(float), y.astype(float), deg=1)
    preds = slope * future_x.astype(float) + intercept
    return max(0.0, float(np.mean(preds)))


def trend_scout(
    posts: pd.DataFrame,
    as_of: str | date | datetime | pd.Timestamp,
    *,
    recent_weeks: int = 8,
    earlier_weeks: int = 8,
    forecast_weeks: int = 4,
    min_window_posts: int = 15,
    min_active_weeks: int = 3,
    growth_threshold: float = 0.10,
) -> pd.DataFrame:
    """Estimate per-topic trend direction, growth, and plain-language evidence.

    Parameters
    ----------
    posts:
        DataFrame with at least ``creator_id``, ``published_at``, ``topic``,
        and ``views`` columns (matching ``shared/schema.md`` ``posts.csv``).
    as_of:
        Cutoff date/timestamp. Only posts with ``published_at < as_of`` are used.
    recent_weeks, earlier_weeks:
        Sizes (in weeks) of the two non-overlapping comparison windows
        immediately before ``as_of``.
    forecast_weeks:
        Number of weeks ahead to project with a simple linear trend.
    min_window_posts:
        Minimum usable posts required in EACH comparison window to call a trend;
        otherwise the topic is marked ``unsure``.
    min_active_weeks:
        Minimum non-empty weeks required in EACH comparison window to call a
        trend; otherwise the topic is marked ``unsure``.
    growth_threshold:
        Absolute relative-view growth threshold separating ``flat`` from
        ``rising`` / ``falling`` (default ``0.10`` = ±10%).
    """
    missing = REQUIRED_POST_COLUMNS - set(posts.columns)
    if missing:
        raise ValueError(f"posts is missing required column(s): {sorted(missing)}")
    if recent_weeks < 1 or earlier_weeks < 1 or forecast_weeks < 1:
        raise ValueError("recent_weeks, earlier_weeks, and forecast_weeks must be >= 1.")
    if growth_threshold < 0:
        raise ValueError("growth_threshold must be >= 0.")

    cutoff_utc, as_of_str = _parse_as_of(as_of)

    if posts.empty:
        return pd.DataFrame(columns=TRENDS_COLUMNS)

    # STRICT NO-LEAKAGE FILTER: drop everything on or after as_of immediately.
    df = posts.loc[:, ["creator_id", "published_at", "topic", "views"]].copy()
    df["published_dt"] = pd.to_datetime(df["published_at"], utc=True, errors="coerce")
    df = df.loc[df["published_dt"].notna() & (df["published_dt"] < cutoff_utc)].copy()

    if df.empty:
        return pd.DataFrame(columns=TRENDS_COLUMNS)

    df["views_num"] = pd.to_numeric(df["views"], errors="coerce")
    df = df.loc[df["views_num"].notna() & (df["views_num"] >= 0)].copy()
    df["topic_str"] = df["topic"].astype(str).str.strip()
    df = df.loc[df["topic_str"] != ""].copy()

    if df.empty:
        return pd.DataFrame(columns=TRENDS_COLUMNS)

    # Creator baseline strictly from pre-as_of posts (neutralizes mega-creator skew).
    creator_medians = df.groupby("creator_id")["views_num"].median()
    df["creator_median_views"] = df["creator_id"].map(creator_medians)
    df["rel_views"] = np.where(
        df["creator_median_views"] > 0,
        df["views_num"] / df["creator_median_views"],
        np.nan,
    )

    total_weeks = earlier_weeks + recent_weeks
    window_start = cutoff_utc - pd.Timedelta(weeks=total_weeks)

    # Restrict weekly comparison to [as_of - (earlier + recent) weeks, as_of).
    window_df = df.loc[df["published_dt"] >= window_start].copy()
    week_seconds = 7.0 * 86400.0
    window_df["week_idx"] = np.floor(
        (window_df["published_dt"] - window_start).dt.total_seconds() / week_seconds
    ).astype(int)
    window_df = window_df.loc[
        (window_df["week_idx"] >= 0) & (window_df["week_idx"] < total_weeks)
    ].copy()

    all_topics = sorted(df["topic_str"].unique())
    all_week_x = np.arange(total_weeks, dtype=float)
    future_x = np.arange(total_weeks, total_weeks + forecast_weeks, dtype=float)

    rows: list[dict[str, object]] = []
    for topic in all_topics:
        sub = window_df.loc[window_df["topic_str"] == topic]
        earlier = sub.loc[sub["week_idx"] < earlier_weeks]
        recent = sub.loc[sub["week_idx"] >= earlier_weeks]

        earlier_usable = earlier.loc[earlier["rel_views"].notna()]
        recent_usable = recent.loc[recent["rel_views"].notna()]

        earlier_n = int(len(earlier_usable))
        recent_n = int(len(recent_usable))
        earlier_active_w = int(earlier_usable["week_idx"].nunique())
        recent_active_w = int(recent_usable["week_idx"].nunique())

        if (
            earlier_n < min_window_posts
            or recent_n < min_window_posts
            or earlier_active_w < min_active_weeks
            or recent_active_w < min_active_weeks
        ):
            evidence = (
                f"Too little recent data: {earlier_n} posts across {earlier_active_w} "
                f"active weeks in prior {earlier_weeks}w and {recent_n} posts across "
                f"{recent_active_w} active weeks in recent {recent_weeks}w "
                f"(need at least {min_window_posts} posts and {min_active_weeks} active "
                f"weeks per window)."
            )
            rows.append(
                {
                    "topic": topic,
                    "direction": "unsure",
                    "growth": np.nan,
                    "evidence": evidence,
                    "as_of": as_of_str,
                }
            )
            continue

        earlier_rel = float(earlier_usable["rel_views"].median())
        recent_rel = float(recent_usable["rel_views"].median())
        if earlier_rel <= 0:
            rows.append(
                {
                    "topic": topic,
                    "direction": "unsure",
                    "growth": np.nan,
                    "evidence": (
                        f"Prior {earlier_weeks}-week creator-adjusted median views were "
                        "zero; cannot compute reliable growth."
                    ),
                    "as_of": as_of_str,
                }
            )
            continue

        growth = (recent_rel - earlier_rel) / earlier_rel
        growth_rounded = round(growth, 4)

        if growth >= growth_threshold:
            direction = "rising"
        elif growth <= -growth_threshold:
            direction = "falling"
        else:
            direction = "flat"

        earlier_per_week = earlier_n / float(earlier_weeks)
        recent_per_week = recent_n / float(recent_weeks)
        posts_pct = ((recent_per_week - earlier_per_week) / earlier_per_week) * 100.0
        views_pct = growth * 100.0

        # Simple 4-week straight-line projection from the 16 weekly buckets.
        weekly_counts = (
            sub.groupby("week_idx").size().reindex(range(total_weeks), fill_value=0).to_numpy(dtype=float)
        )
        proj_posts_per_week = _linear_forecast_avg(all_week_x, weekly_counts, future_x)

        weekly_rel = sub.loc[sub["rel_views"].notna()].groupby("week_idx")["rel_views"].median()
        proj_rel_views = _linear_forecast_avg(
            weekly_rel.index.to_numpy(dtype=float),
            weekly_rel.to_numpy(dtype=float),
            future_x,
        )

        evidence = (
            f"Weekly posts changed from {earlier_per_week:.1f} to {recent_per_week:.1f} "
            f"({posts_pct:+.1f}%); creator-adjusted median views changed "
            f"{views_pct:+.1f}% vs prior {earlier_weeks}w ({earlier_rel:.2f}x to "
            f"{recent_rel:.2f}x). Next {forecast_weeks}w linear projection: "
            f"~{proj_posts_per_week:.1f} posts/wk and ~{proj_rel_views:.2f}x relative views."
        )
        rows.append(
            {
                "topic": topic,
                "direction": direction,
                "growth": growth_rounded,
                "evidence": evidence,
                "as_of": as_of_str,
            }
        )

    return pd.DataFrame(rows, columns=TRENDS_COLUMNS)


def run_trend_scout(
    posts_path: str | Path = DEFAULT_POSTS_PATH,
    as_of: str = DEFAULT_AS_OF,
    output_path: str | Path = DEFAULT_TRENDS_PATH,
) -> pd.DataFrame:
    """Load ``posts.csv``, run ``trend_scout``, and write ``trends.csv``."""
    posts = pd.read_csv(
        posts_path,
        usecols=["creator_id", "published_at", "topic", "views"],
    )
    trends = trend_scout(posts, as_of=as_of)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    trends.to_csv(out, index=False)
    return trends


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Trend Scout on posts.csv.")
    parser.add_argument("--posts", type=Path, default=DEFAULT_POSTS_PATH)
    parser.add_argument("--as-of", type=str, default=DEFAULT_AS_OF)
    parser.add_argument("--output", type=Path, default=DEFAULT_TRENDS_PATH)
    args = parser.parse_args()

    trends = run_trend_scout(args.posts, as_of=args.as_of, output_path=args.output)
    print(f"Saved {len(trends)} topic trend rows to {args.output} (as_of={args.as_of})")
    print(trends.to_string(index=False))


if __name__ == "__main__":
    main()

"""Simulated INR creator pricing for Spend It Right.

Every price produced by this module is **SIMULATED** (`simulated = True`) and
must be labelled as simulated in the app, outputs, and reports.

Data leakage note:
    Only posts with ``published_at < as_of`` (UTC) are used to build creator
    statistics. If the input dataset only provides snapshot follower counts
    recorded after publishing, document that limitation in the report.

Built-in formulas (all multiplied by deterministic noise in [0.90, 1.10]):
    - ``blended`` (default):
        ``(0.20 * followers + 0.50 * recent_median_views) * noise``
        (INR 200 per 1k followers + INR 500 CPM on past median views.)
    - ``cpm``:
        ``(0.90 * recent_median_views) * noise``
        (INR 900 CPM on past median views.)
    - ``followers``:
        ``(0.50 * followers) * noise``
        (INR 500 per 1k followers.)

Missing followers:
    Creators whose follower count is missing/null before ``as_of`` are **not**
    treated as having 0 followers. When using a follower-dependent formula
    (``blended`` or ``followers``), those creators are priced with the ``cpm``
    formula instead and the count of affected creators is printed.

Post-processing:
    Prices are rounded to the nearest ``round_to`` (default INR 1,000) and
    floored at ``min_price_inr`` (default INR 5,000) so small creators remain
    differentiated above zero.

Determinism:
    Noise is seeded per ``(seed, creator_id)`` using SHA-256 (default
    ``seed=42``), so results are reproducible and independent of row order or
    which other creators are included in the input table.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Callable, Mapping

import numpy as np
import pandas as pd

PriceFormula = Callable[["CreatorStats", np.random.Generator], float]

PRICES_COLUMNS = ["creator_id", "price_inr", "simulated"]
REQUIRED_POST_COLUMNS = {"creator_id", "published_at", "views"}

DEFAULT_SEED = 42
DEFAULT_RECENT_POSTS = 10
DEFAULT_MIN_PRICE_INR = 5_000.0
DEFAULT_ROUND_TO = 1_000

NOISE_LOW = 0.90
NOISE_HIGH = 1.10


@dataclass(frozen=True)
class CreatorStats:
    """Pre-``as_of`` summary stats for one anonymous creator."""

    creator_id: str
    followers: float | None
    recent_median_views: float
    recent_avg_views: float
    avg_engagement_rate: float
    n_past_posts: int


def _blended_formula(stats: CreatorStats, rng: np.random.Generator) -> float:
    """INR 200 per 1k followers + INR 500 CPM on past median views, with noise."""
    if stats.followers is None:
        raise ValueError("blended formula requires followers; use cpm fallback.")
    base = 0.20 * stats.followers + 0.50 * stats.recent_median_views
    return float(base * rng.uniform(NOISE_LOW, NOISE_HIGH))


def _cpm_formula(stats: CreatorStats, rng: np.random.Generator) -> float:
    """INR 900 CPM on past median views, with noise."""
    base = 0.90 * stats.recent_median_views
    return float(base * rng.uniform(NOISE_LOW, NOISE_HIGH))


def _followers_formula(stats: CreatorStats, rng: np.random.Generator) -> float:
    """INR 500 per 1k followers, with noise."""
    if stats.followers is None:
        raise ValueError("followers formula requires followers; use cpm fallback.")
    base = 0.50 * stats.followers
    return float(base * rng.uniform(NOISE_LOW, NOISE_HIGH))


FORMULAS: Mapping[str, PriceFormula] = {
    "blended": _blended_formula,
    "cpm": _cpm_formula,
    "followers": _followers_formula,
}

_NEEDS_FOLLOWERS = {"blended", "followers"}


def _to_utc_timestamp(value: str | date | datetime | pd.Timestamp) -> pd.Timestamp:
    """Convert a date or timestamp input into a timezone-aware UTC Timestamp."""
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        return ts.tz_localize("UTC")
    return ts.tz_convert("UTC")


def _creator_rng(seed: int, creator_id: str) -> np.random.Generator:
    """Return a deterministic RNG keyed on ``(seed, creator_id)``."""
    digest = hashlib.sha256(f"{seed}:{creator_id}".encode("utf-8")).digest()
    derived_seed = int.from_bytes(digest[:8], byteorder="big", signed=False)
    return np.random.default_rng(derived_seed)


def compute_creator_stats(
    posts: pd.DataFrame,
    as_of: str | date | datetime | pd.Timestamp,
    n_recent_posts: int = DEFAULT_RECENT_POSTS,
) -> dict[str, CreatorStats]:
    """Compute pre-``as_of`` stats per creator strictly from earlier posts.

    Args:
        posts: DataFrame following ``shared/schema.md`` ``posts.csv`` (requires
            at least ``creator_id``, ``published_at``, and ``views``).
        as_of: Planning cutoff date/time; only rows with
            ``published_at < as_of`` are used.
        n_recent_posts: Maximum number of most recent posts per creator used
            for median/average views and engagement rate.

    Returns:
        Mapping from anonymous ``creator_id`` to ``CreatorStats``.
    """
    if n_recent_posts <= 0:
        raise ValueError("n_recent_posts must be positive.")

    missing = REQUIRED_POST_COLUMNS - set(posts.columns)
    if missing:
        raise ValueError(f"posts is missing required column(s): {sorted(missing)}")

    if posts.empty:
        return {}

    cutoff = _to_utc_timestamp(as_of)
    df = posts.copy()
    df["published_at"] = pd.to_datetime(df["published_at"], utc=True, errors="raise")
    df = df[df["published_at"] < cutoff]

    if df.empty:
        return {}

    df["views"] = pd.to_numeric(df["views"], errors="raise").clip(lower=0.0)
    has_followers = "followers" in df.columns
    has_likes = "likes" in df.columns
    has_comments = "comments" in df.columns

    if has_followers:
        df["followers"] = pd.to_numeric(df["followers"], errors="coerce")
    if has_likes:
        df["likes"] = pd.to_numeric(df["likes"], errors="coerce").fillna(0.0).clip(lower=0.0)
    if has_comments:
        df["comments"] = (
            pd.to_numeric(df["comments"], errors="coerce").fillna(0.0).clip(lower=0.0)
        )

    df = df.sort_values("published_at", kind="mergesort")

    stats_by_creator: dict[str, CreatorStats] = {}
    for creator_id, group in df.groupby("creator_id", sort=True):
        recent = group.tail(n_recent_posts)

        followers: float | None = None
        if has_followers:
            valid_followers = group["followers"].dropna()
            if not valid_followers.empty:
                followers = float(valid_followers.iloc[-1])

        median_views = float(recent["views"].median())
        avg_views = float(recent["views"].mean())

        if has_likes or has_comments:
            interactions = (
                (recent["likes"] if has_likes else 0.0)
                + (recent["comments"] if has_comments else 0.0)
            )
            denominators = recent["views"].where(recent["views"] > 0, np.nan)
            rates = (interactions / denominators).dropna()
            avg_eng_rate = float(rates.mean()) if not rates.empty else 0.0
        else:
            avg_eng_rate = 0.0

        stats_by_creator[str(creator_id)] = CreatorStats(
            creator_id=str(creator_id),
            followers=followers,
            recent_median_views=median_views,
            recent_avg_views=avg_views,
            avg_engagement_rate=avg_eng_rate,
            n_past_posts=int(len(group)),
        )

    return stats_by_creator


def estimate_prices(
    posts: pd.DataFrame,
    as_of: str | date | datetime | pd.Timestamp,
    formula: str | PriceFormula = "blended",
    seed: int = DEFAULT_SEED,
    n_recent_posts: int = DEFAULT_RECENT_POSTS,
    min_price_inr: float = DEFAULT_MIN_PRICE_INR,
    round_to: int = DEFAULT_ROUND_TO,
) -> pd.DataFrame:
    """Estimate simulated per-post INR prices using only data before ``as_of``.

    Args:
        posts: DataFrame following ``shared/schema.md`` ``posts.csv``.
        as_of: Planning cutoff date/time; posts at or after ``as_of`` are ignored.
        formula: One of ``"blended"``, ``"cpm"``, ``"followers"``, or a custom
            callable ``(stats: CreatorStats, rng: np.random.Generator) -> float``.
        seed: Fixed seed for reproducible simulated noise.
        n_recent_posts: Window of most recent posts before ``as_of``.
        min_price_inr: Minimum simulated price floor in INR (default 5,000).
        round_to: Rounding increment in INR (default 1,000).

    Returns:
        DataFrame with exact columns ``["creator_id", "price_inr", "simulated"]``,
        sorted by ``creator_id``, with ``simulated`` always ``True``.
    """
    if min_price_inr <= 0:
        raise ValueError("min_price_inr must be positive.")
    if round_to <= 0:
        raise ValueError("round_to must be positive.")

    formula_name: str | None
    if isinstance(formula, str):
        formula_name = formula.strip().lower()
        if formula_name not in FORMULAS:
            raise ValueError(
                f"Unknown formula '{formula}'. Choose from: {sorted(FORMULAS)}"
            )
        formula_fn = FORMULAS[formula_name]
    elif callable(formula):
        formula_name = None
        formula_fn = formula
    else:
        raise TypeError("formula must be a built-in formula name or a callable.")

    stats_by_creator = compute_creator_stats(
        posts=posts, as_of=as_of, n_recent_posts=n_recent_posts
    )
    if not stats_by_creator:
        return pd.DataFrame(columns=PRICES_COLUMNS).astype(
            {"creator_id": "object", "price_inr": "float64", "simulated": "bool"}
        )

    rows: list[dict[str, object]] = []
    cpm_fallback_count = 0

    for creator_id in sorted(stats_by_creator):
        stats = stats_by_creator[creator_id]
        rng = _creator_rng(seed, creator_id)

        if formula_name in _NEEDS_FOLLOWERS and stats.followers is None:
            raw_price = _cpm_formula(stats, rng)
            cpm_fallback_count += 1
        else:
            raw_price = float(formula_fn(stats, rng))

        rounded_price = round(raw_price / round_to) * round_to
        price_inr = float(max(min_price_inr, rounded_price))
        rows.append(
            {
                "creator_id": creator_id,
                "price_inr": price_inr,
                "simulated": True,
            }
        )

    if cpm_fallback_count > 0:
        print(
            f"[prices] {cpm_fallback_count} creator(s) had missing follower counts "
            f"before as_of and were priced using the 'cpm' formula instead of "
            f"'{formula_name}'."
        )

    return pd.DataFrame(rows, columns=PRICES_COLUMNS)


def save_prices(prices_df: pd.DataFrame, output_path: str | Path) -> Path:
    """Validate and save simulated prices to ``prices.csv`` format.

    Enforces exact schema columns, positive prices, and lowercase ``true`` for
    every row's ``simulated`` field.
    """
    missing = set(PRICES_COLUMNS) - set(prices_df.columns)
    if missing:
        raise ValueError(f"prices_df is missing required column(s): {sorted(missing)}")

    out = prices_df[PRICES_COLUMNS].copy()
    if not out.empty:
        if (pd.to_numeric(out["price_inr"], errors="raise") <= 0).any():
            raise ValueError("All prices must be strictly positive.")
        out["simulated"] = "true"

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    return path

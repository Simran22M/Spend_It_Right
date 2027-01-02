"""Backtest ``make_plan`` (balanced) vs a most-followed baseline inside the test period.

At multiple start dates ``as_of`` inside the held-out test period:
- Trains NOTHING new (uses saved LightGBM boosters + validation-only calibration).
- Builds ``predictions``, ``trends``, ``audit``, and ``prices`` (for all 3 built-in
  formulas: ``blended``, ``cpm``, ``followers``) using ONLY posts with
  ``published_at < as_of``.
- Compares ``make_plan`` (balanced defaults) against a greedy most-followed plan
  using the exact same budget, prices, max posts per creator, and max share cap.
- Scores realized views over ``[as_of, as_of + horizon_days)`` chronologically for
  the booked post count; any booked post with no matching post counts as ``0`` views,
  and the count of creators who did not post is reported explicitly.
- Notes that ``followers`` in ``data/clean.py`` come from strictly before each
  post (``datetime < published_at``), but are missing for 49,745 of 113,242 rows
  (missing-follower creators fall back to ``cpm`` pricing and are omitted from
  the most-followed ranking). Views and likes were crawled in Oct-Nov 2019.
- Reuses ``data/processed/audit_brand_cache.json`` if present and defaults
  ``audit_use_llm=False`` so no large unapproved LLM batch is launched.

Usage:
    python -m model.plan_test --input data/processed/posts.csv
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

from agents.audit import DEFAULT_CACHE_PATH as DEFAULT_AUDIT_CACHE_PATH
from agents.audit import audit as run_audit_agent
from agents.trend import trend_scout
from model.config import REAL_DATA_PATH, resolve_input_path
from model.features import load_posts
from model.predict import predict
from model.train_lgbm import DEFAULT_OUTPUT_DIR
from planner.plan import (
    DEFAULT_MAX_CREATOR_SHARE,
    DEFAULT_MAX_POSTS_PER_CREATOR,
    DEFAULT_RISK_PENALTY,
    DEFAULT_SEED,
    make_plan,
)
from planner.prices import estimate_prices

DEFAULT_START_DATES: tuple[str, ...] = (
    "2018-10-01",
    "2018-12-01",
    "2019-02-01",
    "2019-04-01",
)
DEFAULT_PRICE_FORMULAS: tuple[str, ...] = ("blended", "cpm", "followers")
DEFAULT_BUDGET_INR = 1_000_000.0
DEFAULT_HORIZON_DAYS = 60
DEFAULT_RESULTS_PATH = DEFAULT_OUTPUT_DIR / "plan_test_results.json"


def _parse_utc(value: str | pd.Timestamp) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def build_most_followed_plan(
    past_posts: pd.DataFrame,
    prices: pd.DataFrame,
    budget: float,
    *,
    max_posts_per_creator: int = DEFAULT_MAX_POSTS_PER_CREATOR,
    max_creator_share: float = DEFAULT_MAX_CREATOR_SHARE,
) -> dict[str, Any]:
    """Greedy baseline picking highest-follower creators under identical budget/limits.

    Uses only rows already filtered to ``published_at < as_of``. In
    ``data/clean.py``, ``followers`` come from strictly before each post
    (``datetime < published_at``) but are missing for 49,745 of 113,242 rows;
    creators without follower counts are omitted from this ranking.
    """
    price_map = {
        str(row.creator_id): float(row.price_inr)
        for row in prices.itertuples(index=False)
        if float(row.price_inr) > 0
    }

    if "followers" not in past_posts.columns:
        return {"items": [], "total_spend": 0.0, "budget": float(budget)}

    ordered = past_posts.sort_values(["published_at", "post_id"], kind="mergesort")
    latest_followers: list[tuple[float, str]] = []
    for cid, grp in ordered.groupby("creator_id", sort=True):
        cid_s = str(cid)
        if cid_s not in price_map:
            continue
        vals = pd.to_numeric(grp["followers"], errors="coerce").dropna()
        if vals.empty:
            continue
        latest_followers.append((float(vals.iloc[-1]), cid_s))

    # Highest followers first; deterministic tie-break by creator_id.
    latest_followers.sort(key=lambda item: (-item[0], item[1]))

    cap = max_creator_share * float(budget)
    remaining = float(budget)
    items: list[dict[str, Any]] = []

    for fol, cid in latest_followers:
        price = price_map[cid]
        if price <= 0 or price > cap or price > remaining:
            continue
        n_posts = min(
            max_posts_per_creator,
            int(cap // price),
            int(remaining // price),
        )
        if n_posts <= 0:
            continue
        spend = round(price * n_posts, 2)
        items.append(
            {
                "creator_id": cid,
                "posts": int(n_posts),
                "spend": spend,
                "followers_snapshot": fol,
            }
        )
        remaining -= spend

    total_spend = round(sum(item["spend"] for item in items), 2)
    return {"items": items, "total_spend": total_spend, "budget": float(budget)}


def score_plan_realized_views(
    plan_items: Sequence[dict[str, Any]],
    future_posts: pd.DataFrame,
) -> dict[str, Any]:
    """Score booked post slots against real posts in ``[as_of, as_of + horizon)``.

    Takes each booked creator's first ``posts`` chronological posts in the
    future window. Any missing slot (including creators who never posted at all)
    counts as ``0`` views.
    """
    if not plan_items:
        return {
            "creators_booked": 0,
            "posts_booked": 0,
            "posts_observed": 0,
            "creators_no_post": 0,
            "missing_booked_posts": 0,
            "realized_total_views": 0.0,
        }

    future_sorted = future_posts.sort_values(["published_at", "post_id"], kind="mergesort")
    views_by_creator: dict[str, list[float]] = {}
    for row in future_sorted.itertuples(index=False):
        v = pd.to_numeric(row.views, errors="coerce")
        if pd.isna(v):
            continue
        views_by_creator.setdefault(str(row.creator_id), []).append(max(0.0, float(v)))

    creators_booked = len(plan_items)
    posts_booked = 0
    posts_observed = 0
    creators_no_post = 0
    missing_booked_posts = 0
    realized_total = 0.0

    for item in plan_items:
        cid = str(item["creator_id"])
        k = int(item["posts"])
        posts_booked += k
        actuals = views_by_creator.get(cid, [])
        if not actuals:
            creators_no_post += 1
            missing_booked_posts += k
            continue
        taken = actuals[:k]
        posts_observed += len(taken)
        missing_booked_posts += max(0, k - len(taken))
        realized_total += sum(taken)

    return {
        "creators_booked": int(creators_booked),
        "posts_booked": int(posts_booked),
        "posts_observed": int(posts_observed),
        "creators_no_post": int(creators_no_post),
        "missing_booked_posts": int(missing_booked_posts),
        "realized_total_views": float(realized_total),
    }


def run_plan_backtest(
    input_path: Path = REAL_DATA_PATH,
    artifacts_dir: Path = DEFAULT_OUTPUT_DIR,
    start_dates: Sequence[str] = DEFAULT_START_DATES,
    price_formulas: Sequence[str] = DEFAULT_PRICE_FORMULAS,
    budget: float = DEFAULT_BUDGET_INR,
    horizon_days: int = DEFAULT_HORIZON_DAYS,
    seed: int = DEFAULT_SEED,
    audit_use_llm: bool = False,
    audit_cache_path: Path = DEFAULT_AUDIT_CACHE_PATH,
    results_path: Path = DEFAULT_RESULTS_PATH,
    goal: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run balanced ``make_plan`` vs most-followed backtest across dates and formulas."""
    t_start = time.perf_counter()
    meta_path = artifacts_dir / "metadata.json"
    if not meta_path.exists():
        raise FileNotFoundError(
            f"Missing metadata.json in {artifacts_dir}. Run `python -m model.train_lgbm` first."
        )
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    val_end = _parse_utc(meta["split"]["val_end"])

    posts = load_posts(input_path)
    max_post_ts = posts["published_at"].max()
    # Pre-post follower missingness note (confirmed in data/clean.py: datetime < published_at).
    missing_followers_rows = (
        int(pd.to_numeric(posts["followers"], errors="coerce").isna().sum())
        if "followers" in posts.columns
        else len(posts)
    )
    followers_note = (
        f"followers come from strictly before each post (data/clean.py) "
        f"but are missing for {missing_followers_rows}/{len(posts)} rows."
    )

    plan_goal: dict[str, Any] = {} if goal is None else goal
    audit_cache_exists = audit_cache_path.exists()
    print("=== Spend It Right: Test-Period Plan Backtest (Balanced vs Most-Followed) ===")
    print(f"Input: {input_path} | Budget: INR {budget:,.0f} | Horizon: {horizon_days} days")
    print(f"Start dates: {list(start_dates)} | Price formulas: {list(price_formulas)}")
    print(
        f"Audit LLM enabled: {audit_use_llm} | "
        f"Audit cache present: {audit_cache_exists} ({audit_cache_path})"
    )
    print(f"NOTE: {followers_note}")

    runs: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_pred_path = Path(tmpdir) / "predictions.csv"

        for as_of_str in start_dates:
            as_of_ts = _parse_utc(as_of_str)
            if as_of_ts <= val_end:
                raise ValueError(
                    f"Start date {as_of_str} is not inside the test period (> {val_end.date()})."
                )
            horizon_end_ts = as_of_ts + pd.Timedelta(days=horizon_days)
            if horizon_end_ts > max_post_ts + pd.Timedelta(days=1):
                print(
                    f"  [note] {as_of_str} + {horizon_days}d ends at {horizon_end_ts.date()}, "
                    f"slightly after last dataset post ({max_post_ts.date()})."
                )

            past_posts = posts[posts["published_at"] < as_of_ts].copy()
            future_posts = posts[
                (posts["published_at"] >= as_of_ts)
                & (posts["published_at"] < horizon_end_ts)
            ].copy()

            # Build predictions, trends, and audit strictly from posts < as_of.
            preds_df = predict(
                as_of=as_of_str,
                topics=None,
                artifacts_dir=artifacts_dir,
                output_path=tmp_pred_path,
                posts_df=past_posts,
            )
            trends_df = trend_scout(past_posts, as_of=as_of_str)
            audit_df = run_audit_agent(
                past_posts,
                as_of=as_of_str,
                use_llm=audit_use_llm,
                cache_path=audit_cache_path,
            )

            for formula in price_formulas:
                prices_df = estimate_prices(
                    past_posts,
                    as_of=as_of_str,
                    formula=formula,
                    seed=seed,
                )

                plan = make_plan(
                    budget=budget,
                    goal=plan_goal,
                    predictions=preds_df,
                    trends=trends_df,
                    audit=audit_df,
                    prices=prices_df,
                    risk_penalty=DEFAULT_RISK_PENALTY,
                    max_creator_share=DEFAULT_MAX_CREATOR_SHARE,
                    max_posts_per_creator=DEFAULT_MAX_POSTS_PER_CREATOR,
                    seed=seed,
                    as_of=as_of_str,
                )
                mf_plan = build_most_followed_plan(
                    past_posts=past_posts,
                    prices=prices_df,
                    budget=budget,
                    max_posts_per_creator=DEFAULT_MAX_POSTS_PER_CREATOR,
                    max_creator_share=DEFAULT_MAX_CREATOR_SHARE,
                )

                plan_score = score_plan_realized_views(plan["items"], future_posts)
                mf_score = score_plan_realized_views(mf_plan["items"], future_posts)

                p_views = plan_score["realized_total_views"]
                m_views = mf_score["realized_total_views"]
                if p_views > m_views:
                    winner = "make_plan"
                elif m_views > p_views:
                    winner = "most_followed"
                else:
                    winner = "tie"

                plan_range = plan["total_range"]
                in_range = bool(plan_range["low"] <= p_views <= plan_range["high"])

                runs.append(
                    {
                        "as_of": as_of_str,
                        "horizon_end": horizon_end_ts.date().isoformat(),
                        "formula": formula,
                        "budget": float(budget),
                        "winner": winner,
                        "view_diff_plan_minus_mf": float(p_views - m_views),
                        "view_ratio_plan_over_mf": float(p_views / m_views) if m_views > 0 else None,
                        "make_plan": {
                            "total_spend": float(plan["total_spend"]),
                            "predicted_range": plan_range,
                            "realized_in_predicted_range": in_range,
                            **plan_score,
                            "views_per_inr": float(p_views / plan["total_spend"]) if plan["total_spend"] > 0 else 0.0,
                        },
                        "most_followed": {
                            "total_spend": float(mf_plan["total_spend"]),
                            **mf_score,
                            "views_per_inr": float(m_views / mf_plan["total_spend"]) if mf_plan["total_spend"] > 0 else 0.0,
                        },
                    }
                )

    wins = sum(1 for r in runs if r["winner"] == "make_plan")
    losses = sum(1 for r in runs if r["winner"] == "most_followed")
    ties = sum(1 for r in runs if r["winner"] == "tie")

    print("\n--- Backtest Results (Realized Views over Next " f"{horizon_days} Days; Missing Posts = 0) ---")
    print(
        f"{'as_of':<11s} {'formula':<10s} {'plan_views':>12s} {'mf_views':>12s} "
        f"{'plan_spend':>11s} {'mf_spend':>10s} {'plan_0p':>7s} {'mf_0p':>5s} {'winner':<14s}"
    )
    for r in runs:
        mp = r["make_plan"]
        mf = r["most_followed"]
        print(
            f"{r['as_of']:<11s} {r['formula']:<10s} "
            f"{mp['realized_total_views']:>12,.0f} {mf['realized_total_views']:>12,.0f} "
            f"{mp['total_spend']:>11,.0f} {mf['total_spend']:>10,.0f} "
            f"{mp['creators_no_post']:>3d}/{mp['creators_booked']:<3d} "
            f"{mf['creators_no_post']:>2d}/{mf['creators_booked']:<2d} "
            f"{r['winner']:<14s}"
        )

    print(f"\nOverall Record (make_plan vs most_followed): {wins} wins, {losses} losses, {ties} ties ({len(runs)} runs)")
    for formula in price_formulas:
        sub = [r for r in runs if r["formula"] == formula]
        fw = sum(1 for r in sub if r["winner"] == "make_plan")
        fl = sum(1 for r in sub if r["winner"] == "most_followed")
        ft = sum(1 for r in sub if r["winner"] == "tie")
        print(f"  {formula:<10s}: {fw}W-{fl}L-{ft}T")

    elapsed = time.perf_counter() - t_start
    output_payload: dict[str, Any] = {
        "input_path": str(input_path),
        "budget": float(budget),
        "horizon_days": int(horizon_days),
        "start_dates": list(start_dates),
        "price_formulas": list(price_formulas),
        "audit_use_llm": bool(audit_use_llm),
        "audit_cache_present": bool(audit_cache_exists),
        "followers_caveat": followers_note,
        "summary": {"wins": wins, "losses": losses, "ties": ties, "total_runs": len(runs)},
        "runs": runs,
        "elapsed_seconds": round(elapsed, 2),
    }
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(output_payload, indent=2), encoding="utf-8")
    print(f"Saved results to {results_path} in {elapsed:.2f}s")
    return output_payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Backtest balanced make_plan vs most-followed baseline inside the test period."
    )
    parser.add_argument("--input", type=str, default=str(REAL_DATA_PATH))
    parser.add_argument("--artifacts-dir", type=str, default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--start-dates", nargs="+", default=list(DEFAULT_START_DATES))
    parser.add_argument("--price-formulas", nargs="+", default=list(DEFAULT_PRICE_FORMULAS))
    parser.add_argument("--budget", type=float, default=DEFAULT_BUDGET_INR)
    parser.add_argument("--horizon-days", type=int, default=DEFAULT_HORIZON_DAYS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--audit-use-llm",
        action="store_true",
        help="Allow audit() to call the LLM for uncached creators (off by default).",
    )
    parser.add_argument(
        "--results-path",
        type=str,
        default=str(DEFAULT_RESULTS_PATH),
    )
    args = parser.parse_args(argv)

    run_plan_backtest(
        input_path=resolve_input_path(args.input),
        artifacts_dir=Path(args.artifacts_dir),
        start_dates=args.start_dates,
        price_formulas=args.price_formulas,
        budget=args.budget,
        horizon_days=args.horizon_days,
        seed=args.seed,
        audit_use_llm=args.audit_use_llm,
        results_path=Path(args.results_path),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

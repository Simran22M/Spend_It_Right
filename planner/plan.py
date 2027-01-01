"""PuLP-based campaign spending planner for Spend It Right.

Takes a budget, campaign goal, creator predictions, topic trends, audit results,
and simulated INR prices, then solves an integer optimization problem to choose
0 to 2 posts per creator without exceeding the budget or per-creator spend caps.

Agent disagreement rules (mirrored in ``docs/disagreement_rules.md``):
    1. Audit status ``exclude``: never booked, recorded in ``left_out`` with a
       neutral reason (and logged in ``disagreements`` if predictions/trends
       were positive).
    2. Audit status ``check``: capped at 1 post and 10% of ``budget`` (whether
       or not the topic is rising). When paired with a rising topic, the
       disagreement is highlighted and the manager is told what to verify.
    3. Strong prediction with a wide range
       (``(p90 - p10) / p50 >= wide_range_threshold``, default ``8.0``):
       capped at ``wide_range_max_posts`` (default ``1``) and a smaller budget
       share ``wide_range_max_share`` (default ``20%``).
    4. Good numbers with poor brand fit (explicit ``avoid_tags`` match or no
       topic/tag overlap when the goal specifies topics/tags): left out with
       the reason, even if predicted views are high.

Output guarantees:
    - Every booked item includes ``reason``, ``risk``, and ``could_be_wrong_if``.
    - Plan includes ``disagreements`` and ``given_up`` (what was traded away).
    - If nothing can be booked, the plan clearly states why in
      ``unbookable_reason``, ``given_up``, and ``could_be_wrong_if``.
    - ``total_range`` is estimated via Monte Carlo simulation assuming
      independent post outcomes drawn from a split-normal anchored at each
      creator's ``(p10_views, p50_views, p90_views)``. ``low``, ``expected``,
      and ``high`` are the simulated 10th, 50th, and 90th percentiles from the
      exact same sample array (no clamping or naive summing).
    - ``as_of`` is taken from ``trends`` when omitted; today's date is never used.
    - No LLM calls and no invented figures; every number comes from the inputs
      or the simulation.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pulp

Z_90 = 1.2815515655446004  # Standard normal 90th percentile quantile

DEFAULT_RISK_PENALTY = 0.10
DEFAULT_MAX_CREATOR_SHARE = 0.30
DEFAULT_CHECK_CREATOR_SHARE = 0.10
DEFAULT_MAX_POSTS_PER_CREATOR = 2
DEFAULT_CHECK_MAX_POSTS = 1
DEFAULT_WIDE_RANGE_THRESHOLD = 8.0
DEFAULT_WIDE_RANGE_MAX_SHARE = 0.20
DEFAULT_WIDE_RANGE_MAX_POSTS = 1
DEFAULT_N_SIMULATIONS = 5_000
DEFAULT_SEED = 42

DISAGREEMENT_RULES: dict[str, str] = {
    "exclude_not_booked": (
        "Creators with audit status 'exclude' are never booked, even with strong "
        "predictions or a rising topic."
    ),
    "check_cap_and_verify": (
        "Creators with audit status 'check' are capped at 1 post and 10% of budget "
        "(whether or not the topic is rising), and the manager is told what to verify."
    ),
    "wide_range_smaller_share": (
        "Creators with a wide forecast range ((p90 - p10) / p50 >= wide_range_threshold) "
        "are capped at 1 post and a smaller budget share (default 20%)."
    ),
    "poor_brand_fit_left_out": (
        "Creators with poor brand fit or avoided tags are left out with the reason, "
        "even if their predicted views are high."
    ),
}

REQUIRED_PREDICTION_COLS = {
    "creator_id",
    "topic",
    "p10_views",
    "p50_views",
    "p90_views",
    "recent_avg_views",
    "n_past_posts",
}
REQUIRED_TREND_COLS = {"topic", "direction", "growth", "evidence", "as_of"}
REQUIRED_AUDIT_COLS = {"creator_id", "status", "reasons", "brand_tags"}
REQUIRED_PRICE_COLS = {"creator_id", "price_inr", "simulated"}


def _check_columns(df: pd.DataFrame, required: set[str], name: str) -> None:
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{name} is missing required column(s): {sorted(missing)}")


def _split_tags(raw: Any) -> set[str]:
    if raw is None or (isinstance(raw, float) and math.isnan(raw)):
        return set()
    parts = re.split(r"[;,]", str(raw))
    return {p.strip().lower().replace(" ", "_") for p in parts if p.strip()}


def _tokenize(text: str) -> set[str]:
    return {tok for tok in re.split(r"[^a-z0-9_]+", text.lower()) if len(tok) >= 3}


def _resolve_as_of(trends: pd.DataFrame, as_of: str | None) -> str:
    """Return explicit ``as_of`` or derive it from ``trends['as_of']``. Never uses today's date."""
    if as_of is not None and str(as_of).strip():
        return str(as_of).strip()

    if "as_of" not in trends.columns or trends.empty:
        raise ValueError("as_of was not provided and trends has no as_of values.")

    valid = trends["as_of"].dropna().astype(str).str.strip()
    valid = valid[valid != ""]
    if valid.empty:
        raise ValueError("as_of was not provided and trends['as_of'] is empty.")

    unique_dates = sorted(valid.unique())
    return unique_dates[-1]


def _extract_goal_terms(
    goal: str | dict[str, Any], known_topics: set[str]
) -> tuple[set[str], set[str], set[str]]:
    """Return ``(desired_topics, desired_tags, avoid_tags)`` from string or dict goal."""
    if isinstance(goal, dict):
        topics = {
            str(t).strip().lower().replace(" ", "_")
            for t in goal.get("topics", [])
            if str(t).strip()
        }
        tags = {
            str(t).strip().lower().replace(" ", "_")
            for t in goal.get("brand_tags", [])
            if str(t).strip()
        }
        for key in ("audience", "kind", "creator_type", "creator_types"):
            val = goal.get(key)
            if isinstance(val, str) and val.strip():
                tags |= _tokenize(val)
            elif isinstance(val, list):
                for item in val:
                    tags |= _tokenize(str(item))
        avoid = {
            str(t).strip().lower().replace(" ", "_")
            for t in goal.get("avoid_tags", [])
            if str(t).strip()
        }
        avoid |= {
            str(t).strip().lower().replace(" ", "_")
            for t in goal.get("avoid", [])
            if str(t).strip()
        }
        return topics, tags, avoid

    if isinstance(goal, str):
        lower = goal.lower()
        tokens = _tokenize(lower)
        matched_topics = {
            t for t in known_topics if t in lower or t.replace("_", " ") in lower
        }
        return matched_topics, tokens, set()

    raise TypeError("goal must be a string or a dict.")


def _trend_multiplier(direction: str | None, growth: Any) -> tuple[float, str]:
    """Return ``(multiplier, normalized_direction)`` for a topic trend."""
    if direction is None or (isinstance(direction, float) and math.isnan(direction)):
        return 0.95, "unsure"

    norm = str(direction).strip().lower()
    growth_val: float | None = None
    if growth is not None and not (isinstance(growth, float) and math.isnan(growth)):
        growth_val = float(growth)

    if norm == "rising":
        adj = max(0.0, min(0.50, growth_val)) if growth_val is not None else 0.15
        return 1.0 + adj, "rising"
    if norm == "flat":
        return 1.0, "flat"
    if norm == "falling":
        adj = min(0.0, max(-0.35, growth_val)) if growth_val is not None else -0.15
        return 1.0 + adj, "falling"
    return 0.95, "unsure"


def _brand_fit_multiplier(
    topic: str,
    brand_tags: set[str],
    desired_topics: set[str],
    desired_tags: set[str],
    avoid_tags: set[str],
) -> tuple[float, bool, str]:
    """Return ``(multiplier, is_avoided, fit_label)``."""
    topic_norm = topic.strip().lower().replace(" ", "_")
    creator_terms = {topic_norm} | brand_tags
    creator_tokens = _tokenize(" ".join(creator_terms).replace("_", " "))

    if avoid_tags:
        avoid_tokens = _tokenize(" ".join(avoid_tags).replace("_", " "))
        if (creator_terms & avoid_tags) or (creator_tokens & avoid_tokens):
            matched = sorted(creator_terms & avoid_tags or creator_tokens & avoid_tokens)
            return 0.0, True, f"matches avoided tag(s): {', '.join(matched)}"

    if not desired_topics and not desired_tags:
        return 1.0, False, "neutral"

    if topic_norm in desired_topics or (brand_tags & desired_topics):
        return 1.15, False, "strong"

    tag_tokens = _tokenize(" ".join(desired_tags).replace("_", " "))
    if (creator_terms & desired_tags) or (creator_tokens & tag_tokens):
        return 1.05, False, "good"

    return 0.0, False, "weak"


def _relative_width(p10: float, p50: float, p90: float) -> float:
    return (p90 - p10) / p50 if p50 > 0 else float("inf")


def _risk_label(
    status: str,
    is_wide_range: bool,
    n_past_posts: int,
) -> str:
    """Classify item risk from audit status, forecast width, and history length."""
    if status == "check":
        return "high"
    if is_wide_range or n_past_posts < 20:
        return "medium"
    return "low"


def _simulate_total_range(
    booked: list[dict[str, Any]],
    n_simulations: int,
    seed: int,
) -> dict[str, int]:
    """Estimate combined outcome range via independent split-normal draws.

    Returns the 10th, 50th, and 90th percentiles from the exact same simulated
    totals array (no clamping).
    """
    if not booked:
        return {"low": 0, "expected": 0, "high": 0}

    rng = np.random.default_rng(seed)
    totals = np.zeros(n_simulations, dtype=np.float64)

    for entry in booked:
        p10 = float(entry["p10"])
        p50 = float(entry["p50"])
        p90 = float(entry["p90"])
        n_posts = int(entry["posts"])

        sigma_low = max(0.0, (p50 - p10) / Z_90)
        sigma_high = max(0.0, (p90 - p50) / Z_90)

        for _ in range(n_posts):
            z = rng.standard_normal(n_simulations)
            draws = np.where(z < 0.0, p50 + z * sigma_low, p50 + z * sigma_high)
            totals += np.clip(draws, 0.0, None)

    q10, q50, q90 = np.percentile(totals, [10, 50, 90])
    return {
        "low": int(round(float(q10))),
        "expected": int(round(float(q50))),
        "high": int(round(float(q90))),
    }


def _format_inr(amount: float) -> str:
    return f"INR {int(round(amount)):,}"


def _build_reason(
    candidate: dict[str, Any],
    posts: int,
    wide_range_max_share: float,
) -> str:
    parts = [
        f"Predicted {int(round(candidate['p50'])):,} views/post "
        f"(range {int(round(candidate['p10'])):,}-{int(round(candidate['p90'])):,}, "
        f"{candidate['n_past_posts']} past posts)",
        f"topic '{candidate['topic']}' trend is {candidate['trend_direction']}",
        f"{candidate['fit_label']} brand fit",
    ]
    if candidate["status"] == "check":
        verify_note = candidate["audit_reasons"] or "engagement and history worth checking"
        parts.append(
            f"audit status is check, so capped at {posts} post and 10% of budget "
            f"(verify: {verify_note})"
        )
    elif candidate["is_wide_range"]:
        share_pct = int(round(wide_range_max_share * 100))
        parts.append(
            f"wide forecast range, so capped at {posts} post and {share_pct}% of budget"
        )
    elif candidate["risk"] == "medium" and posts == 1:
        parts.append("booked for 1 post given history length or budget limit")
    else:
        parts.append(f"audit status is {candidate['status']}")
    return "; ".join(parts) + "."


def _build_item_falsifiers(candidate: dict[str, Any]) -> list[str]:
    notes: list[str] = []
    if candidate["status"] == "check":
        verify = candidate["audit_reasons"] or "unusual metrics worth checking"
        notes.append(f"Audit check finds an issue when verifying: {verify}.")
    if candidate["is_wide_range"]:
        notes.append(
            f"Actual views fall below {int(round(candidate['p10'])):,}/post given the wide "
            f"predicted range ({int(round(candidate['p10'])):,}-{int(round(candidate['p90'])):,})."
        )
    if candidate["n_past_posts"] < 20:
        notes.append(
            f"Limited history ({candidate['n_past_posts']} past posts) makes the "
            f"{int(round(candidate['p50'])):,}/post forecast less reliable."
        )
    if candidate["trend_direction"] == "rising":
        notes.append(
            f"The rising trend for '{candidate['topic']}' cools off before the post goes live."
        )
    if candidate["is_simulated_price"]:
        notes.append(
            f"Real quote is much higher than the simulated price "
            f"({_format_inr(candidate['price_inr'])}/post)."
        )
    if not notes:
        notes.append(
            f"Actual views land below the predicted low ({int(round(candidate['p10'])):,}/post)."
        )
    return notes


def make_plan(
    budget: float,
    goal: str | dict[str, Any],
    predictions: pd.DataFrame,
    trends: pd.DataFrame,
    audit: pd.DataFrame,
    prices: pd.DataFrame,
    *,
    risk_penalty: float = DEFAULT_RISK_PENALTY,
    max_creator_share: float = DEFAULT_MAX_CREATOR_SHARE,
    max_posts_per_creator: int = DEFAULT_MAX_POSTS_PER_CREATOR,
    wide_range_threshold: float = DEFAULT_WIDE_RANGE_THRESHOLD,
    wide_range_max_share: float = DEFAULT_WIDE_RANGE_MAX_SHARE,
    wide_range_max_posts: int = DEFAULT_WIDE_RANGE_MAX_POSTS,
    n_simulations: int = DEFAULT_N_SIMULATIONS,
    seed: int = DEFAULT_SEED,
    as_of: str | None = None,
) -> dict[str, Any]:
    """Build an optimal campaign spending plan using PuLP.

    Args:
        budget: Total campaign budget in INR (>= 0).
        goal: Plain-language goal string or structured goal dictionary.
        predictions: DataFrame matching ``shared/schema.md`` ``predictions.csv``.
        trends: DataFrame matching ``shared/schema.md`` ``trends.csv``.
        audit: DataFrame matching ``shared/schema.md`` ``audit.csv``.
        prices: DataFrame matching ``shared/schema.md`` ``prices.csv``.
        risk_penalty: Weight penalizing forecast spread ``(p90 - p10)``.
        max_creator_share: Max fraction of ``budget`` per unconstrained creator.
        max_posts_per_creator: Max posts per unconstrained creator (default 2).
        wide_range_threshold: ``(p90 - p10) / p50`` threshold marking a wide
            forecast range (default ``8.0``).
        wide_range_max_share: Max fraction of ``budget`` for a wide-range creator
            (default ``0.20``, i.e. 20%).
        wide_range_max_posts: Max posts for a wide-range creator (default ``1``).
        n_simulations: Monte Carlo draws for ``total_range`` (default 5,000).
        seed: Random seed for reproducible ``total_range`` simulation.
        as_of: Planning cutoff date. If omitted, taken from ``trends['as_of']``
            (never defaults to today's date).

    Returns:
        Dictionary matching ``shared/schema.md`` ``plan.json`` plus additive
        fields ``items[].could_be_wrong_if``, ``given_up``, ``disagreements``,
        and (when nothing can be booked) ``unbookable_reason``.
    """
    if budget < 0:
        raise ValueError("budget must be non-negative.")
    if risk_penalty < 0:
        raise ValueError("risk_penalty must be non-negative.")
    if not (0 < max_creator_share <= 1.0):
        raise ValueError("max_creator_share must be in (0, 1].")
    if max_posts_per_creator < 0:
        raise ValueError("max_posts_per_creator must be non-negative.")
    if wide_range_threshold <= 0:
        raise ValueError("wide_range_threshold must be positive.")
    if not (0 < wide_range_max_share <= 1.0):
        raise ValueError("wide_range_max_share must be in (0, 1].")
    if wide_range_max_posts < 0:
        raise ValueError("wide_range_max_posts must be non-negative.")
    if n_simulations <= 0:
        raise ValueError("n_simulations must be positive.")

    _check_columns(predictions, REQUIRED_PREDICTION_COLS, "predictions")
    _check_columns(trends, REQUIRED_TREND_COLS, "trends")
    _check_columns(audit, REQUIRED_AUDIT_COLS, "audit")
    _check_columns(prices, REQUIRED_PRICE_COLS, "prices")

    resolved_as_of = _resolve_as_of(trends, as_of)

    known_topics = {
        str(t).strip().lower().replace(" ", "_")
        for t in pd.concat([predictions["topic"], trends["topic"]], ignore_index=True).dropna()
    }
    desired_topics, desired_tags, avoid_tags = _extract_goal_terms(goal, known_topics)

    trend_map: dict[str, tuple[str, Any]] = {}
    for row in trends.itertuples(index=False):
        t_key = str(row.topic).strip().lower().replace(" ", "_")
        trend_map[t_key] = (row.direction, row.growth)

    audit_map: dict[str, dict[str, Any]] = {}
    for row in audit.itertuples(index=False):
        cid = str(row.creator_id)
        audit_map[cid] = {
            "status": str(row.status).strip().lower(),
            "reasons": "" if pd.isna(row.reasons) else str(row.reasons).strip(),
            "brand_tags": _split_tags(row.brand_tags),
        }

    price_map: dict[str, tuple[float, bool]] = {}
    for row in prices.itertuples(index=False):
        cid = str(row.creator_id)
        sim_val = row.simulated
        if isinstance(sim_val, str):
            is_sim = sim_val.strip().lower() == "true"
        else:
            is_sim = bool(sim_val)
        price_map[cid] = (float(row.price_inr), is_sim)

    all_creator_ids = sorted(
        {str(c) for c in predictions["creator_id"].dropna()}
        | set(audit_map.keys())
        | set(price_map.keys())
    )

    preds_by_creator: dict[str, list[dict[str, Any]]] = {}
    for row in predictions.itertuples(index=False):
        cid = str(row.creator_id)
        preds_by_creator.setdefault(cid, []).append(
            {
                "topic": str(row.topic).strip().lower().replace(" ", "_"),
                "p10": float(row.p10_views),
                "p50": float(row.p50_views),
                "p90": float(row.p90_views),
                "recent_avg_views": float(row.recent_avg_views),
                "n_past_posts": int(row.n_past_posts),
            }
        )

    candidates: dict[str, dict[str, Any]] = {}
    left_out: list[dict[str, str]] = []
    disagreements: list[str] = []
    given_up: list[str] = []
    any_simulated_price = False

    for cid in all_creator_ids:
        aud = audit_map.get(cid)
        if aud is None:
            reason = "Missing audit entry; skipped until reviewed."
            left_out.append({"creator_id": cid, "reason": reason})
            given_up.append(f"Skipped {cid}: {reason}")
            continue

        pred_rows = preds_by_creator.get(cid)

        # Rule 1: Audit exclude -> never booked
        if aud["status"] == "exclude":
            audit_reason = aud["reasons"] or "worth checking"
            left_out.append(
                {"creator_id": cid, "reason": f"Excluded by audit: {audit_reason}"}
            )
            if pred_rows:
                top_pred = max(pred_rows, key=lambda p: p["p50"])
                t_dir_raw, _ = trend_map.get(top_pred["topic"], (None, None))
                _, t_dir = _trend_multiplier(t_dir_raw, None)
                disagreements.append(
                    f"{cid} has predicted {int(round(top_pred['p50'])):,} views/post "
                    f"(topic '{top_pred['topic']}', trend {t_dir}), but audit marked it "
                    f"'exclude' ({audit_reason}); not booked."
                )
                given_up.append(
                    f"Gave up {cid} (predicted {int(round(top_pred['p50'])):,} views/post) "
                    f"due to audit status 'exclude'."
                )
            else:
                given_up.append(f"Gave up {cid} due to audit status 'exclude'.")
            continue

        if aud["status"] not in {"ok", "check"}:
            reason = f"Unknown audit status '{aud['status']}'; skipped."
            left_out.append({"creator_id": cid, "reason": reason})
            given_up.append(f"Skipped {cid}: {reason}")
            continue

        price_entry = price_map.get(cid)
        if price_entry is None:
            reason = "Missing price estimate."
            left_out.append({"creator_id": cid, "reason": reason})
            given_up.append(f"Skipped {cid}: {reason}")
            continue
        price_inr, is_sim = price_entry
        if price_inr <= 0:
            reason = "Non-positive price estimate."
            left_out.append({"creator_id": cid, "reason": reason})
            given_up.append(f"Skipped {cid}: {reason}")
            continue
        if is_sim:
            any_simulated_price = True

        if not pred_rows:
            reason = "Missing performance prediction."
            left_out.append({"creator_id": cid, "reason": reason})
            given_up.append(f"Skipped {cid}: {reason}")
            continue

        # Pick the best-scoring eligible topic row if multiple predictions exist for a creator
        best_candidate: dict[str, Any] | None = None
        last_fit_issue = ""
        best_rejected_pred: dict[str, Any] | None = None
        for pred in pred_rows:
            if not (0 <= pred["p10"] <= pred["p50"] <= pred["p90"]):
                raise ValueError(
                    f"Invalid prediction range for {cid} ({pred['topic']}): "
                    f"expected 0 <= p10 <= p50 <= p90."
                )

            trend_dir_raw, trend_growth = trend_map.get(pred["topic"], (None, None))
            trend_mult, trend_dir = _trend_multiplier(trend_dir_raw, trend_growth)
            brand_mult, is_avoided, fit_label = _brand_fit_multiplier(
                pred["topic"], aud["brand_tags"], desired_topics, desired_tags, avoid_tags
            )

            # Rule 4: Avoided tags or poor brand fit -> left out with reason
            if is_avoided or fit_label == "weak":
                last_fit_issue = (
                    fit_label
                    if is_avoided
                    else f"topic '{pred['topic']}' and brand tags do not match the campaign goal"
                )
                if best_rejected_pred is None or pred["p50"] > best_rejected_pred["p50"]:
                    best_rejected_pred = pred
                continue

            spread = pred["p90"] - pred["p10"]
            rel_width = _relative_width(pred["p10"], pred["p50"], pred["p90"])
            is_wide_range = rel_width >= wide_range_threshold
            risk_adjusted_views = pred["p50"] - risk_penalty * spread
            score = risk_adjusted_views * brand_mult * trend_mult

            cand = {
                "creator_id": cid,
                "topic": pred["topic"],
                "p10": pred["p10"],
                "p50": pred["p50"],
                "p90": pred["p90"],
                "rel_width": rel_width,
                "is_wide_range": is_wide_range,
                "n_past_posts": pred["n_past_posts"],
                "price_inr": price_inr,
                "is_simulated_price": is_sim,
                "status": aud["status"],
                "audit_reasons": aud["reasons"],
                "brand_tags": aud["brand_tags"],
                "trend_direction": trend_dir,
                "trend_mult": trend_mult,
                "brand_mult": brand_mult,
                "fit_label": fit_label,
                "score": score,
            }
            if best_candidate is None or cand["score"] > best_candidate["score"]:
                best_candidate = cand

        if best_candidate is None:
            left_out.append(
                {
                    "creator_id": cid,
                    "reason": f"Left out for poor brand fit: {last_fit_issue}.",
                }
            )
            if best_rejected_pred is not None:
                disagreements.append(
                    f"{cid} has predicted {int(round(best_rejected_pred['p50'])):,} views/post, "
                    f"but was left out for poor brand fit ({last_fit_issue})."
                )
                given_up.append(
                    f"Gave up {cid} (predicted {int(round(best_rejected_pred['p50'])):,} views/post) "
                    f"due to poor brand fit."
                )
            continue

        # Rule 2 & Rule 3: Compute caps for audit 'check' and wide forecast ranges
        cap_share = max_creator_share
        max_posts = max_posts_per_creator

        if best_candidate["is_wide_range"]:
            cap_share = min(cap_share, wide_range_max_share)
            max_posts = min(max_posts, wide_range_max_posts)

        if best_candidate["status"] == "check":
            cap_share = min(cap_share, DEFAULT_CHECK_CREATOR_SHARE)
            max_posts = min(max_posts, DEFAULT_CHECK_MAX_POSTS)

        cap = cap_share * budget

        if max_posts == 0 or price_inr > cap:
            cap_label = f"{int(round(cap_share * 100))}%"
            status_note = (
                " (audit status: check)" if best_candidate["status"] == "check" else ""
            )
            wide_note = (
                " (wide forecast range)"
                if best_candidate["is_wide_range"] and best_candidate["status"] != "check"
                else ""
            )
            left_out.append(
                {
                    "creator_id": cid,
                    "reason": (
                        f"Price per post ({_format_inr(price_inr)}) exceeds the {cap_label} "
                        f"per-creator cap ({_format_inr(cap)}) for this budget{status_note}{wide_note}."
                    ),
                }
            )
            given_up.append(
                f"Gave up {cid} (predicted {int(round(best_candidate['p50'])):,} views/post) "
                f"because its price exceeds the {cap_label} cap ({_format_inr(cap)})."
            )
            if best_candidate["status"] == "check":
                verify = best_candidate["audit_reasons"] or "worth checking"
                if best_candidate["trend_direction"] == "rising":
                    disagreements.append(
                        f"{cid} is in rising topic '{best_candidate['topic']}', but audit status is "
                        f"'check' (verify: {verify}) and price exceeds the 10% cap, so it was not booked."
                    )
            continue

        if best_candidate["score"] <= 0:
            left_out.append(
                {
                    "creator_id": cid,
                    "reason": "Risk-adjusted expected views were not positive after uncertainty penalty.",
                }
            )
            given_up.append(
                f"Gave up {cid}: risk-adjusted views were not positive after uncertainty penalty."
            )
            continue

        best_candidate["cap"] = cap
        best_candidate["cap_share"] = cap_share
        best_candidate["max_posts"] = max_posts
        best_candidate["risk"] = _risk_label(
            best_candidate["status"],
            best_candidate["is_wide_range"],
            best_candidate["n_past_posts"],
        )
        candidates[cid] = best_candidate

    # Solve integer optimization problem with PuLP
    chosen_posts: dict[str, int] = {}
    if candidates and budget > 0:
        prob = pulp.LpProblem("Spend_It_Right_Campaign_Plan", pulp.LpMaximize)
        vars_by_creator: dict[str, pulp.LpVariable] = {}

        for cid, cand in sorted(candidates.items()):
            vars_by_creator[cid] = pulp.LpVariable(
                f"posts_{cid}",
                lowBound=0,
                upBound=int(cand["max_posts"]),
                cat="Integer",
            )

        prob += (
            pulp.lpSum(
                candidates[cid]["score"] * vars_by_creator[cid] for cid in vars_by_creator
            ),
            "Total_Risk_Trend_Brand_Adjusted_Views",
        )

        prob += (
            pulp.lpSum(
                candidates[cid]["price_inr"] * vars_by_creator[cid]
                for cid in vars_by_creator
            )
            <= float(budget),
            "Total_Budget",
        )

        for cid, var in vars_by_creator.items():
            prob += (
                candidates[cid]["price_inr"] * var <= float(candidates[cid]["cap"]),
                f"Creator_Cap_{cid}",
            )

        solver = pulp.PULP_CBC_CMD(msg=False)
        solve_status = prob.solve(solver)
        if pulp.LpStatus[solve_status] != "Optimal":
            raise RuntimeError(
                f"PuLP failed to find an optimal plan (status: {pulp.LpStatus[solve_status]})."
            )

        for cid, var in vars_by_creator.items():
            count = int(round(pulp.value(var) or 0))
            if count > 0:
                chosen_posts[cid] = count

    items: list[dict[str, Any]] = []
    booked_for_sim: list[dict[str, Any]] = []

    for cid in sorted(candidates):
        cand = candidates[cid]
        posts = chosen_posts.get(cid, 0)
        if posts <= 0:
            left_out.append(
                {
                    "creator_id": cid,
                    "reason": (
                        f"Not selected by optimizer under budget ({_format_inr(budget)}) "
                        f"and caps; other creators gave higher risk-adjusted views per INR."
                    ),
                }
            )
            given_up.append(
                f"Skipped {cid} (predicted {int(round(cand['p50'])):,} views/post): "
                f"other creators offered higher risk-adjusted views within the budget."
            )
            continue

        spend = round(cand["price_inr"] * posts, 2)
        item = {
            "creator_id": cid,
            "posts": posts,
            "spend": int(spend) if spend.is_integer() else spend,
            "low": int(round(cand["p10"] * posts)),
            "expected": int(round(cand["p50"] * posts)),
            "high": int(round(cand["p90"] * posts)),
            "reason": _build_reason(cand, posts, wide_range_max_share),
            "risk": cand["risk"],
            "could_be_wrong_if": _build_item_falsifiers(cand),
        }
        items.append(item)
        booked_for_sim.append(
            {
                "creator_id": cid,
                "posts": posts,
                "p10": cand["p10"],
                "p50": cand["p50"],
                "p90": cand["p90"],
                "n_past_posts": cand["n_past_posts"],
                "status": cand["status"],
                "is_wide_range": cand["is_wide_range"],
                "topic": cand["topic"],
                "trend_direction": cand["trend_direction"],
            }
        )

        # Record triggered disagreements and trimmed posts for booked creators
        if cand["status"] == "check":
            verify = cand["audit_reasons"] or "unusual metrics worth checking"
            if cand["trend_direction"] == "rising":
                disagreements.append(
                    f"{cid} is in rising topic '{cand['topic']}', but audit status is 'check'; "
                    f"capped at {posts} post and 10% of budget (verify: {verify})."
                )
            else:
                disagreements.append(
                    f"{cid} has audit status 'check'; capped at {posts} post and 10% of budget "
                    f"(verify: {verify})."
                )
            if max_posts_per_creator > posts:
                given_up.append(
                    f"Capped {cid} at {posts} post instead of {max_posts_per_creator} "
                    f"due to audit status 'check'."
                )
        elif cand["is_wide_range"]:
            share_pct = int(round(wide_range_max_share * 100))
            disagreements.append(
                f"{cid} has strong predicted views ({int(round(cand['p50'])):,}/post) "
                f"but a wide range ({int(round(cand['p10'])):,}-{int(round(cand['p90'])):,}); "
                f"capped at {posts} post and {share_pct}% of budget."
            )
            if max_posts_per_creator > posts:
                given_up.append(
                    f"Capped {cid} at {posts} post instead of {max_posts_per_creator} "
                    f"due to wide forecast range."
                )

    total_spend_raw = round(sum(i["spend"] for i in items), 2)
    total_spend: int | float = (
        int(total_spend_raw) if float(total_spend_raw).is_integer() else total_spend_raw
    )
    unspent = round(float(budget) - float(total_spend), 2)
    if items and unspent > 0:
        given_up.append(
            f"Left {_format_inr(unspent)} unspent because no remaining eligible post fit "
            f"within the budget and per-creator caps."
        )

    total_range = _simulate_total_range(
        booked=booked_for_sim, n_simulations=n_simulations, seed=seed
    )

    could_be_wrong_if: list[str] = []
    unbookable_reason: str | None = None

    if not items:
        if budget <= 0:
            unbookable_reason = "No creators could be booked because the budget is INR 0."
        elif not left_out:
            unbookable_reason = "No creators were available to consider in the input tables."
        else:
            reasons_summary = "; ".join(
                f"{entry['creator_id']}: {entry['reason']}" for entry in left_out
            )
            unbookable_reason = (
                f"No creators could be booked under budget {_format_inr(budget)}. "
                f"Reasons: {reasons_summary}"
            )
        could_be_wrong_if.append(unbookable_reason)
        given_up.append(unbookable_reason)

    could_be_wrong_if.append(
        "The total view range is an optimistic estimate; real results may fall below it "
        "(for example if creators do not post, posts underperform together, or forecasts run high)."
    )
    could_be_wrong_if.append(
        (
            f"The total view range is estimated with {n_simulations:,} Monte Carlo draws "
            "assuming independent post outcomes from each creator's 10th/50th/90th forecasts "
            "(split-normal). If posts move together due to platform or trend shifts, "
            "the actual range will be wider."
        )
    )
    if (
        wide_range_max_posts > DEFAULT_WIDE_RANGE_MAX_POSTS
        or wide_range_max_share > DEFAULT_WIDE_RANGE_MAX_SHARE
    ):
        share_pct = int(round(wide_range_max_share * 100))
        could_be_wrong_if.append(
            f"The wide-range limit is lifted, so creators with wide forecast ranges "
            f"can receive up to {wide_range_max_posts} post(s) and {share_pct}% of the "
            "budget, increasing downside risk if their posts underperform."
        )
    if any_simulated_price:
        could_be_wrong_if.append(
            "Creator prices in prices.csv are simulated and may differ from real market rates."
        )
    check_booked = [b["creator_id"] for b in booked_for_sim if b["status"] == "check"]
    if check_booked:
        could_be_wrong_if.append(
            f"Creator(s) {', '.join(check_booked)} have audit status 'check' (worth checking) "
            "and were capped at 1 post and 10% of budget."
        )
    short_history = [b["creator_id"] for b in booked_for_sim if b["n_past_posts"] < 20]
    if short_history:
        could_be_wrong_if.append(
            f"Creator(s) {', '.join(short_history)} have fewer than 20 past posts, "
            "so actual views may fall outside the predicted 10th-90th range."
        )
    rising_topics = sorted(
        {b["topic"] for b in booked_for_sim if b["trend_direction"] == "rising"}
    )
    if rising_topics:
        could_be_wrong_if.append(
            f"Rising trend assumption for topic(s) {', '.join(rising_topics)} may cool off "
            "before the booked posts go live."
        )

    budget_out: int | float = int(budget) if float(budget).is_integer() else float(budget)
    left_out.sort(key=lambda x: x["creator_id"])

    plan: dict[str, Any] = {
        "budget": budget_out,
        "as_of": resolved_as_of,
        "items": items,
        "total_spend": total_spend,
        "total_range": total_range,
        "left_out": left_out,
        "given_up": given_up,
        "disagreements": disagreements,
        "could_be_wrong_if": could_be_wrong_if,
    }
    if unbookable_reason is not None:
        plan["unbookable_reason"] = unbookable_reason
    return plan


def save_plan(plan: dict[str, Any], output_path: str | Path) -> Path:
    """Write a plan dictionary to formatted JSON."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    return path

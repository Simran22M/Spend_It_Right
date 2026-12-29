"""Campaign Auditor agent for Spend It Right.

Produces trust and brand-fit screening matching ``shared/schema.md``:
    creator_id, status, reasons, brand_tags

Guardrails:
    - Strictly no data leakage: only posts published strictly before ``as_of``
      (``published_at < as_of_utc``) are used for peer size tiers, ratios,
      view-spike detection, posting-gap checks, and LLM brand-fit prompts.
    - Graceful handling of missing ``comments``: never crashes and never fills
      missing comment counts with ``0``.
    - Neutral, non-accusatory wording only (e.g., ``"worth checking"``).
    - Calls ``shared.llm.call_llm()`` at most once per creator with persistent
      local caching (keyed by creator + pre-``as_of`` sample hash) so API calls
      are never repeated. If the LLM key is missing/placeholder or a call fails,
      falls back cleanly to the creator's top real pre-``as_of`` topics without
      poisoning the cache.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from shared.llm import call_llm

_SHARED_CALL_LLM = call_llm

DEFAULT_POSTS_PATH = Path("data/processed/posts.csv")
DEFAULT_AUDIT_PATH = Path("data/processed/audit.csv")
DEFAULT_CACHE_PATH = Path("data/processed/audit_brand_cache.json")
DEFAULT_AS_OF = "2019-07-01"

AUDIT_COLUMNS: list[str] = ["creator_id", "status", "reasons", "brand_tags"]
VALID_STATUSES = frozenset({"ok", "check", "exclude"})
REQUIRED_POST_COLUMNS = frozenset({"creator_id", "published_at", "views"})
PLACEHOLDER_API_KEYS = frozenset({"", "your_api_key_here"})

# Approved real-data-grounded default thresholds.
DEFAULT_SPIKE_MEDIAN_MULT = 25.0
DEFAULT_SPIKE_P90_MULT = 5.0
DEFAULT_RATIO_LOW_MULT = 0.35
DEFAULT_RATIO_HIGH_MULT = 2.5
DEFAULT_GAP_CHECK_DAYS = 90.0
DEFAULT_INACTIVE_EXCLUDE_DAYS = 365.0
DEFAULT_MIN_VIEWS_FOR_RATIO = 100.0
DEFAULT_MIN_POSTS_FOR_RATIO = 3
DEFAULT_RECENT_DAYS = 365.0
DEFAULT_SAMPLE_POSTS_FOR_LLM = 10
DEFAULT_SNIPPET_CHARS = 140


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


def _is_placeholder_api_key() -> bool:
    provider = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
    key = os.getenv("LLM_API_KEY", "").strip()
    if provider == "gemini" and key in PLACEHOLDER_API_KEYS:
        key = os.getenv("GEMINI_API_KEY", "").strip()
    return key in PLACEHOLDER_API_KEYS


def _normalize_tags(raw: str, max_tags: int = 4) -> str:
    """Normalize LLM-returned tags into concise semicolon-separated snake_case slugs."""
    parts = [p.strip() for p in re.split(r"[;,\n]+", raw) if p.strip()]
    cleaned: list[str] = []
    seen: set[str] = set()
    for part in parts:
        slug = re.sub(r"[^a-z0-9]+", "_", part.lower()).strip("_")
        if slug and slug not in seen:
            seen.add(slug)
            cleaned.append(slug)
        if len(cleaned) >= max_tags:
            break
    return ";".join(cleaned)


def _fallback_tags(creator_df: pd.DataFrame, max_tags: int = 3) -> str:
    """Derive deterministic brand_tags strictly from real pre-``as_of`` topics."""
    if "topic" not in creator_df.columns:
        return "general"
    topics = (
        creator_df["topic"]
        .dropna()
        .astype(str)
        .str.strip()
        .str.lower()
    )
    topics = topics.loc[topics != ""]
    if topics.empty:
        return "general"
    top = list(topics.value_counts().head(max_tags).index)
    return ";".join(top)


def _load_cache(cache_path: Path | None) -> dict[str, str]:
    if cache_path is None or not cache_path.exists():
        return {}
    try:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return {str(k): str(v) for k, v in data.items() if isinstance(v, str) and v.strip()}
    except (OSError, json.JSONDecodeError):
        pass
    return {}


def _save_cache(cache_path: Path | None, cache: dict[str, str]) -> None:
    if cache_path is None:
        return
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_suffix(cache_path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(cache, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp_path, cache_path)


def _build_cache_key(creator_id: str, sample_df: pd.DataFrame, top_topics: str) -> str:
    """Hash creator ID + sampled pre-``as_of`` post signatures so future posts never alter it."""
    hasher = hashlib.sha256()
    hasher.update(creator_id.encode("utf-8"))
    hasher.update(b"|")
    hasher.update(top_topics.encode("utf-8"))
    if "post_id" in sample_df.columns:
        tokens = sorted(sample_df["post_id"].astype(str).tolist())
    else:
        tokens = sorted(sample_df["published_dt"].astype(str).tolist())
    hasher.update(b"|")
    hasher.update(",".join(tokens).encode("utf-8"))
    return hasher.hexdigest()[:24]


def _build_brand_prompt(creator_id: str, top_topics: str, sample_df: pd.DataFrame) -> str:
    snippets: list[str] = []
    if "text" in sample_df.columns:
        for raw in sample_df["text"].dropna().astype(str):
            compact = re.sub(r"\s+", " ", raw).strip()[:DEFAULT_SNIPPET_CHARS]
            if compact:
                snippets.append(f"- {compact}")
    sample_block = "\n".join(snippets) if snippets else "- (no cleaned text available)"
    return (
        "Classify this anonymous social media creator into 2 to 4 concise content / "
        "brand-fit tags (lowercase snake_case, e.g., skincare;tutorials;reviews).\n"
        "Return ONLY the semicolon-separated tags on one line. Do not guess personal "
        "identity, names, handles, or numbers.\n"
        f"Creator ID: {creator_id}\n"
        f"Top topics in history: {top_topics}\n"
        f"Sample cleaned post texts:\n{sample_block}\n"
    )


def _assign_peer_tiers(creator_median_views: pd.Series) -> pd.Series:
    """Group creators into up to 4 peer-size quartiles using pre-``as_of`` median views."""
    n = len(creator_median_views)
    if n < 4 or creator_median_views.nunique() < 2:
        return pd.Series("tier_0", index=creator_median_views.index)
    n_bins = min(4, int(creator_median_views.nunique()))
    try:
        tiers = pd.qcut(creator_median_views, q=n_bins, labels=False, duplicates="drop")
        return tiers.astype(str).map(lambda x: f"tier_{x}")
    except ValueError:
        return pd.Series("tier_0", index=creator_median_views.index)


def audit(
    posts: pd.DataFrame,
    as_of: str | date | datetime | pd.Timestamp = DEFAULT_AS_OF,
    *,
    use_llm: bool = True,
    cache_path: str | Path | None = DEFAULT_CACHE_PATH,
    spike_median_mult: float = DEFAULT_SPIKE_MEDIAN_MULT,
    spike_p90_mult: float = DEFAULT_SPIKE_P90_MULT,
    ratio_low_mult: float = DEFAULT_RATIO_LOW_MULT,
    ratio_high_mult: float = DEFAULT_RATIO_HIGH_MULT,
    gap_check_days: float = DEFAULT_GAP_CHECK_DAYS,
    inactive_exclude_days: float = DEFAULT_INACTIVE_EXCLUDE_DAYS,
    min_views_for_ratio: float = DEFAULT_MIN_VIEWS_FOR_RATIO,
    min_posts_for_ratio: int = DEFAULT_MIN_POSTS_FOR_RATIO,
    recent_days: float = DEFAULT_RECENT_DAYS,
) -> pd.DataFrame:
    """Audit creators using only posts published strictly before ``as_of``.

    Returns a DataFrame matching ``shared/schema.md`` ``audit.csv``:
        ``creator_id``, ``status`` (``ok``/``check``/``exclude``), ``reasons``, ``brand_tags``.
    """
    missing = REQUIRED_POST_COLUMNS - set(posts.columns)
    if missing:
        raise ValueError(f"posts is missing required column(s): {sorted(missing)}")

    cutoff_utc, as_of_str = _parse_as_of(as_of)

    if posts.empty:
        return pd.DataFrame(columns=AUDIT_COLUMNS)

    keep_cols = [c for c in ("creator_id", "post_id", "published_at", "text", "topic", "views", "likes", "comments") if c in posts.columns]
    df = posts.loc[:, keep_cols].copy()

    # STRICT NO-LEAKAGE FILTER: exclude everything on or after as_of immediately.
    df["published_dt"] = pd.to_datetime(df["published_at"], utc=True, errors="coerce")
    df = df.loc[df["published_dt"].notna() & (df["published_dt"] < cutoff_utc)].copy()
    if df.empty:
        return pd.DataFrame(columns=AUDIT_COLUMNS)

    df["views_num"] = pd.to_numeric(df["views"], errors="coerce")
    df = df.loc[df["views_num"].notna() & (df["views_num"] >= 0)].copy()
    if df.empty:
        return pd.DataFrame(columns=AUDIT_COLUMNS)

    if "likes" in df.columns:
        df["likes_num"] = pd.to_numeric(df["likes"], errors="coerce")
        df.loc[df["likes_num"] < 0, "likes_num"] = np.nan
    else:
        df["likes_num"] = np.nan

    if "comments" in df.columns:
        df["comments_num"] = pd.to_numeric(df["comments"], errors="coerce")
        df.loc[df["comments_num"] < 0, "comments_num"] = np.nan
    else:
        df["comments_num"] = np.nan

    df = df.sort_values(["creator_id", "published_dt"]).reset_index(drop=True)
    creators = sorted(df["creator_id"].astype(str).unique())

    # Peer size tiers strictly from pre-as_of median views.
    creator_median_views = df.groupby("creator_id")["views_num"].median()
    peer_tiers = _assign_peer_tiers(creator_median_views)

    # Creator-level median like/view and comment/view ratios (on views >= min_views_for_ratio).
    ratio_df = df.loc[df["views_num"] >= min_views_for_ratio].copy()
    valid_likes = ratio_df.loc[ratio_df["likes_num"].notna()].copy()
    valid_likes["like_ratio"] = valid_likes["likes_num"] / valid_likes["views_num"]
    like_counts = valid_likes.groupby("creator_id")["like_ratio"].size()
    like_medians = valid_likes.groupby("creator_id")["like_ratio"].median()
    like_medians = like_medians.loc[like_counts >= min_posts_for_ratio]

    valid_comments = ratio_df.loc[ratio_df["comments_num"].notna()].copy()
    valid_comments["comment_ratio"] = valid_comments["comments_num"] / valid_comments["views_num"]
    comment_counts = valid_comments.groupby("creator_id")["comment_ratio"].size()
    comment_medians = valid_comments.groupby("creator_id")["comment_ratio"].median()
    comment_medians = comment_medians.loc[comment_counts >= min_posts_for_ratio]

    # Compute peer-tier reference medians (require >= 2 creators per tier).
    peer_like_medians: dict[str, tuple[float, int]] = {}
    if not like_medians.empty:
        like_peer_df = pd.DataFrame({"ratio": like_medians, "tier": peer_tiers.reindex(like_medians.index)})
        for tier, grp in like_peer_df.groupby("tier"):
            peer_like_medians[str(tier)] = (float(grp["ratio"].median()), int(len(grp)))

    peer_comment_medians: dict[str, tuple[float, int]] = {}
    if not comment_medians.empty:
        comm_peer_df = pd.DataFrame({"ratio": comment_medians, "tier": peer_tiers.reindex(comment_medians.index)})
        for tier, grp in comm_peer_df.groupby("tier"):
            peer_comment_medians[str(tier)] = (float(grp["ratio"].median()), int(len(grp)))

    recent_start = cutoff_utc - pd.Timedelta(days=recent_days)

    # Persistent brand-tag cache handling.
    cache_file = Path(cache_path) if cache_path is not None else None
    cache = _load_cache(cache_file)
    cache_dirty = False

    # Avoid 300+ doomed HTTP requests when using the unpatched shared helper with a placeholder key.
    llm_disabled_reason: str | None = None
    if not use_llm:
        llm_disabled_reason = "disabled"
    elif call_llm is _SHARED_CALL_LLM and _is_placeholder_api_key():
        llm_disabled_reason = "no_api_key"

    grouped = {str(cid): grp for cid, grp in df.groupby("creator_id", sort=True)}
    rows: list[dict[str, str]] = []

    for cid in creators:
        c_df = grouped[cid]
        tier = str(peer_tiers.loc[cid])
        reasons: list[str] = []
        flag_count = 0

        # 1. Unusual view spike check (recent 365d before as_of, else full history).
        recent_df = c_df.loc[c_df["published_dt"] >= recent_start]
        spike_df = recent_df if len(recent_df) >= 3 else c_df
        if len(spike_df) >= 3:
            s_med = float(spike_df["views_num"].median())
            s_p90 = float(spike_df["views_num"].quantile(0.90))
            s_max = float(spike_df["views_num"].max())
            if s_med > 0 and s_p90 > 0 and s_max >= spike_median_mult * s_med and s_max >= spike_p90_mult * s_p90:
                jump = s_max / s_med
                reasons.append(f"One recent view jump (~{jump:.0f}x typical recent post) worth checking")
                flag_count += 1

        # 2. Odd like-to-view ratio compared with similar-size creators.
        if cid in like_medians.index and tier in peer_like_medians:
            peer_med, peer_n = peer_like_medians[tier]
            if peer_n >= 2 and peer_med > 0:
                c_like = float(like_medians.loc[cid])
                if c_like < ratio_low_mult * peer_med:
                    reasons.append(
                        f"Like-to-view ratio ({c_like * 100:.2f}%) is lower than similar-size "
                        f"creators ({peer_med * 100:.2f}%) and worth checking"
                    )
                    flag_count += 1
                elif c_like > ratio_high_mult * peer_med:
                    reasons.append(
                        f"Like-to-view ratio ({c_like * 100:.2f}%) is higher than similar-size "
                        f"creators ({peer_med * 100:.2f}%) and worth checking"
                    )
                    flag_count += 1

        # 3. Odd comment-to-view ratio (skipped gracefully when comments are missing/blank).
        if cid in comment_medians.index and tier in peer_comment_medians:
            peer_c_med, peer_c_n = peer_comment_medians[tier]
            if peer_c_n >= 2 and peer_c_med > 0:
                c_comm = float(comment_medians.loc[cid])
                if c_comm < ratio_low_mult * peer_c_med:
                    reasons.append(
                        f"Comment-to-view ratio ({c_comm * 100:.2f}%) is lower than similar-size "
                        f"creators ({peer_c_med * 100:.2f}%) and worth checking"
                    )
                    flag_count += 1
                elif c_comm > ratio_high_mult * peer_c_med:
                    reasons.append(
                        f"Comment-to-view ratio ({c_comm * 100:.2f}%) is higher than similar-size "
                        f"creators ({peer_c_med * 100:.2f}%) and worth checking"
                    )
                    flag_count += 1

        # 4. Long posting gaps / inactivity strictly before as_of.
        last_dt = c_df["published_dt"].max()
        days_since_last = (cutoff_utc - last_dt).total_seconds() / 86400.0
        inactive_exclude = days_since_last >= inactive_exclude_days

        if inactive_exclude:
            reasons.append(
                f"No posts in {days_since_last:.0f} days before {as_of_str}; "
                "activity worth checking before booking"
            )
            flag_count += 1
        elif days_since_last >= gap_check_days:
            reasons.append(
                f"No posts in {days_since_last:.0f} days before {as_of_str}; "
                "activity worth checking"
            )
            flag_count += 1

        # Also check longest consecutive gap between posts inside the recent 365d window.
        if len(recent_df) >= 2:
            gap_days = recent_df["published_dt"].diff().dt.total_seconds().dropna() / 86400.0
            max_recent_gap = float(gap_days.max()) if not gap_days.empty else 0.0
            if max_recent_gap >= gap_check_days:
                reasons.append(
                    f"Long posting gap of {max_recent_gap:.0f} days in the past year worth checking"
                )
                flag_count += 1

        # Status decision.
        if inactive_exclude or flag_count >= 3:
            status = "exclude"
        elif flag_count >= 1:
            status = "check"
        else:
            status = "ok"
            reasons.append("Consistent engagement ratios and posting cadence; no notable spikes")

        # Brand-fit tagging via cached call_llm() (once per creator) with real-topic fallback.
        top_topics = _fallback_tags(c_df, max_tags=3)
        sample_df = c_df.tail(DEFAULT_SAMPLE_POSTS_FOR_LLM)
        cache_key = _build_cache_key(cid, sample_df, top_topics)

        used_fallback = False
        if cache_key in cache:
            brand_tags = cache[cache_key]
        elif llm_disabled_reason is not None:
            brand_tags = top_topics
            used_fallback = True
        else:
            prompt = _build_brand_prompt(cid, top_topics, sample_df)
            try:
                raw_reply = call_llm(prompt)
                normalized = _normalize_tags(raw_reply)
                if normalized:
                    brand_tags = normalized
                    cache[cache_key] = brand_tags
                    cache_dirty = True
                else:
                    brand_tags = top_topics
                    used_fallback = True
            except Exception as exc:
                brand_tags = top_topics
                used_fallback = True
                err_text = str(exc).lower()
                if "missing llm_api_key" in err_text or "api key" in err_text or "permission" in err_text:
                    llm_disabled_reason = "api_error"

        if used_fallback:
            reasons.append("brand_tags derived from top real topics (LLM fallback)")

        rows.append(
            {
                "creator_id": cid,
                "status": status,
                "reasons": "; ".join(reasons),
                "brand_tags": brand_tags,
            }
        )

    if cache_dirty:
        _save_cache(cache_file, cache)

    return pd.DataFrame(rows, columns=AUDIT_COLUMNS)


def run_audit(
    posts_path: str | Path = DEFAULT_POSTS_PATH,
    as_of: str = DEFAULT_AS_OF,
    output_path: str | Path = DEFAULT_AUDIT_PATH,
    cache_path: str | Path = DEFAULT_CACHE_PATH,
    use_llm: bool = True,
) -> pd.DataFrame:
    """Load ``posts.csv``, run ``audit()``, and write ``audit.csv``."""
    posts = pd.read_csv(
        posts_path,
        usecols=["creator_id", "post_id", "published_at", "text", "topic", "views", "likes", "comments"],
    )
    comments_missing = int(posts["comments"].isna().sum())
    result = audit(posts, as_of=as_of, use_llm=use_llm, cache_path=cache_path)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(out, index=False)

    print(f"Saved {len(result)} creator audit rows to {out} (as_of={as_of})")
    print(f"Status counts: {result['status'].value_counts().to_dict()}")
    if comments_missing == len(posts):
        print("Note: comments column was 100% missing; comment-ratio checks were skipped.")
    elif comments_missing > 0:
        print(f"Note: {comments_missing:,} rows had missing comments and were skipped in comment-ratio checks.")
    fallback_rows = int(result["reasons"].str.contains("LLM fallback", na=False).sum())
    if fallback_rows > 0:
        print(
            f"Note: {fallback_rows}/{len(result)} creators used real-topic fallback for brand_tags "
            "(add a valid LLM_API_KEY in .env and re-run to populate cached Gemini tags)."
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Campaign Auditor on posts.csv.")
    parser.add_argument("--posts", type=Path, default=DEFAULT_POSTS_PATH)
    parser.add_argument("--as-of", type=str, default=DEFAULT_AS_OF)
    parser.add_argument("--output", type=Path, default=DEFAULT_AUDIT_PATH)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE_PATH)
    parser.add_argument("--no-llm", action="store_true", help="Skip LLM calls and use top-topic fallback.")
    args = parser.parse_args()

    run_audit(
        posts_path=args.posts,
        as_of=args.as_of,
        output_path=args.output,
        cache_path=args.cache,
        use_llm=not args.no_llm,
    )


if __name__ == "__main__":
    main()

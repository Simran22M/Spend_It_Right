"""Select candidate English YouTube channels from YouNiverse channel + timeseries files.

Uses ONLY:
    - ``data/raw/df_channels_en.tsv.gz``
    - ``data/raw/df_timeseries_en.tsv.gz``

Privacy rules (enforced strictly):
    - ``name_cc`` is checked ONLY in memory to prioritize beauty, skincare,
      haircare, fitness, and college-lifestyle channels. It is NEVER printed,
      logged, hashed into labels, or written to any file.
    - No handles or profile links are ever emitted.
    - Output lives in gitignored ``data/processed/selected_channels.csv``.

NOTE:
    ``df_channels_en.tsv.gz`` counts (``videos_cc``, ``subscribers_cc``) are
    crawl-time snapshots from Oct-Nov 2019. Channel selection uses weekly
    history from ``df_timeseries_en.tsv.gz`` to verify solid pre-2020 coverage.
"""

from __future__ import annotations

import csv
import gzip
import math
import random
import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

CHANNELS_PATH = Path("data/raw/df_channels_en.tsv.gz")
TIMESERIES_PATH = Path("data/raw/df_timeseries_en.tsv.gz")
OUTPUT_PATH = Path("data/processed/selected_channels.csv")

TARGET_CATEGORIES: tuple[str, ...] = ("Howto & Style", "People & Blogs", "Sports")
CATEGORY_QUOTAS: dict[str, int] = {
    "Howto & Style": 140,
    "People & Blogs": 130,
    "Sports": 130,
}

MIN_TS_WEEKS = 104  # ~2 years of valid weekly subscriber observations
MIN_TS_END = datetime(2019, 1, 1, tzinfo=timezone.utc)
MIN_TS_MAX_VIDEOS = 50  # Loose pre-filter before exact >= 30 posts check on video metadata
RANDOM_SEED = 42

# Strictly in-memory priority matcher for candidate channel names.
# Never logged, printed, or exported.
_PRIORITY_PATTERN = re.compile(
    r"(?:"
    r"skincare|skin\s*care|sunscreen|spf|serum|moisturiz|moisturis|cleanser|"
    r"beauty|makeup|make\s*up|cosmetic|glam|derm|"
    r"hair\s*care|haircare|shampoo|natural\s*hair|curly\s*hair|"
    r"college|university|campus|student|dorm|hostel|study\s*vlog|"
    r"fitness|fit\b|gym|workout|lifting|bodybuild|powerlift|pilates|yoga|calisthenics|"
    r"crossfit|athlet|protein|nutrition|macro"
    r")",
    flags=re.IGNORECASE,
)


@dataclass
class TimeseriesSummary:
    weeks: int = 0
    first_dt: datetime | None = None
    last_dt: datetime | None = None
    last_subs: float = 0.0
    max_videos: int = 0


def _parse_utc(raw: str) -> datetime | None:
    text = raw.strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _sub_tier(subs: float) -> str:
    if subs < 50_000:
        return "micro_lt_50k"
    if subs < 200_000:
        return "mid_50k_200k"
    if subs < 1_000_000:
        return "macro_200k_1m"
    return "mega_1m_plus"


def _load_candidates(channels_path: Path) -> dict[str, tuple[str, bool]]:
    """Return ``{channel_id: (category_cc, is_priority)}`` without storing names."""
    candidates: dict[str, tuple[str, bool]] = {}
    with gzip.open(channels_path, "rt", encoding="utf-8", errors="replace", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            category = (row.get("category_cc") or "").strip()
            if category not in TARGET_CATEGORIES:
                continue
            channel_id = (row.get("channel") or "").strip()
            if not channel_id:
                continue
            # Check name_cc strictly in memory; discard immediately after matching.
            raw_name = row.get("name_cc") or ""
            is_priority = bool(_PRIORITY_PATTERN.search(raw_name))
            del raw_name
            candidates[channel_id] = (category, is_priority)
    return candidates


def _summarize_timeseries(
    timeseries_path: Path,
    candidate_ids: set[str],
) -> dict[str, TimeseriesSummary]:
    """Stream ``df_timeseries_en.tsv.gz`` and summarize weekly history per candidate."""
    summaries: dict[str, TimeseriesSummary] = {}
    with gzip.open(timeseries_path, "rt", encoding="utf-8", errors="replace", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            channel_id = (row.get("channel") or "").strip()
            if channel_id not in candidate_ids:
                continue

            raw_subs = (row.get("subs") or "").strip()
            if not raw_subs:
                continue
            try:
                subs = float(raw_subs)
            except ValueError:
                continue
            if not math.isfinite(subs) or subs < 0:
                continue

            dt = _parse_utc(row.get("datetime") or "")
            if dt is None:
                continue

            videos = 0
            raw_videos = (row.get("videos") or "").strip()
            if raw_videos:
                try:
                    v_float = float(raw_videos)
                    if math.isfinite(v_float) and v_float >= 0:
                        videos = int(round(v_float))
                except ValueError:
                    pass

            summary = summaries.get(channel_id)
            if summary is None:
                summary = TimeseriesSummary(
                    weeks=1,
                    first_dt=dt,
                    last_dt=dt,
                    last_subs=subs,
                    max_videos=videos,
                )
                summaries[channel_id] = summary
            else:
                summary.weeks += 1
                if summary.first_dt is None or dt < summary.first_dt:
                    summary.first_dt = dt
                if summary.last_dt is None or dt >= summary.last_dt:
                    summary.last_dt = dt
                    summary.last_subs = subs
                if videos > summary.max_videos:
                    summary.max_videos = videos
    return summaries


def _stratified_pick(
    rows: list[dict[str, object]],
    quota: int,
    rng: random.Random,
) -> list[dict[str, object]]:
    """Pick up to ``quota`` rows evenly across subscriber tiers in deterministic order."""
    if quota <= 0 or not rows:
        return []
    if len(rows) <= quota:
        return list(rows)

    by_tier: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        by_tier[str(row["sub_tier"])].append(row)

    tier_names = sorted(by_tier.keys())
    for tier in tier_names:
        # Sort by channel_id first for platform-independent reproducibility before shuffling.
        by_tier[tier].sort(key=lambda r: str(r["channel"]))
        rng.shuffle(by_tier[tier])

    picked: list[dict[str, object]] = []
    # Round-robin across subscriber tiers to keep micro/mid/macro/mega balanced.
    while len(picked) < quota:
        added_this_round = False
        for tier in tier_names:
            bucket = by_tier[tier]
            if bucket and len(picked) < quota:
                picked.append(bucket.pop())
                added_this_round = True
        if not added_this_round:
            break
    return picked


def select_channels(
    channels_path: Path = CHANNELS_PATH,
    timeseries_path: Path = TIMESERIES_PATH,
    output_path: Path = OUTPUT_PATH,
    seed: int = RANDOM_SEED,
) -> list[dict[str, object]]:
    candidates = _load_candidates(channels_path)
    summaries = _summarize_timeseries(timeseries_path, set(candidates.keys()))

    eligible_by_cat: dict[str, tuple[list[dict[str, object]], list[dict[str, object]]]] = {
        cat: ([], []) for cat in TARGET_CATEGORIES
    }

    for channel_id, (category, is_priority) in candidates.items():
        summary = summaries.get(channel_id)
        if summary is None or summary.first_dt is None or summary.last_dt is None:
            continue
        if summary.weeks < MIN_TS_WEEKS:
            continue
        if summary.last_dt < MIN_TS_END:
            continue
        if summary.max_videos < MIN_TS_MAX_VIDEOS:
            continue

        record: dict[str, object] = {
            "channel": channel_id,
            "category_cc": category,
            "ts_weeks": summary.weeks,
            "ts_start": summary.first_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "ts_end": summary.last_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "max_videos_ts": summary.max_videos,
            "sub_tier": _sub_tier(summary.last_subs),
            "selection_group": "priority" if is_priority else "stratified",
        }
        priority_list, regular_list = eligible_by_cat[category]
        if is_priority:
            priority_list.append(record)
        else:
            regular_list.append(record)

    rng = random.Random(seed)
    selected: list[dict[str, object]] = []
    for category in TARGET_CATEGORIES:
        quota = CATEGORY_QUOTAS[category]
        priority_rows, regular_rows = eligible_by_cat[category]
        picked_priority = _stratified_pick(priority_rows, quota, rng)
        remaining = quota - len(picked_priority)
        picked_fill = _stratified_pick(regular_rows, remaining, rng) if remaining > 0 else []
        selected.extend(picked_priority)
        selected.extend(picked_fill)

    selected.sort(key=lambda r: (str(r["category_cc"]), str(r["selection_group"]), str(r["channel"])))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "channel",
        "category_cc",
        "ts_weeks",
        "ts_start",
        "ts_end",
        "max_videos_ts",
        "sub_tier",
        "selection_group",
    ]
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(selected)

    return selected


def _print_aggregate_summary(
    selected: list[dict[str, object]],
    output_path: Path,
) -> None:
    """Print strictly aggregate counts (never channel IDs, names, handles, or links)."""
    by_cat_group: dict[tuple[str, str], int] = defaultdict(int)
    by_tier: dict[str, int] = defaultdict(int)
    for row in selected:
        by_cat_group[(str(row["category_cc"]), str(row["selection_group"]))] += 1
        by_tier[str(row["sub_tier"])] += 1

    print(f"Saved {len(selected)} selected channel IDs to {output_path}")
    print("By category and selection_group:")
    for category in TARGET_CATEGORIES:
        p = by_cat_group[(category, "priority")]
        s = by_cat_group[(category, "stratified")]
        print(f"  {category}: total={p + s} (priority={p}, stratified={s})")
    print("By subscriber tier (from latest weekly timeseries row):")
    for tier in ("micro_lt_50k", "mid_50k_200k", "macro_200k_1m", "mega_1m_plus"):
        print(f"  {tier}: {by_tier[tier]}")


if __name__ == "__main__":
    rows = select_channels()
    _print_aggregate_summary(rows, OUTPUT_PATH)

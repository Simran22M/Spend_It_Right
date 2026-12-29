"""Anonymization, leakage-safe follower lookup, and YouNiverse cleaning pipeline.

Produces ``data/processed/posts.csv`` matching ``shared/schema.md`` strictly:
    creator_id, post_id, published_at, text, topic, views, likes, comments,
    followers, stats_recorded_at

Key guardrails:
    - Raw ``channel_id`` values are anonymized via salted HMAC-SHA256 using
      ``CREATOR_ID_SALT`` from ``.env`` (never written raw to ``posts.csv``).
    - Channel names (``name_cc``) are loaded strictly in memory for selected
      channels only so they can be scrubbed from video text; they are never
      printed, logged, or saved.
    - Follower counts come from ``df_timeseries_en.tsv.gz`` STRICTLY BEFORE
      each video's ``published_at`` timestamp (``datetime < published_at``).
    - ``comments`` is left blank/null because ``yt_metadata_en.jsonl.gz`` has
      no ``comment_count`` column and ``num_comments.tsv.gz`` is not present.
      Per ``docs/RULES.md``, missing values are never invented.
    - Videos uploaded on or after ``2019-07-01T00:00:00Z`` are dropped so
      retained videos have ~3-4 months before the Oct-Nov 2019 crawl window
      to stabilize views.
"""

from __future__ import annotations

import bisect
import csv
import gzip
import hashlib
import hmac
import json
import math
import os
import re
import time
from collections import Counter, defaultdict
from collections.abc import Collection
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TextIO

from dotenv import load_dotenv

from data.topics import assign_primary_topic

PLACEHOLDER_SALTS = frozenset({"", "change_me_random_string"})

DEFAULT_CHANNELS_PATH = Path("data/raw/df_channels_en.tsv.gz")
DEFAULT_TIMESERIES_PATH = Path("data/raw/df_timeseries_en.tsv.gz")
DEFAULT_METADATA_PATH = Path("data/raw/yt_metadata_en.jsonl.gz")
DEFAULT_SELECTED_CHANNELS_PATH = Path("data/processed/selected_channels.csv")
DEFAULT_POSTS_OUTPUT_PATH = Path("data/processed/posts.csv")

# Drop videos from the final ~3-4 months before the Oct-Nov 2019 crawl window.
DEFAULT_CUTOFF_DATE = datetime(2019, 7, 1, tzinfo=timezone.utc)
DEFAULT_MIN_POSTS_PER_CREATOR = 30
MAX_TEXT_LENGTH = 2000

POSTS_COLUMNS: tuple[str, ...] = (
    "creator_id",
    "post_id",
    "published_at",
    "text",
    "topic",
    "views",
    "likes",
    "comments",
    "followers",
    "stats_recorded_at",
)

# Pre-compiled text scrubbing regexes (applied before topic matching).
_URL_RE = re.compile(
    r"(?:https?://\S*|(?<![A-Za-z0-9])www\.\S*"
    r"|(?<![A-Za-z0-9@])(?:[A-Za-z0-9-]+\.)+"
    r"(?:com|org|net|co|io|ly|to|be|me|gg|uk|in|us|ca|tv|info|shop|store|app|xyz|gl|gd|edu|gov)"
    r"(?:/\S*)?(?![A-Za-z0-9]))",
    flags=re.IGNORECASE,
)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_HANDLE_RE = re.compile(r"(?<![A-Za-z0-9])@[A-Za-z0-9._-]+")
_WHITESPACE_RE = re.compile(r"\s+")

_CHANNEL_ID_MARKER = b'"channel_id": "'


def load_creator_salt(env_path: str | Path | None = None) -> str:
    """Load ``CREATOR_ID_SALT`` from environment / ``.env``.

    Raises ``ValueError`` if missing, blank, or still set to the template
    placeholder from ``.env.example``.
    """
    load_dotenv(dotenv_path=env_path, override=False)
    salt = os.getenv("CREATOR_ID_SALT", "").strip()
    if salt in PLACEHOLDER_SALTS:
        raise ValueError(
            "CREATOR_ID_SALT is missing or still set to the placeholder value in .env. "
            "Set a strong random string locally before anonymizing creator IDs."
        )
    return salt


def hash_creator_id(
    raw_channel_id: str,
    salt: str | None = None,
    *,
    prefix: str = "creator_",
    length: int = 12,
) -> str:
    """Return an opaque salted HMAC-SHA256 creator ID for ``raw_channel_id``."""
    if not isinstance(raw_channel_id, str) or not raw_channel_id.strip():
        raise ValueError("raw_channel_id must be a non-empty string.")
    if length < 8 or length > 64:
        raise ValueError("length must be between 8 and 64 hex characters.")

    secret = load_creator_salt() if salt is None else salt.strip()
    if secret in PLACEHOLDER_SALTS:
        raise ValueError("salt must be a non-empty, non-placeholder string.")

    digest = hmac.new(
        secret.encode("utf-8"),
        raw_channel_id.strip().encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    return f"{prefix}{digest[:length]}"


def parse_utc_timestamp(value: str | datetime) -> datetime:
    """Parse an ISO-8601 or ``YYYY-MM-DD HH:MM:SS`` timestamp as timezone-aware UTC."""
    if isinstance(value, datetime):
        dt = value
    elif isinstance(value, str):
        raw = value.strip()
        if not raw:
            raise ValueError("Timestamp string must not be empty.")
        if raw.endswith("Z"):
            raw = raw[:-1] + "+00:00"
        dt = datetime.fromisoformat(raw)
    else:
        raise TypeError(f"Expected str or datetime, got {type(value).__name__}.")

    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def format_iso_utc(dt: datetime) -> str:
    """Format a datetime as an ISO-8601 UTC string (e.g., ``2019-04-21T00:00:00Z``)."""
    return parse_utc_timestamp(dt).strftime("%Y-%m-%dT%H:%M:%SZ")


def _open_text(path: Path) -> TextIO:
    if path.suffix == ".gz":
        return gzip.open(path, mode="rt", encoding="utf-8", errors="replace", newline="")
    return path.open(mode="r", encoding="utf-8", errors="replace", newline="")


def _parse_non_negative_float(raw: object) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        val = float(raw)
    elif isinstance(raw, str):
        text = raw.strip()
        if not text:
            return None
        try:
            val = float(text)
        except ValueError:
            return None
    else:
        return None
    if not math.isfinite(val) or val < 0:
        return None
    return val


def _parse_non_negative_int(raw: object) -> int | None:
    val = _parse_non_negative_float(raw)
    if val is None:
        return None
    return int(round(val))


def compile_name_pattern(name: str | None) -> re.Pattern[str] | None:
    """Build a case-insensitive boundary regex for a creator's own name (len >= 3)."""
    if not isinstance(name, str):
        return None
    cleaned = _WHITESPACE_RE.sub(" ", name.strip())
    if len(cleaned) < 3:
        return None
    return re.compile(r"(?<![A-Za-z0-9])" + re.escape(cleaned) + r"(?![A-Za-z0-9])", flags=re.IGNORECASE)


def clean_text(
    title: str | None,
    description: str | None = None,
    *,
    name_pattern: re.Pattern[str] | None = None,
    max_length: int = MAX_TEXT_LENGTH,
) -> str:
    """Combine title and description with emails, URLs, ``@handles``, and name removed."""
    parts = []
    if isinstance(title, str) and title.strip():
        parts.append(title.strip())
    if isinstance(description, str) and description.strip():
        parts.append(description.strip())
    if not parts:
        return ""

    text = " ".join(parts)
    text = _EMAIL_RE.sub(" ", text)
    text = _URL_RE.sub(" ", text)
    text = _HANDLE_RE.sub(" ", text)
    if name_pattern is not None:
        text = name_pattern.sub(" ", text)
    text = _WHITESPACE_RE.sub(" ", text).strip()
    if max_length > 0 and len(text) > max_length:
        text = text[:max_length].rstrip()
    return text


class FollowerLookup:
    """Leakage-safe lookup of weekly subscriber counts prior to a publish timestamp.

    For any query ``(raw_channel_id, published_at)``, returns the latest weekly
    observation with ``datetime < published_at`` (strictly earlier).
    """

    def __init__(self, series: dict[str, tuple[list[datetime], list[int]]]) -> None:
        self._series = series

    @property
    def n_channels(self) -> int:
        return len(self._series)

    @classmethod
    def from_timeseries_tsv(
        cls,
        path: str | Path = DEFAULT_TIMESERIES_PATH,
        channel_ids: Collection[str] | None = None,
    ) -> FollowerLookup:
        """Stream ``df_timeseries_en.tsv.gz`` (or plain ``.tsv``) into memory."""
        tsv_path = Path(path)
        keep_ids = set(channel_ids) if channel_ids is not None else None
        raw_points: dict[str, dict[datetime, int]] = {}

        with _open_text(tsv_path) as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            required = {"channel", "datetime", "subs"}
            missing = required - set(reader.fieldnames or ())
            if missing:
                raise ValueError(
                    f"Timeseries file {tsv_path} is missing required column(s): {sorted(missing)}"
                )

            for row in reader:
                channel = (row.get("channel") or "").strip()
                if not channel:
                    continue
                if keep_ids is not None and channel not in keep_ids:
                    continue

                subs = _parse_non_negative_float(row.get("subs"))
                if subs is None:
                    continue

                raw_dt = (row.get("datetime") or "").strip()
                if not raw_dt:
                    continue
                try:
                    dt = parse_utc_timestamp(raw_dt)
                except ValueError:
                    continue

                raw_points.setdefault(channel, {})[dt] = int(round(subs))

        series: dict[str, tuple[list[datetime], list[int]]] = {}
        for channel, dt_map in raw_points.items():
            ordered = sorted(dt_map.items(), key=lambda pair: pair[0])
            series[channel] = ([p[0] for p in ordered], [p[1] for p in ordered])

        return cls(series)

    def get_followers_before(
        self,
        raw_channel_id: str,
        published_at: str | datetime,
    ) -> tuple[int | None, str | None]:
        """Return ``(followers, recorded_at_iso)`` strictly before ``published_at``."""
        entry = self._series.get(raw_channel_id.strip())
        if entry is None:
            return (None, None)

        cutoff = parse_utc_timestamp(published_at)
        dates, counts = entry
        idx = bisect.bisect_left(dates, cutoff) - 1
        if idx < 0:
            return (None, None)
        return (counts[idx], format_iso_utc(dates[idx]))


def load_selected_channel_ids(path: str | Path = DEFAULT_SELECTED_CHANNELS_PATH) -> set[str]:
    """Load raw selected channel IDs from ``selected_channels.csv``."""
    csv_path = Path(path)
    ids: set[str] = set()
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if "channel" not in set(reader.fieldnames or ()):
            raise ValueError(f"{csv_path} is missing required 'channel' column.")
        for row in reader:
            cid = (row.get("channel") or "").strip()
            if cid:
                ids.add(cid)
    return ids


def load_channel_name_patterns(
    channels_path: str | Path,
    channel_ids: set[str],
) -> dict[str, re.Pattern[str]]:
    """Load compiled in-memory name scrubbers for selected channels only.

    Raw channel names are discarded immediately after compiling each regex and
    are never returned, printed, logged, or written to disk.
    """
    patterns: dict[str, re.Pattern[str]] = {}
    with _open_text(Path(channels_path)) as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            cid = (row.get("channel") or "").strip()
            if cid not in channel_ids:
                continue
            pat = compile_name_pattern(row.get("name_cc"))
            if pat is not None:
                patterns[cid] = pat
    return patterns


def _extract_channel_id_fast(raw_line: bytes) -> bytes | None:
    """Extract a 24-byte YouTube channel ID quickly before calling ``json.loads``."""
    idx = raw_line.find(_CHANNEL_ID_MARKER)
    if idx == -1:
        return None
    start = idx + len(_CHANNEL_ID_MARKER)
    end = raw_line.find(b'"', start)
    if end == -1:
        return None
    return raw_line[start:end]


@dataclass
class _CandidatePost:
    raw_channel_id: str
    post_id: str
    published_dt: datetime
    crawl_dt: datetime | None
    text: str
    topic: str
    views: int
    likes: int | None


def build_posts_csv(
    *,
    metadata_path: str | Path = DEFAULT_METADATA_PATH,
    channels_path: str | Path = DEFAULT_CHANNELS_PATH,
    timeseries_path: str | Path = DEFAULT_TIMESERIES_PATH,
    selected_channels_path: str | Path = DEFAULT_SELECTED_CHANNELS_PATH,
    output_path: str | Path = DEFAULT_POSTS_OUTPUT_PATH,
    cutoff_date: datetime = DEFAULT_CUTOFF_DATE,
    min_posts_per_creator: int = DEFAULT_MIN_POSTS_PER_CREATOR,
    salt: str | None = None,
    progress_every: int = 5_000_000,
) -> dict[str, object]:
    """Stream YouNiverse video metadata and write cleaned ``posts.csv``."""
    start_time = time.monotonic()
    secret_salt = load_creator_salt() if salt is None else salt.strip()
    if secret_salt in PLACEHOLDER_SALTS:
        raise ValueError("salt must be a non-empty, non-placeholder string.")

    selected_ids = load_selected_channel_ids(selected_channels_path)
    selected_id_bytes = {cid.encode("utf-8") for cid in selected_ids}
    cutoff_utc = parse_utc_timestamp(cutoff_date)

    print(
        f"Loaded {len(selected_ids)} selected channel IDs. "
        "Loading in-memory name scrubbers and weekly follower timeseries...",
        flush=True,
    )
    name_patterns = load_channel_name_patterns(channels_path, selected_ids)
    follower_lookup = FollowerLookup.from_timeseries_tsv(timeseries_path, channel_ids=selected_ids)
    print(
        f"FollowerLookup ready for {follower_lookup.n_channels} channels "
        f"(elapsed {time.monotonic() - start_time:.1f}s). Streaming metadata...",
        flush=True,
    )

    stats: dict[str, int] = {
        "selected_channels": len(selected_ids),
        "lines_scanned": 0,
        "json_errors": 0,
        "fast_filter_fallbacks": 0,
        "matched_selected_channel_rows": 0,
        "dropped_invalid_channel_or_post_id": 0,
        "dropped_invalid_published_at": 0,
        "dropped_after_cutoff": 0,
        "dropped_invalid_views": 0,
        "dropped_empty_text": 0,
        "dropped_unmatched_topic": 0,
        "dropped_duplicates": 0,
        "missing_likes_pre_min_filter": 0,
        "missing_crawl_date_pre_min_filter": 0,
    }

    channels_seen_in_metadata: set[str] = set()
    posts_by_id: dict[str, _CandidatePost] = {}

    meta_path = Path(metadata_path)
    with gzip.open(meta_path, "rb") as handle:
        for raw_line in handle:
            stats["lines_scanned"] += 1
            if progress_every > 0 and stats["lines_scanned"] % progress_every == 0:
                print(
                    f"  scanned {stats['lines_scanned']:,} lines | "
                    f"matched {stats['matched_selected_channel_rows']:,} | "
                    f"kept pre-min-filter {len(posts_by_id):,} | "
                    f"elapsed {time.monotonic() - start_time:.1f}s",
                    flush=True,
                )

            fast_cid = _extract_channel_id_fast(raw_line)
            if fast_cid is not None:
                if fast_cid not in selected_id_bytes:
                    continue
            else:
                stats["fast_filter_fallbacks"] += 1

            try:
                obj = json.loads(raw_line)
            except (UnicodeDecodeError, json.JSONDecodeError):
                stats["json_errors"] += 1
                continue

            raw_cid = str(obj.get("channel_id") or "").strip()
            if raw_cid not in selected_ids:
                continue

            stats["matched_selected_channel_rows"] += 1
            channels_seen_in_metadata.add(raw_cid)

            post_id = str(obj.get("display_id") or "").strip()
            if not post_id:
                stats["dropped_invalid_channel_or_post_id"] += 1
                continue

            raw_upload = obj.get("upload_date")
            try:
                published_dt = parse_utc_timestamp(str(raw_upload))
            except (ValueError, TypeError):
                stats["dropped_invalid_published_at"] += 1
                continue

            if published_dt >= cutoff_utc:
                stats["dropped_after_cutoff"] += 1
                continue

            views = _parse_non_negative_int(obj.get("view_count"))
            if views is None:
                stats["dropped_invalid_views"] += 1
                continue

            cleaned = clean_text(
                obj.get("title"),
                obj.get("description"),
                name_pattern=name_patterns.get(raw_cid),
            )
            if not cleaned:
                stats["dropped_empty_text"] += 1
                continue

            topic = assign_primary_topic(cleaned)
            if topic is None:
                stats["dropped_unmatched_topic"] += 1
                continue

            likes = _parse_non_negative_int(obj.get("like_count"))
            if likes is None:
                stats["missing_likes_pre_min_filter"] += 1

            crawl_dt: datetime | None = None
            raw_crawl = obj.get("crawl_date")
            if raw_crawl:
                try:
                    crawl_dt = parse_utc_timestamp(str(raw_crawl))
                except (ValueError, TypeError):
                    crawl_dt = None
            if crawl_dt is None:
                stats["missing_crawl_date_pre_min_filter"] += 1

            candidate = _CandidatePost(
                raw_channel_id=raw_cid,
                post_id=post_id,
                published_dt=published_dt,
                crawl_dt=crawl_dt,
                text=cleaned,
                topic=topic,
                views=views,
                likes=likes,
            )

            existing = posts_by_id.get(post_id)
            if existing is not None:
                stats["dropped_duplicates"] += 1
                existing_key = existing.crawl_dt or datetime.min.replace(tzinfo=timezone.utc)
                cand_key = candidate.crawl_dt or datetime.min.replace(tzinfo=timezone.utc)
                if cand_key >= existing_key:
                    posts_by_id[post_id] = candidate
            else:
                posts_by_id[post_id] = candidate

    # Free in-memory name scrubbers immediately once text scrubbing finishes.
    name_patterns.clear()

    # Count posts per creator and filter to >= min_posts_per_creator.
    posts_per_creator: dict[str, int] = defaultdict(int)
    for post in posts_by_id.values():
        posts_per_creator[post.raw_channel_id] += 1

    kept_raw_channels = {
        cid for cid, count in posts_per_creator.items() if count >= min_posts_per_creator
    }
    dropped_creators_lt_min = len(posts_per_creator) - len(kept_raw_channels)
    dropped_creators_zero_on_topic = len(channels_seen_in_metadata) - len(posts_per_creator)
    dropped_creators_missing_in_metadata = len(selected_ids) - len(channels_seen_in_metadata)

    # Precompute opaque creator IDs only for kept creators.
    creator_hash_map = {
        cid: hash_creator_id(cid, salt=secret_salt) for cid in kept_raw_channels
    }

    output_rows: list[dict[str, object]] = []
    topic_counts: Counter[str] = Counter()
    missing_final: Counter[str] = Counter()
    dropped_posts_lt_min = 0

    for post in posts_by_id.values():
        if post.raw_channel_id not in kept_raw_channels:
            dropped_posts_lt_min += 1
            continue

        followers, _ = follower_lookup.get_followers_before(post.raw_channel_id, post.published_dt)
        stats_recorded_at = format_iso_utc(post.crawl_dt) if post.crawl_dt is not None else ""

        if post.likes is None:
            missing_final["likes"] += 1
        # comments is intentionally blank (num_comments.tsv.gz not present).
        missing_final["comments"] += 1
        if followers is None:
            missing_final["followers"] += 1
        if not stats_recorded_at:
            missing_final["stats_recorded_at"] += 1

        topic_counts[post.topic] += 1
        output_rows.append(
            {
                "creator_id": creator_hash_map[post.raw_channel_id],
                "post_id": post.post_id,
                "published_at": format_iso_utc(post.published_dt),
                "text": post.text,
                "topic": post.topic,
                "views": post.views,
                "likes": "" if post.likes is None else post.likes,
                "comments": "",
                "followers": "" if followers is None else followers,
                "stats_recorded_at": stats_recorded_at,
            }
        )

    output_rows.sort(key=lambda r: (str(r["creator_id"]), str(r["published_at"]), str(r["post_id"])))

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=POSTS_COLUMNS)
        writer.writeheader()
        writer.writerows(output_rows)

    pub_dates = [str(r["published_at"]) for r in output_rows]
    rec_dates = [str(r["stats_recorded_at"]) for r in output_rows if r["stats_recorded_at"]]

    report: dict[str, object] = {
        **stats,
        "channels_seen_in_metadata": len(channels_seen_in_metadata),
        "creators_dropped_missing_in_metadata": dropped_creators_missing_in_metadata,
        "creators_dropped_zero_on_topic": dropped_creators_zero_on_topic,
        "creators_with_on_topic_posts": len(posts_per_creator),
        "creators_dropped_lt_min_posts": dropped_creators_lt_min,
        "creators_kept": len(kept_raw_channels),
        "posts_pre_min_filter": len(posts_by_id),
        "posts_dropped_lt_min_posts": dropped_posts_lt_min,
        "posts_kept": len(output_rows),
        "published_at_min": min(pub_dates) if pub_dates else None,
        "published_at_max": max(pub_dates) if pub_dates else None,
        "stats_recorded_at_min": min(rec_dates) if rec_dates else None,
        "stats_recorded_at_max": max(rec_dates) if rec_dates else None,
        "missing_final": {
            "views": 0,
            "likes": missing_final["likes"],
            "comments": missing_final["comments"],
            "followers": missing_final["followers"],
            "stats_recorded_at": missing_final["stats_recorded_at"],
        },
        "topic_counts": dict(topic_counts.most_common()),
        "elapsed_seconds": round(time.monotonic() - start_time, 1),
    }
    return report


def _print_report(report: dict[str, object], output_path: Path) -> None:
    """Print strictly aggregate cleaning statistics (no names, IDs, handles, or links)."""
    print("\n=== YouNiverse Cleaning Report ===")
    print(f"Output: {output_path}")
    print(f"Elapsed: {report['elapsed_seconds']}s")
    print(f"Metadata lines scanned: {report['lines_scanned']:,}")
    print(f"JSON decode errors: {report['json_errors']:,}")
    print(f"Fast byte-filter fallbacks: {report['fast_filter_fallbacks']:,}")
    print(f"Rows matching selected channels: {report['matched_selected_channel_rows']:,}")
    print("\nPost drops:")
    print(f"  invalid channel/post_id: {report['dropped_invalid_channel_or_post_id']:,}")
    print(f"  invalid published_at: {report['dropped_invalid_published_at']:,}")
    print(f"  on/after cutoff (>= 2019-07-01): {report['dropped_after_cutoff']:,}")
    print(f"  invalid/missing views: {report['dropped_invalid_views']:,}")
    print(f"  empty cleaned text: {report['dropped_empty_text']:,}")
    print(f"  no matching topic (16 allowed): {report['dropped_unmatched_topic']:,}")
    print(f"  duplicate post_id: {report['dropped_duplicates']:,}")
    print(f"  creators < 30 posts filter: {report['posts_dropped_lt_min_posts']:,}")
    print(f"Final posts kept: {report['posts_kept']:,}")
    print("\nCreator counts:")
    print(f"  selected channels: {report['selected_channels']}")
    print(f"  seen in metadata: {report['channels_seen_in_metadata']}")
    print(f"  dropped (not in metadata): {report['creators_dropped_missing_in_metadata']}")
    print(f"  dropped (0 valid on-topic posts): {report['creators_dropped_zero_on_topic']}")
    print(f"  dropped (< 30 on-topic posts): {report['creators_dropped_lt_min_posts']}")
    print(f"Final creators kept: {report['creators_kept']}")
    print("\nDate ranges:")
    print(f"  published_at: {report['published_at_min']} to {report['published_at_max']}")
    print(f"  stats_recorded_at: {report['stats_recorded_at_min']} to {report['stats_recorded_at_max']}")
    print("\nMissing values in final posts.csv:")
    for col, count in report["missing_final"].items():  # type: ignore[union-attr]
        print(f"  {col}: {count:,}")
    print("\nFinal post counts by topic:")
    for topic, count in report["topic_counts"].items():  # type: ignore[union-attr]
        print(f"  {topic}: {count:,}")


if __name__ == "__main__":
    summary = build_posts_csv()
    _print_report(summary, DEFAULT_POSTS_OUTPUT_PATH)

"""Reusable anonymization and leakage-safe preprocessing helpers for YouNiverse data.

Provides:
    - ``load_creator_salt()``: loads ``CREATOR_ID_SALT`` from ``.env`` and rejects
      missing or placeholder values.
    - ``hash_creator_id()``: salted HMAC-SHA256 creator ID anonymization (never
      outputs raw channel IDs, names, handles, or links).
    - ``FollowerLookup``: loads weekly subscriber counts from
      ``df_timeseries_en.tsv.gz`` and looks up a channel's follower count
      STRICTLY BEFORE a video's ``published_at`` timestamp (``datetime < published_at``)
      to prevent post-publish data leakage.

Video-metadata cleaning (``posts.csv``) will be added here once
``yt_metadata_en.jsonl.gz`` finishes downloading and is inspected.
"""

from __future__ import annotations

import bisect
import csv
import gzip
import hashlib
import hmac
import math
import os
from collections.abc import Collection
from datetime import datetime, timezone
from pathlib import Path
from typing import TextIO

from dotenv import load_dotenv

PLACEHOLDER_SALTS = frozenset({"", "change_me_random_string"})
DEFAULT_TIMESERIES_PATH = Path("data/raw/df_timeseries_en.tsv.gz")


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
    """Return an opaque salted HMAC-SHA256 creator ID for ``raw_channel_id``.

    Parameters
    ----------
    raw_channel_id:
        Raw platform channel identifier (never written to committed outputs).
    salt:
        Optional secret salt; defaults to ``load_creator_salt()``.
    prefix:
        String prefix for readability (default ``"creator_"``).
    length:
        Hex characters kept from the HMAC-SHA256 digest (default ``12``, 48 bits;
        increase if combining millions of creators).
    """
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


def _parse_non_negative_float(raw: str | None) -> float | None:
    if raw is None:
        return None
    text = raw.strip()
    if not text:
        return None
    try:
        val = float(text)
    except ValueError:
        return None
    if not math.isfinite(val) or val < 0:
        return None
    return val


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
        """Stream ``df_timeseries_en.tsv.gz`` (or plain ``.tsv``) into memory.

        Passing ``channel_ids`` keeps only the selected channels so lookup memory
        stays small and fast.
        """
        tsv_path = Path(path)
        keep_ids = set(channel_ids) if channel_ids is not None else None
        raw_points: dict[str, dict[datetime, int]] = {}

        with _open_text(tsv_path) as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            required = {"channel", "datetime", "subs"}
            fieldnames = set(reader.fieldnames or ())
            missing = required - fieldnames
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
            dates = [pair[0] for pair in ordered]
            counts = [pair[1] for pair in ordered]
            series[channel] = (dates, counts)

        return cls(series)

    def get_followers_before(
        self,
        raw_channel_id: str,
        published_at: str | datetime,
    ) -> tuple[int | None, str | None]:
        """Return ``(followers, recorded_at_iso)`` strictly before ``published_at``.

        Returns ``(None, None)`` if the channel is absent or has no weekly
        observation with ``datetime < published_at``.
        """
        entry = self._series.get(raw_channel_id.strip())
        if entry is None:
            return (None, None)

        cutoff = parse_utc_timestamp(published_at)
        dates, counts = entry
        # bisect_left gives the first index with dates[i] >= cutoff, so idx - 1
        # is guaranteed strictly earlier than cutoff.
        idx = bisect.bisect_left(dates, cutoff) - 1
        if idx < 0:
            return (None, None)
        return (counts[idx], format_iso_utc(dates[idx]))

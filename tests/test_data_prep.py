"""Unit tests for data preparation and YouNiverse cleaning pipeline (synthetic data only)."""

from __future__ import annotations

import csv
import gzip
import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from data.clean import (
    POSTS_COLUMNS,
    FollowerLookup,
    build_posts_csv,
    clean_text,
    compile_name_pattern,
    hash_creator_id,
)
from data.topics import ALLOWED_TOPICS, TOPIC_RULES, assign_primary_topic, assign_topics


def test_topic_rules_only_use_allowed_topics() -> None:
    allowed = set(ALLOWED_TOPICS)
    assert len(allowed) == 16
    for topic, phrases in TOPIC_RULES:
        assert topic in allowed
        assert phrases


def test_assign_topics_word_boundaries_and_priority() -> None:
    assert assign_primary_topic("Best SPF 50 sunscreen for daily skincare") == "sunscreen"
    matched = assign_topics("Best SPF 50 sunscreen for daily skincare")
    assert "sunscreen" in matched
    assert "spf" in matched
    assert "skincare" in matched
    # Must not false-match "spf" inside "respectful"
    assert assign_topics("A very respectful review of a movie") == []
    assert assign_primary_topic("A very respectful review of a movie") is None
    assert assign_primary_topic("") is None
    assert assign_primary_topic(None) is None
    assert assign_primary_topic("Morning gym leg day with whey protein") == "protein"
    assert "gym" in assign_topics("Morning gym leg day with whey protein")
    assert assign_primary_topic("My college dorm study vlog") == "college_lifestyle"
    assert assign_primary_topic("Anti-dandruff shampoo for dry scalp") == "shampoo"


def test_hash_creator_id_salted_and_opaque() -> None:
    raw = "UC_fake_test_channel_123"
    h1 = hash_creator_id(raw, salt="test-salt-a")
    h2 = hash_creator_id(raw, salt="test-salt-a")
    h3 = hash_creator_id(raw, salt="test-salt-b")
    assert h1 == h2
    assert h1 != h3
    assert h1.startswith("creator_")
    assert raw not in h1
    with pytest.raises(ValueError):
        hash_creator_id(raw, salt="change_me_random_string")
    with pytest.raises(ValueError):
        hash_creator_id(raw, salt="")


def test_clean_text_removes_links_emails_handles_and_name() -> None:
    pat = compile_name_pattern("GlowByJane")
    raw_title = "GlowByJane Morning Skincare Routine"
    raw_desc = (
        "Follow @glowbyjane_official and email hello@example.com! "
        "Shop https://example.com/spf or bit.ly/abc123 for sunscreen. "
        "Broken prefixes https:// http:// www. should also vanish."
    )
    cleaned = clean_text(raw_title, raw_desc, name_pattern=pat)
    lower = cleaned.lower()
    assert "glowbyjane" not in lower
    assert "@" not in cleaned
    assert "http" not in lower
    assert "www." not in lower
    assert "bit.ly" not in lower
    assert "example.com" not in lower
    assert "skincare" in lower
    assert "sunscreen" in lower


def test_follower_lookup_strictly_before_publish_date(tmp_path: Path) -> None:
    tsv_path = tmp_path / "mini_ts.tsv.gz"
    rows = [
        "channel\tcategory\tdatetime\tviews\tdelta_views\tsubs\tdelta_subs\tvideos\tdelta_videos\tactivity",
        "CH_1\tHowto & Style\t2018-01-01 00:00:00\t1000\t0\t100.4\t0\t10\t0\t1",
        "CH_1\tHowto & Style\t2018-01-08 00:00:00\t2000\t1000\t250.6\t150\t11\t1\t1",
        "CH_1\tHowto & Style\t2018-01-15 00:00:00\t3000\t1000\t500.0\t250\t12\t1\t1",
        "CH_1\tHowto & Style\t2018-01-22 00:00:00\t4000\t1000\tnan\t0\t13\t1\t1",
        "CH_2\tSports\t2018-02-01 00:00:00\t5000\t0\t900.0\t0\t20\t0\t1",
    ]
    with gzip.open(tsv_path, "wt", encoding="utf-8", newline="") as handle:
        handle.write("\n".join(rows) + "\n")

    lookup = FollowerLookup.from_timeseries_tsv(tsv_path, channel_ids={"CH_1"})
    assert lookup.n_channels == 1

    assert lookup.get_followers_before("CH_1", "2018-01-01T00:00:00Z") == (None, None)
    assert lookup.get_followers_before("CH_1", "2017-12-31T23:59:59Z") == (None, None)
    assert lookup.get_followers_before("CH_1", "2018-01-08T00:00:00Z") == (
        100,
        "2018-01-01T00:00:00Z",
    )
    assert lookup.get_followers_before("CH_1", "2018-01-14T12:00:00Z") == (
        251,
        "2018-01-08T00:00:00Z",
    )
    assert lookup.get_followers_before("CH_1", "2018-02-01T00:00:00Z") == (
        500,
        "2018-01-15T00:00:00Z",
    )
    assert lookup.get_followers_before("CH_2", "2019-01-01T00:00:00Z") == (None, None)


def test_build_posts_csv_end_to_end_synthetic(tmp_path: Path) -> None:
    channels_path = tmp_path / "df_channels_en.tsv.gz"
    ts_path = tmp_path / "df_timeseries_en.tsv.gz"
    meta_path = tmp_path / "yt_metadata_en.jsonl.gz"
    selected_path = tmp_path / "selected_channels.csv"
    out_path = tmp_path / "posts.csv"

    with gzip.open(channels_path, "wt", encoding="utf-8", newline="") as f:
        f.write("category_cc\tjoin_date\tchannel\tname_cc\tsubscribers_cc\tvideos_cc\tsubscriber_rank_sb\tweights\n")
        f.write("Howto & Style\t2015-01-01\tUC_KEEP_0000000000000001\tTestCreatorName\t999999\t10\t1\t1.0\n")
        f.write("Sports\t2015-01-01\tUC_DROP_0000000000000002\tSmallCreator\t5000\t10\t2\t1.0\n")

    with gzip.open(ts_path, "wt", encoding="utf-8", newline="") as f:
        f.write("channel\tcategory\tdatetime\tviews\tdelta_views\tsubs\tdelta_subs\tvideos\tdelta_videos\tactivity\n")
        f.write("UC_KEEP_0000000000000001\tHowto & Style\t2018-01-01 00:00:00\t1000\t0\t1200.4\t0\t5\t0\t1\n")
        f.write("UC_KEEP_0000000000000001\tHowto & Style\t2018-06-01 00:00:00\t5000\t4000\t2500.0\t1300\t10\t5\t1\n")

    with selected_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["channel"])
        w.writeheader()
        w.writerow({"channel": "UC_KEEP_0000000000000001"})
        w.writerow({"channel": "UC_DROP_0000000000000002"})

    records = [
        # Valid kept post (older crawl version - should be replaced by duplicate below)
        {
            "channel_id": "UC_KEEP_0000000000000001",
            "display_id": "vid_001",
            "title": "TestCreatorName skincare tips",
            "description": "See @myhandle https://example.com",
            "upload_date": "2018-03-01 00:00:00",
            "crawl_date": "2019-10-20 10:00:00",
            "view_count": 100.0,
            "like_count": 10.0,
        },
        # Duplicate with newer crawl_date -> should win
        {
            "channel_id": "UC_KEEP_0000000000000001",
            "display_id": "vid_001",
            "title": "TestCreatorName skincare tips",
            "description": "See @myhandle https://example.com",
            "upload_date": "2018-03-01 00:00:00",
            "crawl_date": "2019-10-30 12:00:00",
            "view_count": 150.0,
            "like_count": 12.0,
        },
        # Second kept post (before first ts observation -> followers null)
        {
            "channel_id": "UC_KEEP_0000000000000001",
            "display_id": "vid_002",
            "title": "Daily sunscreen guide",
            "description": "",
            "upload_date": "2017-12-01 00:00:00",
            "crawl_date": "2019-10-30 12:00:00",
            "view_count": 200.0,
            "like_count": None,
        },
        # Dropped: after cutoff
        {
            "channel_id": "UC_KEEP_0000000000000001",
            "display_id": "vid_late",
            "title": "Late sunscreen review",
            "description": "",
            "upload_date": "2019-07-01 00:00:00",
            "crawl_date": "2019-10-30 12:00:00",
            "view_count": 50.0,
            "like_count": 2.0,
        },
        # Dropped: unmatched topic
        {
            "channel_id": "UC_KEEP_0000000000000001",
            "display_id": "vid_notopic",
            "title": "Cooking pasta tutorial",
            "description": "Delicious dinner",
            "upload_date": "2018-04-01 00:00:00",
            "crawl_date": "2019-10-30 12:00:00",
            "view_count": 50.0,
            "like_count": 2.0,
        },
        # Dropped: unselected channel
        {
            "channel_id": "UC_UNSELECTED_0000000009",
            "display_id": "vid_other",
            "title": "Gym workout",
            "description": "",
            "upload_date": "2018-04-01 00:00:00",
            "crawl_date": "2019-10-30 12:00:00",
            "view_count": 50.0,
            "like_count": 2.0,
        },
        # Dropped: creator below min_posts_per_creator=2
        {
            "channel_id": "UC_DROP_0000000000000002",
            "display_id": "vid_small",
            "title": "SmallCreator gym workout",
            "description": "",
            "upload_date": "2018-04-01 00:00:00",
            "crawl_date": "2019-10-30 12:00:00",
            "view_count": 50.0,
            "like_count": 2.0,
        },
    ]
    with gzip.open(meta_path, "wt", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")

    report = build_posts_csv(
        metadata_path=meta_path,
        channels_path=channels_path,
        timeseries_path=ts_path,
        selected_channels_path=selected_path,
        output_path=out_path,
        cutoff_date=datetime(2019, 7, 1, tzinfo=timezone.utc),
        min_posts_per_creator=2,
        salt="unit-test-salt",
        progress_every=0,
    )

    assert report["posts_kept"] == 2
    assert report["creators_kept"] == 1
    assert report["dropped_after_cutoff"] == 1
    assert report["dropped_unmatched_topic"] == 1
    assert report["dropped_duplicates"] == 1
    assert report["posts_dropped_lt_min_posts"] == 1
    assert report["creators_dropped_lt_min_posts"] == 1

    with out_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        assert tuple(reader.fieldnames or ()) == POSTS_COLUMNS
        rows = list(reader)

    assert len(rows) == 2
    by_post = {r["post_id"]: r for r in rows}

    r1 = by_post["vid_001"]
    assert r1["creator_id"].startswith("creator_")
    assert "UC_KEEP" not in r1["creator_id"]
    assert r1["views"] == "150"
    assert r1["likes"] == "12"
    assert r1["comments"] == ""
    assert r1["followers"] == "1200"
    assert r1["topic"] == "skincare"
    assert r1["stats_recorded_at"] == "2019-10-30T12:00:00Z"
    assert "testcreatorname" not in r1["text"].lower()
    assert "@" not in r1["text"]
    assert "http" not in r1["text"].lower()

    r2 = by_post["vid_002"]
    assert r2["followers"] == ""
    assert r2["likes"] == ""
    assert r2["comments"] == ""
    assert r2["topic"] == "sunscreen"

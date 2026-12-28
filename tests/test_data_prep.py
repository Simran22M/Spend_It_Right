"""Unit tests for Part 1 data preparation modules (synthetic data only)."""

from __future__ import annotations

import gzip
from pathlib import Path

import pytest

from data.clean import FollowerLookup, hash_creator_id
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

    # Before first observation -> no pre-post data
    assert lookup.get_followers_before("CH_1", "2018-01-01T00:00:00Z") == (None, None)
    assert lookup.get_followers_before("CH_1", "2017-12-31T23:59:59Z") == (None, None)

    # Exact timestamp match must be excluded (strictly earlier required)
    assert lookup.get_followers_before("CH_1", "2018-01-08T00:00:00Z") == (
        100,
        "2018-01-01T00:00:00Z",
    )

    # Strictly later picks latest valid earlier row (rounded)
    assert lookup.get_followers_before("CH_1", "2018-01-14T12:00:00Z") == (
        251,
        "2018-01-08T00:00:00Z",
    )

    # NaN row is ignored
    assert lookup.get_followers_before("CH_1", "2018-02-01T00:00:00Z") == (
        500,
        "2018-01-15T00:00:00Z",
    )

    # Excluded channel returns (None, None)
    assert lookup.get_followers_before("CH_2", "2019-01-01T00:00:00Z") == (None, None)

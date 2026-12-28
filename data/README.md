# Data Pipeline — Spend It Right

## Source & Licence

- **Dataset:** YouNiverse v1.1 (*Large-Scale Channel and Video Metadata from English YouTube*)
- **Authors:** Manoel Horta Ribeiro & Robert West (2021), EPFL DLab
- **Repository / DOI:** `doi:10.5281/zenodo.4650046` — https://zenodo.org/records/4650046
- **Companion code/docs:** https://github.com/epfl-dlab/YouNiverse
- **Licence:** Creative Commons Attribution 4.0 International (**CC BY 4.0**) — https://creativecommons.org/licenses/by/4.0/legalcode

## Date Range

- **Selected `posts.csv` (`published_at`):** `2006-10-02T00:00:00Z` to `2019-06-30T00:00:00Z`
  - Cutoff applied: videos uploaded on or after `2019-07-01T00:00:00Z` were dropped (~3–4 months prior to the Oct–Nov 2019 crawl window) so newer videos aren't penalized for having less time to accumulate views.
- **Stats captured (`stats_recorded_at`):** `2019-10-29T17:08:48Z` to `2019-11-23T13:27:59Z` (per-video `crawl_date` from `yt_metadata_en.jsonl.gz`)
- **Weekly channel time-series (`df_timeseries_en.tsv.gz`):** early January 2015 – late September 2019

## Known Limits & Leakage Risks

- **Stats recorded at collection time (~Oct–Nov 2019):** `views`, `likes`, and channel summary counts (`subscribers_cc`, `videos_cc` in `df_channels_en.tsv.gz`) were captured during the Oct 29 – Nov 23, 2019 crawl window rather than at a fixed post-age interval.
- **Post-publish follower leakage:** Never use `df_channels_en.tsv.gz`'s `subscribers_cc` as a historical feature. `data/clean.py` uses `FollowerLookup.get_followers_before()`, matching weekly `subs` from `df_timeseries_en.tsv.gz` **strictly before** each video's `published_at` (`datetime < published_at`).
- **Missing `comments` column:** `yt_metadata_en.jsonl.gz` does not contain `comment_count`, and `num_comments.tsv.gz` (754.6 MB on Zenodo) is not currently in `data/raw/`. Per `docs/RULES.md` (*never invent data*), `comments` is left blank/null across all 113,242 rows. It can be joined later if `num_comments.tsv.gz` is downloaded.
- **Scope:** Older English-language YouTube data (ends June 2019 after cutoff), **not India-specific**. Campaign budgets and prices in this project remain simulated INR figures (`simulated = true`).
- **YouTube category coverage:** YouNiverse has no `Lifestyle` category, so channel pre-selection covers `Howto & Style`, `People & Blogs`, and `Sports` (for beauty/skincare/haircare/college-lifestyle/fitness coverage).

## Privacy & Git Hygiene

- `data/raw/` and `data/processed/` are gitignored and must **never** be committed.
- Raw creator IDs (`channel`) are anonymized via salted HMAC-SHA256 using `CREATOR_ID_SALT` from `.env` (`creator_<12 hex>`). Never commit `.env` or any creator names, handles, or profile links.
- Channel names (`name_cc`) are checked **strictly in memory** (both for niche prioritization in `select_channels.py` and for scrubbing from video text in `clean.py`) and are never printed, logged, or saved.
- `post_id` currently retains YouTube's 11-char `display_id` so rows stay uniquely traceable locally; because public video IDs can be looked up externally, `data/processed/posts.csv` must stay gitignored.

## Pipeline Scripts

```bash
# Part 1: Select 400 candidate channels from channels + timeseries files
python -m data.select_channels

# Part 2: Stream 13.64 GB video metadata into data/processed/posts.csv
python -m data.clean
```

- `data/select_channels.py` — Filters `Howto & Style` (140), `People & Blogs` (130), and `Sports` (130) channels with ≥ 104 weekly `subs` rows, history reaching 2019, and ≥ 50 max reported videos. Writes `data/processed/selected_channels.csv`.
- `data/topics.py` — Editable word-boundary keyword rules restricted strictly to the 16 exact names aligned with `RELATED_TOPICS` in `planner/llm.py`. `assign_primary_topic()` returns `None` when nothing matches so `clean.py` explicitly drops unmatched posts instead of inventing an unapproved label.
- `data/clean.py` — Streams `yt_metadata_en.jsonl.gz` in binary mode (byte-slice `channel_id` pre-filter), scrubs emails/URLs/`@handles`/in-memory channel names from `title + description` (capped at 2,000 chars), drops post-cutoff and unmatched-topic rows, deduplicates by `post_id` (keeping latest `crawl_date`), keeps creators with ≥ 30 on-topic posts, attaches pre-publish `followers`, and writes `data/processed/posts.csv` matching `shared/schema.md`.

## Final Output Summary (`data/processed/posts.csv`)

- **File size:** `104.27 MB` (gitignored)
- **Exact columns:** `creator_id, post_id, published_at, text, topic, views, likes, comments, followers, stats_recorded_at`
- **Final rows:** **`113,242` posts** across **`341` creators** (min `30`, median `203`, max `4,978` posts per creator)
- **Metadata lines scanned:** `72,924,794` (`0` JSON errors, `0` fast-filter fallbacks, `210,845` rows matched selected channels)

### Dropped Posts & Creators

| Step | Posts Dropped | Remaining |
| --- | ---: | ---: |
| Matched selected 400 channels | — | 210,845 |
| Invalid channel/post ID | 0 | 210,845 |
| Invalid `published_at` | 0 | 210,845 |
| Uploaded on/after cutoff (`>= 2019-07-01`) | 9,689 | 201,156 |
| Invalid or missing `views` | 0 | 201,156 |
| Empty cleaned `text` | 0 | 201,156 |
| No matching topic (16 allowed) | 87,282 | 113,874 |
| Duplicate `post_id` | 0 | 113,874 |
| Creators with `< 30` on-topic posts | 632 | **113,242** |

| Creator Funnel | Count |
| --- | ---: |
| Selected channels (`selected_channels.csv`) | 400 |
| Seen in `yt_metadata_en.jsonl.gz` | 400 |
| Dropped (not in metadata) | 0 |
| Dropped (0 valid on-topic posts) | 1 |
| Dropped (1–29 valid on-topic posts) | 58 |
| **Final creators kept** | **341** |

### Missing Values in Final `posts.csv`

| Column | Missing Count | Notes |
| --- | ---: | --- |
| `views` | 0 | Required integer ≥ 0 |
| `likes` | 1,108 (0.98%) | Blank when absent in source metadata |
| `comments` | 113,242 (100%) | Intentionally blank (`num_comments.tsv.gz` not downloaded) |
| `followers` | 49,745 (43.93%) | `27,915` pre-2015 posts (`0` coverage); `63,497 / 85,327` (74.4%) of 2015+ posts have strictly pre-publish `followers` |
| `stats_recorded_at` | 0 | Per-video `crawl_date` in ISO-8601 UTC |

### Final Post Counts by Topic

| Topic | Posts |
| --- | ---: |
| `workout` | 22,941 |
| `makeup` | 22,228 |
| `fitness` | 13,636 |
| `gym` | 12,489 |
| `college_lifestyle` | 11,254 |
| `protein` | 10,217 |
| `beauty` | 6,527 |
| `skincare` | 5,352 |
| `serum` | 1,984 |
| `moisturizer` | 1,780 |
| `haircare` | 1,237 |
| `student_lifestyle` | 1,096 |
| `cleanser` | 997 |
| `spf` | 536 |
| `sunscreen` | 494 |
| `shampoo` | 474 |

### Privacy Audit

- `0` duplicate `post_id`, `0` invalid `creator_id` formats, `0` invalid topics, `0` negative metrics, `0` posts `>= 2019-07-01`.
- `0` emails, `0` `@handles`, `0` raw channel ID leaks, and `0` URL hits after fixing dangling `http://`/`https://`/`www.` tokens in `_URL_RE` (`data/clean.py`).

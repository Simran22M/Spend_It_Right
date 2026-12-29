# Data & Agents Report — Spend It Right

> **Scope:** Covers dataset selection, licensing, cleaning pipeline, verified output counts, Trend Scout (`agents/trend.py`), Campaign Auditor (`agents/audit.py`), privacy audit, and known limits. All numbers below come directly from the actual files in `data/processed/` and test/audit runs as of `as_of = 2019-07-01`.

---

## 1. Source & Licence

- **Dataset:** YouNiverse v1.1 (*Large-Scale Channel and Video Metadata from English YouTube*)
- **Authors:** Manoel Horta Ribeiro & Robert West (2021), EPFL DLab
- **Record / DOI:** `doi:10.5281/zenodo.4650046` — https://zenodo.org/records/4650046
- **Companion docs:** https://github.com/epfl-dlab/YouNiverse
- **Licence:** Creative Commons Attribution 4.0 International (**CC BY 4.0**) — https://creativecommons.org/licenses/by/4.0/legalcode
- **Raw files used locally (gitignored under `data/raw/`):**
  - `df_channels_en.tsv.gz` (`5.96 MB`, `136,470` English channels)
  - `df_timeseries_en.tsv.gz` (`571.06 MB`, weekly subscriber/view time-series, Jan 2015 – Sep 2019)
  - `yt_metadata_en.jsonl.gz` (`13.64 GB`, `72,924,794` video records)
  - *Not downloaded:* `num_comments.tsv.gz` (`754.6 MB`) and `youtube_comments.tsv.gz` (`77.2 GB`)

---

## 2. Cleaning Pipeline

### Part 1 — Channel Selection (`data/select_channels.py`)
- Filtered `df_channels_en.tsv.gz` to the three closest categories available in YouNiverse (no `Lifestyle` category exists): **`Howto & Style`**, **`People & Blogs`**, and **`Sports`**.
- Required solid weekly subscriber history in `df_timeseries_en.tsv.gz`: `>= 104` weekly rows (~2 years) with finite non-negative `subs`, history reaching `>= 2019-01-01`, and `>= 50` max reported videos.
- Checked `name_cc` **strictly in memory** (never printed, logged, or saved) to prioritize beauty, skincare, haircare, fitness, and college-lifestyle channels, then filled remaining quota neutrally stratified across 4 subscriber tiers (seed `42`).
- Saved **400 channels** (`140` `Howto & Style`, `130` `People & Blogs`, `130` `Sports`) to gitignored `data/processed/selected_channels.csv`:
  - `selection_group`: `priority = 371`, `stratified = 29`
  - `sub_tier` (latest weekly timeseries row): `micro_lt_50k = 146`, `mid_50k_200k = 114`, `macro_200k_1m = 89`, `mega_1m_plus = 51`

### Part 2 — Video Metadata Cleaning (`data/clean.py`)
- **Streaming read:** Streamed `yt_metadata_en.jsonl.gz` (`72,924,794` lines) line-by-line in binary mode using byte-slice `channel_id` pre-filtering so only selected channels are parsed with `json.loads()` (`0` JSON errors, `0` fallbacks).
- **Date cutoff:** Dropped videos with `published_at >= 2019-07-01T00:00:00Z` (~3–4 months prior to the Oct–Nov 2019 crawl window) so newer uploads aren't penalized for having less time to gain views.
- **Text scrubbing:** Combined `title + description` (capped at `2,000` chars) and removed emails, URLs (including bare dangling `http://`, `https://`, and `www.` prefixes), `@handles`, and each creator's own `name_cc` (matched strictly in memory).
- **Topic assignment (`data/topics.py`):** Mapped cleaned text using editable word-boundary regex rules restricted **exclusively** to the 16 exact topic names aligned with `RELATED_TOPICS` in `planner/llm.py`. Dropped unmatched rows (`None`) so `posts.csv` has non-empty valid `topic` strings matching `shared/schema.md`.
- **Deduplication & minimum history:** Deduplicated on `post_id` (keeping the latest `crawl_date`), dropped invalid rows, and kept only creators with **`>= 30` on-topic posts**.
- **Anonymization & leakage protection:**
  - `creator_id`: salted HMAC-SHA256 (`creator_<12 hex>`) using `CREATOR_ID_SALT` from `.env`.
  - `followers`: looked up via `FollowerLookup.get_followers_before()` from `df_timeseries_en.tsv.gz` **strictly before** `published_at` (`datetime < published_at`). Never uses crawl-time `subscribers_cc`.
  - `comments`: left blank/null (never invented as `0`) because `yt_metadata_en.jsonl.gz` lacks `comment_count` and `num_comments.tsv.gz` is not present.
  - `stats_recorded_at`: set to each video's actual `crawl_date` in ISO-8601 UTC.

---

## 3. Verified Counts (from Actual `data/processed/` Files)

### `data/processed/posts.csv` (`104.27 MB`, gitignored)
- **Exact columns (`shared/schema.md`):** `creator_id, post_id, published_at, text, topic, views, likes, comments, followers, stats_recorded_at`
- **Final rows:** **`113,242` posts** across **`341` creators** (min `30`, median `203`, max `4,978` posts/creator)
- **`published_at` range:** `2006-10-02T00:00:00Z` to `2019-06-30T00:00:00Z`
- **`stats_recorded_at` range:** `2019-10-29T17:08:48Z` to `2019-11-23T13:27:59Z`

| Post Filtering Step | Dropped | Remaining |
| --- | ---: | ---: |
| Matched 400 selected channels (out of 72,924,794 lines) | — | 210,845 |
| Invalid channel / post ID or `published_at` | 0 | 210,845 |
| Uploaded on/after cutoff (`>= 2019-07-01`) | 9,689 | 201,156 |
| Invalid/missing `views` or empty cleaned `text` | 0 | 201,156 |
| No matching topic (16 allowed) | 87,282 | 113,874 |
| Duplicate `post_id` | 0 | 113,874 |
| Creators with `< 30` on-topic posts | 632 | **113,242** |

| Creator Funnel | Count |
| --- | ---: |
| Selected channels (`selected_channels.csv`) | 400 |
| Seen in `yt_metadata_en.jsonl.gz` | 400 |
| Dropped (0 valid on-topic posts) | 1 |
| Dropped (1–29 valid on-topic posts) | 58 |
| **Final creators kept** | **341** |

| Missing Values in `posts.csv` | Missing | Notes |
| --- | ---: | --- |
| `views` | 0 | Required integer ≥ 0 |
| `likes` | 1,108 (0.98%) | Blank when absent in source |
| `comments` | 113,242 (100%) | Intentionally blank (`num_comments.tsv.gz` absent) |
| `followers` | 49,745 (43.93%) | `27,915` pre-2015 posts (`0` coverage); `63,497 / 85,327` (`74.4%`) of 2015+ posts have pre-publish `followers` |
| `stats_recorded_at` | 0 | Per-video `crawl_date` in UTC |

| Topic | Posts | Topic | Posts |
| --- | ---: | --- | ---: |
| `workout` | 22,941 | `serum` | 1,984 |
| `makeup` | 22,228 | `moisturizer` | 1,780 |
| `fitness` | 13,636 | `haircare` | 1,237 |
| `gym` | 12,489 | `student_lifestyle` | 1,096 |
| `college_lifestyle` | 11,254 | `cleanser` | 997 |
| `protein` | 10,217 | `spf` | 536 |
| `beauty` | 6,527 | `sunscreen` | 494 |
| `skincare` | 5,352 | `shampoo` | 474 |

---

## 4. How the Two Agents Work

### Trend Scout (`agents/trend.py` → `data/processed/trends.csv`)
- **Strict cutoff:** Filters to `published_at < as_of` (UTC) *before* computing topics, creator baselines, weekly buckets, or projections.
- **Why creator-normalized relative views:** Raw topic medians are heavily skewed by creator mix (e.g., `student_lifestyle` had a raw median of `484,266` in the prior 8 weeks vs `8,006` in the recent 8 weeks). Dividing each post's views by its creator's own pre-`as_of` median views (`1.0x` = typical post for that creator) neutralizes that skew (`student_lifestyle` moved `+4.5%` → `flat`).
- **Windows & rules:** Compares the recent 8 weeks (`[as_of - 8w, as_of)`) vs the prior 8 weeks (`[as_of - 16w, as_of - 8w)`):
  - `growth`: relative-view change `(recent_rel - earlier_rel) / earlier_rel` (rounded to 4 decimals).
  - `unsure` (`growth` blank): fewer than `15` usable posts **or** fewer than `3` active weeks in either window (or zero prior median).
  - Direction: `>= +0.10` → `rising`, `<= -0.10` → `falling`, otherwise `flat`.
- **4-week projection:** Fits a straight-line linear trend (`numpy.polyfit`, degree 1) across the 16 pre-`as_of` weekly buckets for weekly post counts and active-week median relative views (clamped `>= 0`).
- **Plain-language `evidence`:** Reports weekly post-count change, relative-view % change, and the 4-week projection using only computed real numbers.
- **Actual output (`as_of = 2019-07-01`, `16` rows):**
  - `rising` (`2`): `fitness`, `moisturizer`
  - `flat` (`8`): `beauty`, `haircare`, `makeup`, `protein`, `serum`, `skincare`, `student_lifestyle`, `workout`
  - `falling` (`5`): `cleanser`, `college_lifestyle`, `gym`, `spf`, `sunscreen`
  - `unsure` (`1`): `shampoo`

### Campaign Auditor (`agents/audit.py` → `data/processed/audit.csv`)
- **Strict cutoff:** Filters to `published_at < as_of` (UTC) *before* peer tiering, ratio checks, spike checks, gap checks, or LLM prompts.
- **Screening checks (neutral wording only — never accusations):**
  1. **Unusual view spikes:** In the recent 365 days before `as_of` (else full pre-`as_of` history), flags if `max >= 25x` median **and** `max >= 5x` p90.
  2. **Like-to-view ratio vs peers:** Groups creators into up to 4 peer-size quartiles using pre-`as_of` median views; compares each creator's median `likes / views` (posts with `views >= 100`, `>= 3` valid posts) to the peer tier median; flags `< 0.35x` or `> 2.5x`.
  3. **Comment-to-view ratio vs peers:** Same rule when valid non-null `comments` exist; skips cleanly without fabricating `0` when missing (100% missing in YouNiverse `posts.csv`).
  4. **Posting gaps / inactivity:** `>= 90` days inactive before `as_of` or consecutive gap `>= 90` days inside the past year adds a `check` flag; `>= 365` days inactive before `as_of` or `>= 3` flags sets `exclude`.
- **Status counts (`as_of = 2019-07-01`, `341` creators):**
  - `ok`: **`115`** (`33.7%`) | `check`: **`200`** (`58.7%`) | `exclude`: **`26`** (`7.6%`)
  - Flags triggered: `view_jump = 110`, `like_lower = 43`, `like_higher = 35`, `inactive_90d_plus = 61`, `gap_90d_plus_past_year = 70`
  - Banned accusatory word hits (`fake`, `fraud`, `bot`, `scam`, `cheating`, `fraudulent`): **`0`**
- **Brand-fit tagging (`shared.llm.call_llm()` + cache):**
  - Designed to call `call_llm()` at most once per creator using only top real topics and up to 10 short cleaned pre-`as_of` text snippets, cached in gitignored `data/processed/audit_brand_cache.json` keyed by `(creator_id, pre-as_of sample hash)`.
  - Because `LLM_API_KEY` in `.env` is currently still set to the placeholder (`your_api_key_here`), all `341/341` rows used the deterministic real-topic fallback, labeled in `reasons` as `"brand_tags derived from top real topics (LLM fallback)"`, and **no fallback values were written to the cache**.

---

## 5. Privacy & Git Hygiene Audit

Verified across all **42 git-tracked files** (two binary PDFs in `docs/` skipped) and all **4 local gitignored files** in `data/processed/`:

- **Forbidden files tracked in Git (`data/raw/`, `data/processed/`, `.env`):** **`0`** (all confirmed ignored via `git check-ignore`).
- **Git-tracked files:** **`0` profile links**, **`0` real social handles**, **`0` real creator names** (only code decorators/doc tokens like `@dataclass`, `@pytest.mark.parametrize`, `@handles`; `tests/test_data_prep.py` contains `12` synthetic `UC_KEEP_...` / `UC_DROP_...` / `UC_UNSELECTED_...` test IDs and 1 coincidental generic 2-word phrase `"gym workout"`).
- **Local gitignored `data/processed/` outputs:**
  - `trends.csv` (`16` rows): `0` profile links, `0` raw `UC...` IDs, `0` handles, `0` emails, `0` URLs, `0` name hits.
  - `audit.csv` (`341` rows): `0` profile links, `0` raw `UC...` IDs, `0` handles, `0` emails, `0` URLs, `0` name hits.
  - `selected_channels.csv` (`400` rows, local helper): intentionally holds `400` raw `UC...` IDs; `0` names, `0` handles, `0` profile links, `0` emails, `0` URLs.
  - `posts.csv` (`113,242` rows): `0` profile links, `0` handles, `0` emails, `0` URLs, `0` selected raw `UC...` IDs; `1` external `UC...` ID found inside cleaned video description text, and `7,109` rows (`6.3%`) contain a `>= 10`-character phrase matching another channel's name (cross-creator shoutouts or common English phrases like `"gym workout"`).

### Test Verification
- `python -m pytest tests/test_data_prep.py tests/test_trend.py tests/test_audit.py -q` → **`13 passed` (`1.73s`)** (including strict no-leakage tests verifying posts on or after `as_of` have zero effect on `trend_scout()` and `audit()`, missing/mixed `comments` handling, and LLM caching/fallback tests).

---

## 6. Known Limits & Risks

1. **Historical snapshot & geography:** YouNiverse is older English-language YouTube data (filtered to end `2019-06-30`), **not India-specific**. All INR campaign budgets and creator prices (`prices.csv`) are simulated (`simulated = true`).
2. **Collection-time view/like stats:** `views` and `likes` were captured during the Oct 29 – Nov 23, 2019 crawl window rather than at a fixed post age (e.g., 30 days after publishing). Dropping posts `>= 2019-07-01` reduces recency bias, though older posts still had longer to accumulate views.
3. **Missing `comments`:** `100%` blank in `posts.csv` until `num_comments.tsv.gz` (`754.6 MB`) is optionally downloaded and joined. Comment-ratio checks in Campaign Auditor are therefore skipped on the current dataset.
4. **Missing pre-2015 `followers`:** `43.93%` of rows (`49,745` posts, including all `27,915` pre-2015 posts) have null `followers` because `df_timeseries_en.tsv.gz` begins in January 2015. Downstream models must handle nullable `followers` without using post-publish `subscribers_cc`.
5. **Simple linear Trend Scout projection:** OLS on 16 weekly medians is transparent and fast, but sensitive to single spiky weeks (e.g., `college_lifestyle` shows `falling` `-12.7%` comparing full 8-week windows while its 4-week linear projection reads `~4.40x` due to spiky late weeks).
6. **LLM brand-fit fallback active:** Until a valid `LLM_API_KEY` is placed in `.env` and `python -m agents.audit --as-of 2019-07-01` is re-run, `brand_tags` reflect each creator's top real pre-`as_of` topics rather than Gemini-classified content tags.
7. **Text/ID residuals in gitignored `posts.csv`:** `post_id` retains YouTube's 11-char `display_id` (publicly resolvable), `1` external `UC...` ID remains inside video text, and some descriptions mention third-party channel names/common phrases. Keep `data/raw/` and `data/processed/` strictly out of Git.
8. **Platform ToS caveat:** CC BY 4.0 applies to the Zenodo dataset release; underlying YouTube Terms of Service redistribution limits remain unverified, so raw and processed datasets should stay local and gitignored.

# Data Pipeline — Spend It Right

## Source & Licence

- **Dataset:** YouNiverse v1.1 (*Large-Scale Channel and Video Metadata from English YouTube*)
- **Authors:** Manoel Horta Ribeiro & Robert West (2021), EPFL DLab
- **Repository / DOI:** `doi:10.5281/zenodo.4650046` — https://zenodo.org/records/4650046
- **Companion code/docs:** https://github.com/epfl-dlab/YouNiverse
- **Licence:** Creative Commons Attribution 4.0 International (**CC BY 4.0**) — https://creativecommons.org/licenses/by/4.0/legalcode

## Date Range

- **Video metadata (`upload_date`):** May 2005 – October 2019 (pending full video-metadata processing)
- **Weekly channel time-series (`df_timeseries_en.tsv.gz`):** early January 2015 – late September 2019

## Known Limits & Leakage Risks

- **Stats recorded at collection time (~Oct–Nov 2019):** Video view/like/comment snapshots and channel summary counts (`subscribers_cc`, `videos_cc` in `df_channels_en.tsv.gz`) were recorded during the Oct 29 – Nov 23, 2019 crawl window rather than at a fixed post-age interval.
- **Post-publish follower leakage:** Never use `df_channels_en.tsv.gz`'s `subscribers_cc` as a historical feature. Use `FollowerLookup.get_followers_before()` in `data/clean.py`, which reads weekly `subs` from `df_timeseries_en.tsv.gz` strictly before each video's `published_at` timestamp (`datetime < published_at`).
- **Scope:** Older English-language YouTube data (ends October 2019), **not India-specific**. Campaign budgets and prices in this project remain simulated INR figures (`simulated = true`).
- **YouTube category coverage:** YouNiverse has no `Lifestyle` category, so channel pre-selection covers `Howto & Style`, `People & Blogs`, and `Sports` (for beauty/skincare/haircare/college-lifestyle/fitness coverage).
- **Comments note:** `yt_metadata_en.jsonl.gz` does not include per-video comment counts; `num_comments.tsv.gz` is required when populating `comments` in `posts.csv`.

## Privacy & Git Hygiene

- `data/raw/` and `data/processed/` are gitignored and must **never** be committed.
- Raw creator IDs (`channel`) are anonymized via salted HMAC-SHA256 using `CREATOR_ID_SALT` from `.env` (`data/clean.py`). Never commit `.env` or any creator names, handles, or profile links.
- In `data/select_channels.py`, `name_cc` is checked **strictly in memory** to prioritize relevant creator niches and is never printed, logged, or saved.

## Current Stage (Part 1 — Channel & Timeseries Prep)

Using **only** `data/raw/df_channels_en.tsv.gz` and `data/raw/df_timeseries_en.tsv.gz`:

- `data/select_channels.py` — Filters `Howto & Style`, `People & Blogs`, and `Sports` channels with solid weekly subscriber history (≥ 104 weekly observations, reaching 2019, ≥ 50 max videos reported), prioritizes niche channels in memory, fills neutrally across subscriber tiers up to 400 channels, and writes anonymous-safe IDs + timeseries summaries to `data/processed/selected_channels.csv`.
  ```bash
  python -m data.select_channels
  ```
- `data/topics.py` — Editable keyword-to-topic rules restricted strictly to the 16 exact names aligned with `RELATED_TOPICS` in `planner/llm.py`:
  `skincare`, `sunscreen`, `spf`, `serum`, `moisturizer`, `cleanser`, `beauty`, `makeup`, `haircare`, `shampoo`, `college_lifestyle`, `student_lifestyle`, `fitness`, `gym`, `workout`, `protein`.
  `assign_primary_topic()` returns `None` when nothing matches so final `posts.csv` generation (where `shared/schema.md` expects a non-empty `string`) explicitly drops unmatched posts rather than inventing a topic.
- `data/clean.py` — Reusable `load_creator_salt()`, `hash_creator_id()`, and `FollowerLookup` helpers. Video-metadata cleaning into `data/processed/posts.csv` (including the final `>= 30 posts` per creator filter) will be added once `yt_metadata_en.jsonl.gz` is ready.

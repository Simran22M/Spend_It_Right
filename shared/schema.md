# Shared Data & Interface Schema

All team modules exchange data using the schemas below. Real processed outputs live in `data/processed/` (gitignored pending licence review). Clearly marked placeholder files live in `shared/samples/`.

## Conventions

- **Creator IDs:** Always anonymous salted hashes or opaque IDs (e.g., `creator_001`). Never include creator names, handles, or profile links.
- **Timestamps / dates:** ISO-8601 strings in UTC (e.g., `2026-10-15T14:30:00Z` for timestamps, `2026-11-01` for `as_of` dates).
- **Ordering:** Only data strictly earlier than `as_of` may be used to produce predictions, trends, audits, or prices for that `as_of` date.
- **Simulated / fake labels:** Simulated prices must always carry `simulated = true`. Any placeholder sample data must be visibly labelled `FAKE`.

---

## 1. `posts.csv`

Cleaned historical social media posts (produced by `data/clean.py`).

| Column | Type | Notes |
| --- | --- | --- |
| `creator_id` | string | Anonymous creator identifier (no name/handle) |
| `post_id` | string | Unique post identifier |
| `published_at` | string (ISO-8601) | When the post went live |
| `text` | string | Cleaned caption/title with names, handles, and links removed |
| `topic` | string | Assigned topic label (e.g., `skincare`, `sunscreen`) |
| `views` | integer | Observed view count (>= 0) |
| `likes` | integer | Observed like count (>= 0) |
| `comments` | integer | Observed comment count (>= 0) |
| `followers` | integer or null | Follower count; document in report if recorded after posting |
| `stats_recorded_at` | string (ISO-8601) or null | When engagement stats were captured |

---

## 2. `predictions.csv`

Per-post performance forecasts produced by Influencer Intel (`model/`).

| Column | Type | Notes |
| --- | --- | --- |
| `creator_id` | string | Anonymous creator identifier |
| `topic` | string | Topic for which the prediction applies |
| `p10_views` | number | 10th-percentile predicted views per post (low end) |
| `p50_views` | number | 50th-percentile predicted views per post (expected/median) |
| `p90_views` | number | 90th-percentile predicted views per post (high end) |
| `recent_avg_views` | number | Creator's recent average views before `as_of` (baseline) |
| `n_past_posts` | integer | Count of earlier posts used for this creator/topic |

**Constraints:** `0 <= p10_views <= p50_views <= p90_views`; `n_past_posts >= 0`.

---

## 3. `trends.csv`

Topic trajectory summary produced by Trend Scout (`agents/trend.py`).

| Column | Type | Notes |
| --- | --- | --- |
| `topic` | string | Topic label matching `posts.csv` / `predictions.csv` |
| `direction` | enum string | One of: `rising`, `flat`, `falling`, `unsure` |
| `growth` | number or null | Estimated relative growth rate (e.g., `0.25` for +25%); null if `unsure` |
| `evidence` | string | Plain-language summary of supporting counts/views |
| `as_of` | string (ISO-8601 date) | Cutoff date; only posts before `as_of` were used |

---

## 4. `audit.csv`

Trust and brand-fit screening produced by Campaign Auditor (`agents/audit.py`).

| Column | Type | Notes |
| --- | --- | --- |
| `creator_id` | string | Anonymous creator identifier |
| `status` | enum string | One of: `ok`, `check`, `exclude` |
| `reasons` | string | Neutral, plain-language reasons (e.g., `"worth checking"`); never accusations |
| `brand_tags` | string | Comma- or semicolon-separated content/brand-fit tags |

---

## 5. `prices.csv`

Simulated per-post creator pricing produced by `planner/prices.py`.

| Column | Type | Notes |
| --- | --- | --- |
| `creator_id` | string | Anonymous creator identifier |
| `price_inr` | number | Simulated price per post in INR (> 0) |
| `simulated` | boolean | **Always `true`** |

---

## 6. `plan.json`

Campaign spending plan produced by `planner/plan.py`.

| Field | Type | Notes |
| --- | --- | --- |
| `budget` | number | Total campaign budget in INR |
| `as_of` | string (ISO-8601 date) | Planning cutoff date |
| `items` | array of objects | Selected creator bookings (see below) |
| `total_spend` | number | Sum of `spend` across `items`; must be `<= budget` |
| `total_range` | object | Combined outcome range `{ "low": number, "expected": number, "high": number }` (estimated via simulation, not a naive sum of individual lows/highs) |
| `left_out` | array of objects | Creators not selected: `[{ "creator_id": string, "reason": string }]` |
| `given_up` | array of strings | Concrete trade-offs (left-out creators, capped posts, unspent budget) |
| `disagreements` | array of strings | Plain-language notes for active agent disagreements and how rules settled them |
| `could_be_wrong_if` | array of strings | Key assumptions or risks that could invalidate the plan |
| `unbookable_reason` | string (optional) | Only present when `items` is empty; clearly explains why nothing could be booked |

### Each object in `items`

| Field | Type | Notes |
| --- | --- | --- |
| `creator_id` | string | Anonymous creator identifier |
| `posts` | integer | Number of posts booked (typically `1` or `2`) |
| `spend` | number | Total spend on this creator in INR (`posts * price_inr`) |
| `low` | number | Low-end expected views for the booked posts |
| `expected` | number | Expected (median) views for the booked posts |
| `high` | number | High-end expected views for the booked posts |
| `reason` | string | Plain-language explanation referencing model/agent facts |
| `risk` | string | Concise risk level/note (e.g., `"low"`, `"medium"`, `"high"` or short phrase) |
| `could_be_wrong_if` | array of strings | Creator-specific risks or conditions that would prove this booking wrong |

**Constraints:** `0 <= low <= expected <= high` on every item and on `total_range`. All prices reflected in `spend`, `budget`, and `total_spend` are assumed/simulated INR figures unless provided by the manager.

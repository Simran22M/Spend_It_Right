# Spend It Right — Final Test-Set Evaluation Report

All numbers below come strictly from a single reproducible run of the saved models and validation-only conformal calibration (no retraining, no retuning):

```bash
python -m model.evaluate --input data/processed/posts.csv
```

Full JSON output: [`model/artifacts/evaluate_results.json`](../model/artifacts/evaluate_results.json) (cached rerun runtime: `30.69s`, `seed=42`). This document is maintained separately and is not overwritten by `model/evaluate.py`.

## Dataset & Split

| Item | Value |
| --- | --- |
| Input | `data/processed/posts.csv` |
| Total rows / creators / topics | `113,242` rows / `341` anonymous creators / `16` topics |
| Date span | `2006-10-02` to `2019-06-30` |
| Train cutoff (`train_end`) | `<= 2018-01-01` |
| Validation cutoff (`val_end`) | `<= 2018-09-14` |
| Held-out test period | `2018-09-15` to `2019-06-30` (`16,968` rows; `16,966` evaluated, `2` cold-start skipped) |

---

## Check 1 — Later-Post Test (Held-Out Test Set, `n = 16,966`)

All errors are computed on `log1p(views)`. Bias is `predicted - actual` (positive means over-prediction).

| Model | MAE (`log1p views`) | RMSE (`log1p views`) | Pinball q50 | Mean Bias (`pred - actual`) | Median Bias | `P(y <= pred)` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **LightGBM p50** | **1.0021** | **1.5194** | **0.5010** | +0.1698 | +0.1328 | 0.559 |
| Prev-10 median | 1.0521 | 1.6494 | 0.5260 | +0.2055 | +0.1094 | 0.553 |
| Baseline 1 (recent 10-post mean) | 1.3037 | 1.9462 | 0.6519 | +0.8278 | +0.5824 | 0.715 |

### Where LightGBM p50 Loses vs Previous-10 Median

*(Positive diff = LightGBM p50 has higher MAE than prev-10 median.)*

- **By creator size (`prev_views_median_10`):** LightGBM p50 beat both baselines in all 5 buckets (`<1k`, `1k-5k`, `5k-20k`, `20k-100k`, `>=100k`). Smallest margin vs prev-10 median was `1k-5k` (`n=4,691`, MAE `0.7899` vs `0.8010`, diff `-0.0112`); highest absolute error was `20k-100k` (`n=4,258`, MAE `1.4629` vs `1.5767`, diff `-0.1138`).
- **By topic (5 of 16 topics slightly worse than prev-10 median):**
  - `cleanser` (`n=120`): `0.7062` vs `0.6902` (**`+0.0160`**)
  - `beauty` (`n=1,404`): `0.8395` vs `0.8350` (**`+0.0045`**)
  - `haircare` (`n=199`): `0.8864` vs `0.8834` (**`+0.0030`**)
  - `sunscreen` (`n=131`): `0.5810` vs `0.5785` (**`+0.0025`**)
  - `moisturizer` (`n=274`): `0.7863` vs `0.7843` (**`+0.0020`**)
  - LightGBM p50 beat Baseline 1 on all 16 topics and beat prev-10 median on the remaining 11 topics (largest gain: `college_lifestyle`, `n=3,012`, `2.0260` vs `2.2592`, diff `-0.2332`).
- **By history length (`n_past_posts`):**
  - LightGBM p50 was marginally worse than prev-10 median on **`200-499`** (`n=5,850`): `0.7548` vs `0.7542` (**`+0.0006`**).
  - It beat both baselines on `1-9` (`n=18`, `1.7552` vs `2.1566`), `10-49` (`n=399`, `0.9406` vs `0.9883`), `50-199` (`n=3,880`, `0.8532` vs `0.8716`), and `500+` (`n=6,819`, `1.3006` vs `1.4112`).

---

## Check 2 — Zero-Shot LLM Baseline (Fixed Sample of 50 Test Posts)

- Model: `gemini:gemini-3.5-flash-lite` (same 23 features as LightGBM; no creator IDs, raw captions, post IDs, followers, or actuals sent).
- Cache: [`model/artifacts/llm_test_cache.jsonl`](../model/artifacts/llm_test_cache.jsonl) — `50/50` answered, `0` errors, `0` pending.

| Model | MAE (`log1p views`) | RMSE (`log1p views`) | Pinball q50 | vs LightGBM MAE |
| --- | ---: | ---: | ---: | ---: |
| **LightGBM p50** | **0.8525** | **1.4075** | **0.4262** | `0.0000` |
| Prev-10 median | 0.9324 | 1.6317 | 0.4662 | `+0.0800` |
| LLM baseline | 0.9504 | 1.5206 | 0.4752 | `+0.0979` |
| Baseline 1 (recent 10-post mean) | 1.2958 | 2.1260 | 0.6479 | `+0.4433` |

---

## Check 3 — Coverage & Width of the 80% Range (Test Set, `n = 16,966`)

Saved asymmetric two-sided CQR offsets (`calibration.json`): `q_lo = +0.3878`, `q_hi = +0.0151` (log-ratio target space). Raw quantile crossings before calibration: **`0 / 16,966`** (`p10 > p50 = 0`, `p50 > p90 = 0`).

| Interval | `P(y < low)` | `P(y <= p50)` | `P(y > high)` | 80% Coverage | Mean Width (`log1p views`) | Median Width | Pinball q10 | Pinball q50 | Pinball q90 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Raw (uncalibrated) | 0.167 | 0.559 | 0.084 | 0.749 | 2.619 | 2.545 | 0.3022 | 0.5010 | 0.2488 |
| **Calibrated (CQR)** | **0.097** | **0.559** | **0.083** | **0.820** | **3.022** | **2.948** | **0.2913** | **0.5010** | **0.2491** |

Conformal calibration lifted test-set coverage from `0.749` to `0.820`, brought the lower tail from `0.167` down to `0.097`, and improved `pinball_q10` from `0.3022` to `0.2913` at the cost of widening the mean interval by `0.403` in `log1p(views)`.

---

## Check 4 — Plan Backtest (`make_plan` Balanced vs Most-Followed)

- **Current planner settings:** `wide_range_threshold = 8.0`, balanced `risk_penalty = 0.10`, `max_creator_share = 0.30`, `max_posts_per_creator = 2`. These settings were changed after the first test run, chosen from the spread of predictions, not from test results.
- Budget: **INR 1,000,000**; horizon: **60 days**; audit run with **`use_llm=False`** (no audit cache existed; real-topic fallback used).
- Both plans share the same budget, simulated prices (`blended`, `cpm`, `followers`), max `2` posts/creator, and `30%` max creator share cap. Booked creators who did not post inside the 60-day window count as **`0` views**.
- **Overall record (current settings):** **`8` wins, `4` losses, `0` ties** (`12` runs) — `blended`: `3W–1L`, `cpm`: `1W–3L`, `followers`: `4W–0L`.

| `as_of` | Formula | `make_plan` views | `most_followed` views | `plan` spend | `mf` spend | `plan` no-post | `mf` no-post | In 80% `total_range` | Winner |
| --- | --- | ---: | ---: | ---: | ---: | :---: | :---: | :---: | --- |
| `2018-10-01` | `blended` | 2,523,706 | 137,569 | 1,000,000 | 1,000,000 | 1/12 | 0/5 | Yes | `make_plan` |
| `2018-10-01` | `cpm` | 4,383,083 | 1,557,670 | 1,000,000 | 1,000,000 | 2/26 | 1/10 | Yes | `make_plan` |
| `2018-10-01` | `followers` | 6,574,870 | 133,413 | 1,000,000 | 1,000,000 | 3/18 | 1/5 | Yes | `make_plan` |
| `2018-12-01` | `blended` | 1,290,107 | 364,335 | 1,000,000 | 996,000 | 0/20 | 0/4 | No (below `1,443,730`) | `make_plan` |
| `2018-12-01` | `cpm` | 893,212 | 16,680,472 | 1,000,000 | 1,000,000 | 1/18 | 1/9 | No (below `1,519,278`) | **`most_followed`** |
| `2018-12-01` | `followers` | 2,479,158 | 220,018 | 1,000,000 | 1,000,000 | 0/21 | 0/4 | Yes | `make_plan` |
| `2019-02-01` | `blended` | 1,446,064 | 260,978 | 1,000,000 | 1,000,000 | 4/19 | 0/5 | No (below `1,544,909`) | `make_plan` |
| `2019-02-01` | `cpm` | 2,186,092 | 6,912,909 | 1,000,000 | 999,000 | 2/28 | 2/11 | No (below `2,266,780`) | **`most_followed`** |
| `2019-02-01` | `followers` | 1,857,236 | 29,862 | 1,000,000 | 1,000,000 | 3/16 | 3/5 | No (below `3,305,420`) | `make_plan` |
| `2019-04-01` | `blended` | 538,005 | 4,009,938 | 1,000,000 | 998,000 | 4/16 | 0/5 | No (below `1,425,196`) | **`most_followed`** |
| `2019-04-01` | `cpm` | 1,653,259 | 3,655,855 | 1,000,000 | 999,000 | 7/30 | 1/10 | No (below `1,812,716`) | **`most_followed`** |
| `2019-04-01` | `followers` | 1,776,102 | 122,220 | 1,000,000 | 999,000 | 5/15 | 2/4 | No (below `2,906,605`) | `make_plan` |

- **Notable losses:** Under `cpm` pricing, `most_followed` won `3` of `4` start dates—most dramatically on `2018-12-01` (`16,680,472` vs `893,212` views)—and also won `2019-04-01 blended` (`4,009,938` vs `538,005`).
- **Plan `total_range` coverage (current settings):** Realized views landed inside `make_plan`'s simulated 80% `total_range` in **`4 / 12`** runs (all **`8`** misses were **below** `low`; `0` were above `high`).

### Previous Run — Old Planner Settings (Reference Only)

First run recorded before changing planner defaults (`ad75879`; old settings: `wide_range_threshold = 1.0`, `risk_penalty = 0.25`):

- **Overall record (old settings):** **`8` wins, `4` losses, `0` ties** (`12` runs) — `blended`: `3W–1L`, `cpm`: `1W–3L`, `followers`: `4W–0L`.
- **Plan `total_range` coverage (old settings):** **`6 / 12`** (`5` misses above `high`, `1` below `low`).

| `as_of` | Formula | `make_plan` views (old) | `most_followed` views | `plan` no-post | `mf` no-post | In 80% `total_range` | Winner |
| --- | --- | ---: | ---: | :---: | :---: | :---: | --- |
| `2018-10-01` | `blended` | 629,258 | 137,569 | 4/33 | 0/5 | No | `make_plan` |
| `2018-10-01` | `cpm` | 4,279,652 | 1,557,670 | 6/49 | 1/10 | No | `make_plan` |
| `2018-10-01` | `followers` | 1,430,118 | 133,413 | 4/35 | 1/5 | Yes | `make_plan` |
| `2018-12-01` | `blended` | 1,376,140 | 364,335 | 1/43 | 0/4 | Yes | `make_plan` |
| `2018-12-01` | `cpm` | 1,342,599 | 16,680,472 | 3/40 | 1/9 | Yes | `most_followed` |
| `2018-12-01` | `followers` | 2,064,990 | 220,018 | 1/30 | 0/4 | Yes | `make_plan` |
| `2019-02-01` | `blended` | 2,128,841 | 260,978 | 2/38 | 0/5 | No | `make_plan` |
| `2019-02-01` | `cpm` | 2,532,666 | 6,912,909 | 3/38 | 2/11 | No | `most_followed` |
| `2019-02-01` | `followers` | 1,907,758 | 29,862 | 1/28 | 3/5 | No | `make_plan` |
| `2019-04-01` | `blended` | 941,741 | 4,009,938 | 4/31 | 0/5 | Yes | `most_followed` |
| `2019-04-01` | `cpm` | 2,364,580 | 3,655,855 | 9/44 | 1/10 | No | `most_followed` |
| `2019-04-01` | `followers` | 880,852 | 122,220 | 3/26 | 2/4 | Yes | `make_plan` |

---

## Limitations

1. **Late-recorded views and likes (past stats):** `stats_recorded_at` runs from **`2019-10-29` to `2019-11-23`** (Oct–Nov 2019, after the `2019-07-01` prediction date and after publishing on **`113,242 / 113,242`** rows). All **`112,654 / 112,654`** rows with prior history therefore rely on earlier posts whose `views` and `likes` reflect later-accumulated snapshot counts.
2. **Pre-post followers (missingness, not late-recording):** Confirmed in `data/clean.py` (`FollowerLookup.get_followers_before`), `followers` are looked up strictly from **before** each post (`datetime < published_at`), but are missing for **`49,745 / 113,242`** rows. `followers` remain excluded from the LightGBM model; in Check 4, creators without followers fall back to `cpm` pricing (`1` creator per follower-based start date) and are omitted from the most-followed ranking.
3. **Date-only timestamps:** All **`113,242`** timestamps are midnight UTC (`00:00:00`), so `hour` carries no signal (dropped) and there are **`23,025`** same-creator, same-timestamp pairs whose intra-day order is unknown.
4. **No comments:** `comments` is missing on **`113,242 / 113,242`** rows (comment features dropped from the model; comment-ratio checks skipped by `audit`). Also missing: `1,108` `likes` values.
5. **Small LLM sample:** Check 2 evaluates only **`50`** test posts (though all `50/50` answered with `0` errors), so sampling variance on that comparison is much wider than on the full `16,966`-row test set.
6. **Calibration fit on the tuning split:** The conformal offsets (`q_lo = +0.3878`, `q_hi = +0.0151`) were fit on the same validation split used earlier for early stopping and hyperparameter selection rather than a separate held-out calibration split.
7. **`p50` bias:** On the test set, LightGBM `p50` slightly over-predicts on average: mean bias `pred - actual = +0.1698` (`log1p views`), median bias `+0.1328`, and **`P(y <= p50) = 0.559`** (ideal `0.500`). Prev-10 median shows a similar drift (`mean bias +0.2055`, `P(y <= pred) = 0.553`), reflecting view decay / snapshot effects over time.
8. **Simulated prices, non-LLM audit, and post-first-run planner settings:** Prices in Check 4 are **simulated** INR values (`simulated = true`), and `audit()` ran with `use_llm=False` (real-topic fallback for `brand_tags`). Planner settings (`wide_range_threshold = 8.0`, balanced `risk_penalty = 0.10`) were changed after the first test run based on the spread of predictions, not test results; the old-settings run (`8W–4L`, `6/12` in `total_range`) is kept above for reference.

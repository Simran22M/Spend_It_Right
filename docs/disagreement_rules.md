# Agent Disagreement Rules

This document mirrors the rules enforced in `planner/plan.py` (`DISAGREEMENT_RULES`).
Whenever the Trend Scout, Influencer Intel, Campaign Auditor, or the manager's
campaign goal disagree, the planner applies these rules deterministically.

## 1. Excluded by Audit vs Strong Prediction or Rising Topic

- **Trigger:** `audit.status == "exclude"` (regardless of predicted views or topic trend).
- **Decision:** Do **not** book the creator (`0` posts).
- **What the manager sees:** Listed in `left_out` with neutral audit wording
  (e.g., `"worth checking"` — never accusing a creator of fraud). If the creator
  had strong predictions or a rising topic, the disagreement is recorded in
  `disagreements` and `given_up`.

## 2. Audit "Check" vs Rising Topic (and Conservative Cap for All "Check" Creators)

- **Trigger:** `audit.status == "check"`.
- **Decision:** Cap the creator at **1 post** and **10% of the campaign budget**,
  whether or not the topic is rising. Do not drop them purely because the topic
  is not rising; if their per-post price exceeds 10% of the budget, leave them
  out and explain why.
- **What the manager sees:** When the topic is rising, `disagreements` explicitly
  flags the conflict between the rising trend and the audit check, and tells the
  manager **what to verify** from `audit.reasons`. The creator's item also carries
  `risk: "high"` and a verification item in `could_be_wrong_if`.

## 3. Strong Prediction vs Wide Forecast Range

- **Trigger:** Relative spread `(p90_views - p10_views) / p50_views >= wide_range_threshold`
  (default **`8.0`**, configurable in `make_plan`, alongside default uncertainty penalty
  `risk_penalty = 0.10`; follow-up risk modes use `safer: 0.15`, `balanced: 0.10`,
  `bolder: 0.05`).
- **Decision:** Give the creator a smaller share — cap at **`wide_range_max_posts`**
  (default **`1` post**) and **`wide_range_max_share`** (default **`20%` of budget**,
  configurable in `make_plan`). If the creator also has `audit.status == "check"`,
  the stricter **10%** cap applies.
- **`bolder` exception:** When the manager explicitly asks for a **bolder**
  approach (`planner/followup.py`), the wide-range limit is lifted to up to
  **2 posts** and **30% of the budget** with a lower uncertainty penalty. Both the
  reply and the plan's `could_be_wrong_if` clearly tell the manager in plain
  words that the wide-range limit is lifted (the `check` cap of 1 post / 10%
  still applies).
- **What the manager sees:** Recorded in `disagreements`, `reason`, `given_up`
  (noting the trimmed second post if eligible), and the item's `could_be_wrong_if`.

## 4. Good Numbers vs Poor Brand Fit

- **Trigger:** The creator either matches an explicit `avoid_tags` entry, **or**
  the campaign goal specifies topics/tags and the creator matches none of them
  (`fit_label == "weak"`).
- **Decision:** Leave the creator out (`0` posts), even if their predicted views
  are high.
- **What the manager sees:** Listed in `left_out` with the brand-fit mismatch
  reason, and recorded in `disagreements` and `given_up`.

## Output Guarantees

- Every booked item includes `reason`, `risk`, and `could_be_wrong_if`.
- Every plan includes `disagreements` and `given_up` (what was traded away).
- If nothing can be booked, the plan clearly states why in `could_be_wrong_if`,
  `given_up`, and `unbookable_reason`.
- Any LLM rephrasing (`planner/llm.py: explain_plan`) may only copy facts and
  exact numbers from `plan.json` or the manager's message. Replies containing
  any ungrounded number are rejected and replaced with a deterministic summary.

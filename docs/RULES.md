# Team Rules — Spend It Right

These rules apply to every team member (and every coding agent working in this repository).

## Core Rules

- Python. Streamlit app. LightGBM model. PuLP planner.
- Never invent data or results. Label simulated values.
- Creator IDs are anonymous. No creator names or handles in committed files.
- API keys only in `.env`. Raw data is never committed.
- Edit only your own folder, plus `tests/`, `docs/` and `requirements.txt`. Ask before changing `shared/`.
- Explain the plan and wait for approval before coding.

## Folder Ownership

| Owner | Primary Folder(s) | Scope |
| --- | --- | --- |
| Divya | `data/`, `agents/` | Dataset selection & cleaning, Trend Scout, Campaign Auditor, data checks |
| Simran | `model/` | Splits, baselines, LightGBM quantile model, calibration, evaluation checks |
| Trisha | `planner/`, `shared/` | Shared schemas & LLM helper, simulated prices, PuLP planner, goal parsing, follow-ups |
| Rayna | `app/` | Streamlit interface, follow-up UX, deployment, end-to-end testing & video |

Shared areas everyone may update: `tests/`, `docs/`, and `requirements.txt`. Always ask Trisha and the team before editing anything inside `shared/`.

## Extra Guardrails

- **No data leakage:** Features, baselines, trends, audits, and simulated prices for any date `as_of` must use only information from before `as_of`. Flag any field recorded after publishing (such as later follower counts).
- **Neutral audit wording:** Suspicious metrics are things to verify (e.g., `"worth checking"`), never accusations of fraud or fake accounts.
- **No LLM-invented numbers:** The language model may understand goals and rephrase facts, but every reported number must come from real data, trained models, simulated-and-labelled inputs, or the manager.
- **Data licensing & commits:** Keep `data/raw/` and `data/processed/` out of Git until the dataset licence is verified. Always check diffs and history for creator names, handles, profile links, and API keys before merging.
- **Samples are fake:** Everything inside `shared/samples/` is placeholder data clearly marked `FAKE` and must never be presented as real results.

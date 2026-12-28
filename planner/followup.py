"""Follow-up message handler for Spend It Right.

Every change request updates structured state and **reruns** ``make_plan()``
rather than editing plan text.

Supported deterministic intents:
    - ``why_not``: "why not creator_003?"
    - ``set_budget``: "cut the budget to 6,00,000" / "increase budget to 12 lakh"
    - ``exclude_creator``: "exclude creator_001" / "remove creator_004"
    - ``include_creator``: "include creator_003" / "add back creator_003"
      (audit-excluded creators require an explicit confirmation right after a
      clear warning, and are overridden cautiously to ``status='check'`` so
      they remain capped at 1 post and 10% of budget)
    - ``change_topic``: "change topic to fitness"
    - ``change_audience``: "change audience to working professionals"
    - ``set_risk_mode``: "prefer safer" / "prefer bolder" / "balanced"
    - ``approve``: freezes the plan so later edits cannot silently modify it

LLM fallback:
    - Uses ``shared.llm.call_llm()`` only when no deterministic rule matches
      (to handle unusual phrasings, including Hinglish).
    - **Never** allowed to trigger ``approve`` or confirm an excluded-creator
      override. Budgets are always cross-checked via ``parse_inr_budget()``.
    - A ``confirm`` reply only counts immediately after the warning; any other
      message clears ``pending_confirmation``.
"""

from __future__ import annotations

import copy
import json
import re
from typing import Any

import pandas as pd

from planner.llm import _expand_related_topics, _strip_json_fences, parse_inr_budget
from planner.plan import make_plan
from shared.llm import call_llm

RISK_MODES: dict[str, dict[str, float | int]] = {
    "safer": {"risk_penalty": 0.50, "wide_range_max_share": 0.15, "wide_range_max_posts": 1},
    "balanced": {"risk_penalty": 0.25, "wide_range_max_share": 0.20, "wide_range_max_posts": 1},
    "bolder": {"risk_penalty": 0.05, "wide_range_max_share": 0.30, "wide_range_max_posts": 2},
}

# Actions the LLM fallback is allowed to classify (NEVER approve or confirm!)
ALLOWED_LLM_FALLBACK_ACTIONS = {
    "why_not",
    "set_budget",
    "exclude_creator",
    "include_creator",
    "change_topic",
    "change_audience",
    "set_risk_mode",
}

_CREATOR_ID_PATTERN = re.compile(r"\b(creator_[a-z0-9_]+)\b", re.IGNORECASE)
_CONFIRM_PATTERN = re.compile(
    r"^\s*(?:confirm|yes|yeah|yep|ok(?:ay)?\s*,?\s*(?:add|include|proceed|confirm)|"
    r"proceed|go\s+ahead|haan)\b",
    re.IGNORECASE,
)


def _format_inr(amount: float | int) -> str:
    return f"INR {int(round(float(amount))):,}"


def _clone_state(state: dict[str, Any]) -> dict[str, Any]:
    """Shallow-clone mutable state collections without mutating caller DataFrames."""
    new_state = dict(state)
    new_state["goal"] = copy.deepcopy(state.get("goal", {}))
    if isinstance(new_state["goal"], str):
        new_state["goal"] = {"topics": [], "audience": "", "raw_goal": new_state["goal"]}
    new_state["excluded_creators"] = set(state.get("excluded_creators", set()))
    new_state["allowed_excluded_creators"] = set(state.get("allowed_excluded_creators", set()))
    new_state["planner_kwargs"] = dict(state.get("planner_kwargs", {}))
    new_state["approved"] = bool(state.get("approved", False))
    if "pending_confirmation" in state and state["pending_confirmation"] is not None:
        new_state["pending_confirmation"] = dict(state["pending_confirmation"])
    else:
        new_state["pending_confirmation"] = None
    return new_state


def _known_creator_ids(state: dict[str, Any]) -> set[str]:
    ids: set[str] = set()
    for key in ("predictions", "audit", "prices"):
        df = state.get(key)
        if isinstance(df, pd.DataFrame) and "creator_id" in df.columns:
            ids.update(str(c) for c in df["creator_id"].dropna())
    return ids


def _extract_creator_id(message: str, known_ids: set[str]) -> str | None:
    lower = message.lower()
    # Prefer longest exact match among known creator IDs (works even for custom IDs)
    for cid in sorted(known_ids, key=len, reverse=True):
        if re.search(rf"(?<![a-z0-9_]){re.escape(cid.lower())}(?![a-z0-9_])", lower):
            return cid
    # Fallback to creator_XXX token so unknown IDs like creator_999 can be reported clearly
    m = _CREATOR_ID_PATTERN.search(message)
    if m:
        return m.group(1).lower()
    return None


def _available_topics(state: dict[str, Any]) -> list[str]:
    if state.get("available_topics"):
        return list(state["available_topics"])
    topics: set[str] = set()
    for key in ("predictions", "trends"):
        df = state.get(key)
        if isinstance(df, pd.DataFrame) and "topic" in df.columns:
            topics.update(str(t).strip().lower() for t in df["topic"].dropna() if str(t).strip())
    return sorted(topics)


def _original_audit_row(state: dict[str, Any], creator_id: str) -> dict[str, str] | None:
    audit_df = state.get("audit")
    if not isinstance(audit_df, pd.DataFrame) or "creator_id" not in audit_df.columns:
        return None
    matches = audit_df[audit_df["creator_id"].astype(str) == creator_id]
    if matches.empty:
        return None
    row = matches.iloc[0]
    return {
        "status": str(row["status"]).strip().lower(),
        "reasons": "" if pd.isna(row["reasons"]) else str(row["reasons"]).strip(),
        "brand_tags": "" if pd.isna(row["brand_tags"]) else str(row["brand_tags"]).strip(),
    }


def _working_audit(state: dict[str, Any]) -> pd.DataFrame:
    """Apply manager exclusions and confirmed overrides to a fresh copy of audit."""
    audit_df = state["audit"].copy()
    excluded: set[str] = state.get("excluded_creators", set())
    allowed_excluded: set[str] = state.get("allowed_excluded_creators", set())

    for cid in allowed_excluded:
        mask = audit_df["creator_id"].astype(str) == cid
        if mask.any():
            orig_reason = audit_df.loc[mask, "reasons"].iloc[0]
            orig_text = "" if pd.isna(orig_reason) else str(orig_reason).strip()
            audit_df.loc[mask, "status"] = "check"
            audit_df.loc[mask, "reasons"] = (
                f"Manager override after warning — original audit note: {orig_text}"
                if orig_text
                else "Manager override after warning (capped at 1 post and 10% of budget)."
            )

    for cid in excluded:
        mask = audit_df["creator_id"].astype(str) == cid
        if mask.any():
            audit_df.loc[mask, "status"] = "exclude"
            audit_df.loc[mask, "reasons"] = "Excluded by manager request."

    return audit_df


def _rerun_plan(state: dict[str, Any]) -> dict[str, Any]:
    kwargs = dict(state.get("planner_kwargs", {}))
    if "risk_penalty" in state:
        kwargs["risk_penalty"] = state["risk_penalty"]
    if "wide_range_max_share" in state:
        kwargs["wide_range_max_share"] = state["wide_range_max_share"]
    if "wide_range_max_posts" in state:
        kwargs["wide_range_max_posts"] = state["wide_range_max_posts"]

    return make_plan(
        budget=state["budget"],
        goal=state["goal"],
        predictions=state["predictions"],
        trends=state["trends"],
        audit=_working_audit(state),
        prices=state["prices"],
        **kwargs,
    )


def _diff_plans(prev_plan: dict[str, Any], new_plan: dict[str, Any]) -> dict[str, Any]:
    prev_items = {i["creator_id"]: i for i in prev_plan.get("items", [])}
    new_items = {i["creator_id"]: i for i in new_plan.get("items", [])}
    new_left_out = {e["creator_id"]: e["reason"] for e in new_plan.get("left_out", [])}

    added: list[dict[str, Any]] = []
    removed: list[dict[str, Any]] = []
    modified: list[dict[str, Any]] = []

    for cid in sorted(set(new_items) - set(prev_items)):
        item = new_items[cid]
        added.append({"creator_id": cid, "posts": item["posts"], "spend": item["spend"]})

    for cid in sorted(set(prev_items) - set(new_items)):
        item = prev_items[cid]
        removed.append(
            {
                "creator_id": cid,
                "previous_posts": item["posts"],
                "previous_spend": item["spend"],
                "reason": new_left_out.get(cid, "No longer selected in the updated plan."),
            }
        )

    for cid in sorted(set(prev_items) & set(new_items)):
        old_i = prev_items[cid]
        new_i = new_items[cid]
        if old_i["posts"] != new_i["posts"] or old_i["spend"] != new_i["spend"]:
            modified.append(
                {
                    "creator_id": cid,
                    "before_posts": old_i["posts"],
                    "after_posts": new_i["posts"],
                    "before_spend": old_i["spend"],
                    "after_spend": new_i["spend"],
                }
            )

    spend_before = prev_plan.get("total_spend", 0)
    spend_after = new_plan.get("total_spend", 0)
    range_before = prev_plan.get("total_range", {})
    range_after = new_plan.get("total_range", {})
    unchanged = not added and not removed and not modified

    summary: list[str] = []
    for entry in added:
        summary.append(
            f"Added {entry['creator_id']} ({entry['posts']} post(s), {_format_inr(entry['spend'])})."
        )
    for entry in removed:
        summary.append(
            f"Removed {entry['creator_id']} (was {entry['previous_posts']} post(s), "
            f"{_format_inr(entry['previous_spend'])}) — {entry['reason']}"
        )
    for entry in modified:
        summary.append(
            f"Changed {entry['creator_id']} from {entry['before_posts']} post(s) "
            f"({_format_inr(entry['before_spend'])}) to {entry['after_posts']} post(s) "
            f"({_format_inr(entry['after_spend'])})."
        )

    if spend_before != spend_after:
        summary.append(
            f"Total spend changed from {_format_inr(spend_before)} to {_format_inr(spend_after)}."
        )

    return {
        "unchanged": unchanged,
        "added": added,
        "removed": removed,
        "modified": modified,
        "total_spend_before": spend_before,
        "total_spend_after": spend_after,
        "total_range_before": range_before,
        "total_range_after": range_after,
        "summary": summary,
    }


def _parse_intent_deterministic(
    message: str,
    state: dict[str, Any],
) -> dict[str, Any] | None:
    text = message.strip()
    lower = text.lower()
    known_ids = _known_creator_ids(state)
    creator_id = _extract_creator_id(text, known_ids)

    # 1. Approve
    if re.search(r"\b(?:approve|lock\s+(?:it|this)\s+in|finali[sz]e)\b", lower):
        if not re.search(r"\b(?:don'?t|do\s+not|not)\s+approve\b", lower):
            return {"action": "approve"}

    # 2. Why not <creator>
    if re.search(r"\bwhy\s+(?:not|wasn'?t|isn'?t|did\s+you\s+skip|skip|exclude|leave\s+out)\b", lower):
        return {"action": "why_not", "creator_id": creator_id}

    # 3. Exclude / remove / drop creator
    if creator_id and re.search(
        r"\b(?:exclude|remove|drop|skip|don'?t\s+(?:book|use|include)|no\s+thanks)\b",
        lower,
    ):
        return {"action": "exclude_creator", "creator_id": creator_id}

    # 4. Include / add back / book creator
    if creator_id and re.search(
        r"\b(?:include|add\s+back|add|put\s+back|book|restore|bring\s+back)\b",
        lower,
    ):
        return {"action": "include_creator", "creator_id": creator_id}

    # 5. Cut / raise / set budget
    budget_val = parse_inr_budget(text)
    if budget_val is not None and re.search(
        r"\b(?:budget|cut|reduce|lower|increase|raise|set|change|make\s+it|spend)\b",
        lower,
    ):
        return {"action": "set_budget", "budget": budget_val}

    # 6. Change topic
    topic_match = re.search(
        r"\b(?:change|switch|set|update|focus(?:\s+on)?)\s+(?:the\s+)?topics?\s*(?:to|on)?\s+([a-z0-9_,\s&/-]+)",
        lower,
    )
    if topic_match:
        raw_topics = re.split(r"[,&]|\band\b", topic_match.group(1))
        topics = [
            re.sub(r"[^a-z0-9]+", "_", t.strip().lower()).strip("_")
            for t in raw_topics
            if t.strip()
        ]
        topics = [t for t in topics if t]
        if topics:
            return {"action": "change_topic", "topics": topics}

    # 7. Change audience
    aud_match = re.search(
        r"\b(?:change|switch|set|update)\s+(?:the\s+)?audience\s*(?:to)?\s+([a-z0-9\s,&/-]+)",
        lower,
    )
    if not aud_match:
        aud_match = re.search(r"\btarget(?:ing)?\s+(?:only\s+)?([a-z][a-z\s]{2,40})$", lower)
    if aud_match:
        audience = aud_match.group(1).strip(" .,!?")
        if audience:
            return {"action": "change_audience", "audience": audience}

    # 8. Prefer safer / bolder / balanced
    if re.search(r"\b(?:safer|safe|less\s+risky?|conservative|lower\s+risk|cautious)\b", lower):
        return {"action": "set_risk_mode", "risk_mode": "safer"}
    if re.search(r"\b(?:bolder|bold|more\s+risky?|aggressive|higher\s+upside|take\s+more\s+risk)\b", lower):
        return {"action": "set_risk_mode", "risk_mode": "bolder"}
    if re.search(r"\b(?:balanced|normal\s+risk|default\s+risk|reset\s+risk)\b", lower):
        return {"action": "set_risk_mode", "risk_mode": "balanced"}

    return None


def _parse_intent_with_llm(
    message: str,
    state: dict[str, Any],
) -> tuple[dict[str, Any] | None, bool, str | None]:
    """Optional LLM fallback for unusual phrasings (including Hinglish).

    Strictly disallows ``approve`` and ``confirm`` actions.
    """
    known_ids = sorted(_known_creator_ids(state))
    topics = _available_topics(state)
    prompt = (
        "Classify a brand manager's follow-up message (which may be in English or Hinglish) "
        "into ONE JSON object with no markdown fences and no extra commentary.\n"
        "Allowed 'action' values: why_not, set_budget, exclude_creator, include_creator, "
        "change_topic, change_audience, set_risk_mode, unknown.\n"
        "NEVER return 'approve' or 'confirm'. NEVER invent numbers or budgets.\n"
        "Include keys: action, creator_id (or null), budget (int INR or null), "
        "topics (list of strings), audience (string or null), risk_mode ('safer'|'balanced'|'bolder'|null).\n"
        f"Known creator IDs: {', '.join(known_ids)}\n"
        f"Available topics: {', '.join(topics)}\n"
        f"Message: {message.strip()}\n"
    )
    try:
        raw = call_llm(prompt)
        data = json.loads(_strip_json_fences(raw))
    except Exception as exc:
        return None, False, f"LLM follow-up parser unavailable ({type(exc).__name__})."

    if not isinstance(data, dict):
        return None, False, "LLM follow-up parser returned non-object JSON."

    action = str(data.get("action") or "").strip().lower()
    # Hard safety guardrail: LLM may NEVER approve or confirm an override
    if action not in ALLOWED_LLM_FALLBACK_ACTIONS:
        return None, True, None

    if action == "set_budget":
        parsed_budget = parse_inr_budget(message)
        if parsed_budget is None:
            return None, True, "Could not find a stated INR budget in the message."
        return {"action": "set_budget", "budget": parsed_budget}, True, None

    if action in {"why_not", "exclude_creator", "include_creator"}:
        cid = data.get("creator_id")
        if cid:
            cid = str(cid).strip().lower()
        return {"action": action, "creator_id": cid or _extract_creator_id(message, set(known_ids))}, True, None

    if action == "change_topic":
        raw_topics = data.get("topics") or []
        if not isinstance(raw_topics, list) or not raw_topics:
            return None, True, None
        clean = [re.sub(r"[^a-z0-9]+", "_", str(t).strip().lower()).strip("_") for t in raw_topics]
        clean = [t for t in clean if t]
        return ({"action": "change_topic", "topics": clean} if clean else None), True, None

    if action == "change_audience":
        aud = str(data.get("audience") or "").strip()
        return ({"action": "change_audience", "audience": aud} if aud else None), True, None

    if action == "set_risk_mode":
        mode = str(data.get("risk_mode") or "").strip().lower()
        if mode not in RISK_MODES:
            return None, True, None
        return {"action": "set_risk_mode", "risk_mode": mode}, True, None

    return None, True, None


def _why_not_reply(creator_id: str | None, state: dict[str, Any]) -> tuple[str, str | None]:
    if not creator_id:
        return "Please name which creator ID you want me to check (for example, creator_003).", None

    plan = state.get("plan") or {}
    for item in plan.get("items", []):
        if item["creator_id"] == creator_id:
            return (
                f"{creator_id} is already in the plan: {item['posts']} post(s), "
                f"spend {_format_inr(item['spend'])}, expected {item['expected']:,} views "
                f"(range {item['low']:,}-{item['high']:,}). {item['reason']}",
                None,
            )

    for entry in plan.get("left_out", []):
        if entry["creator_id"] == creator_id:
            return f"{creator_id} was left out: {entry['reason']}", None

    if creator_id in _known_creator_ids(state):
        return f"{creator_id} exists in the data but does not appear in the current plan yet.", None

    return f"Unknown creator ID '{creator_id}'. I could not find this creator in the data or plan.", None


def _result(
    *,
    reply: str,
    action: str,
    state: dict[str, Any],
    changes: dict[str, Any] | None = None,
    warning: str | None = None,
    used_llm: bool = False,
) -> dict[str, Any]:
    return {
        "reply": reply,
        "action": action,
        "state": state,
        "plan": state.get("plan"),
        "changes": changes,
        "warning": warning,
        "used_llm": used_llm,
    }


def _describe_rerun(
    lead: str,
    changes: dict[str, Any],
    unchanged_reason: str,
) -> str:
    if changes["unchanged"]:
        return f"{lead} Nothing changed in the plan: {unchanged_reason}"
    lines = [lead, "What changed:"]
    lines.extend(f"- {line}" for line in changes["summary"])
    return "\n".join(lines)


def handle_message(message: str, state: dict[str, Any]) -> dict[str, Any]:
    """Process a manager follow-up message and return updated state and plan.

    Every plan modification updates structured state and reruns ``make_plan()``.
    """
    if not isinstance(message, str) or not message.strip():
        raise ValueError("message must be a non-empty string.")

    new_state = _clone_state(state)
    prev_plan = new_state.get("plan") or _rerun_plan(new_state)
    new_state["plan"] = prev_plan

    pending = new_state.get("pending_confirmation")

    # Confirmation ONLY counts immediately after an audit-exclude warning.
    if pending and pending.get("action") == "confirm_include_excluded":
        pending_cid = pending["creator_id"]
        if _CONFIRM_PATTERN.search(message):
            if new_state["approved"]:
                new_state["pending_confirmation"] = None
                msg = (
                    "This plan is already approved and frozen. Start a new session or "
                    "unapprove it before changing creators."
                )
                return _result(reply=msg, action="blocked_approved", state=new_state, warning=msg)

            new_state["pending_confirmation"] = None
            new_state["excluded_creators"].discard(pending_cid)
            new_state["allowed_excluded_creators"].add(pending_cid)
            new_plan = _rerun_plan(new_state)
            new_state["plan"] = new_plan
            changes = _diff_plans(prev_plan, new_plan)

            booked = next((i for i in new_plan["items"] if i["creator_id"] == pending_cid), None)
            warning = (
                f"Override confirmed for {pending_cid}: status moved from 'exclude' to 'check' "
                f"(still capped at 1 post and 10% of budget). Original audit note: "
                f"{pending.get('reason') or 'worth checking'}."
            )
            if booked is None:
                left_out_entry = next(
                    (e for e in new_plan["left_out"] if e["creator_id"] == pending_cid), None
                )
                exact_reason = (
                    left_out_entry["reason"]
                    if left_out_entry
                    else "did not meet budget or campaign constraints."
                )
                lead = (
                    f"{pending_cid} was overridden from 'exclude' to 'check' (1 post / 10% cap), "
                    f"but is still not booked: {exact_reason}"
                )
                reply = _describe_rerun(lead, changes, f"{pending_cid} could not be booked ({exact_reason}).")
            else:
                lead = (
                    f"Added {pending_cid} back under a 'check' cap: {booked['posts']} post, "
                    f"spend {_format_inr(booked['spend'])}."
                )
                reply = _describe_rerun(lead, changes, "no other bookings shifted.")

            return _result(
                reply=reply,
                action="include_creator",
                state=new_state,
                changes=changes,
                warning=warning,
            )
        # Any non-confirm message clears pending_confirmation so a later 'confirm' cannot misfire.
        new_state["pending_confirmation"] = None

    # Parse intent deterministically first; fall back to LLM only for unrecognized phrasings.
    intent = _parse_intent_deterministic(message, new_state)
    used_llm = False
    llm_warning: str | None = None
    if intent is None:
        intent, used_llm, llm_warning = _parse_intent_with_llm(message, new_state)

    if intent is None:
        hint = (
            "I didn't understand that follow-up. Try asking 'why not creator_003?', "
            "'cut the budget to 6,00,000', 'exclude creator_001', 'include creator_003', "
            "'change topic to fitness', 'change audience to working professionals', "
            "'prefer safer', 'prefer bolder', or 'approve'."
        )
        return _result(
            reply=hint,
            action="unknown",
            state=new_state,
            warning=llm_warning,
            used_llm=used_llm,
        )

    action = intent["action"]

    # Read-only question works even after approval
    if action == "why_not":
        reply, warn = _why_not_reply(intent.get("creator_id"), new_state)
        return _result(
            reply=reply,
            action="why_not",
            state=new_state,
            warning=warn,
            used_llm=used_llm,
        )

    # Approve freezes the current plan
    if action == "approve":
        if new_state["approved"]:
            return _result(
                reply="This plan is already approved and frozen.",
                action="approve",
                state=new_state,
                used_llm=used_llm,
            )
        new_state["approved"] = True
        new_state["approved_plan"] = copy.deepcopy(prev_plan)
        return _result(
            reply=(
                f"Plan approved and frozen (spend {_format_inr(prev_plan['total_spend'])} "
                f"out of {_format_inr(prev_plan['budget'])}). No further changes will be applied "
                "unless you unfreeze it."
            ),
            action="approve",
            state=new_state,
            used_llm=used_llm,
        )

    # Block edits on an approved/frozen plan
    if new_state["approved"]:
        msg = (
            "This plan is approved and frozen, so I did not make that change. "
            "Create a new draft if you want to explore a revised plan."
        )
        return _result(
            reply=msg,
            action="blocked_approved",
            state=new_state,
            warning=msg,
            used_llm=used_llm,
        )

    # Mutating actions — every one updates state and reruns make_plan()
    if action == "set_budget":
        old_budget = new_state["budget"]
        new_budget = int(intent["budget"])
        new_state["budget"] = new_budget
        new_plan = _rerun_plan(new_state)
        new_state["plan"] = new_plan
        changes = _diff_plans(prev_plan, new_plan)
        lead = f"Updated budget from {_format_inr(old_budget)} to {_format_inr(new_budget)} and reran the planner."
        unchanged_why = (
            f"the same creators and post counts remained optimal within {_format_inr(new_budget)} "
            f"and the per-creator caps."
        )
        return _result(
            reply=_describe_rerun(lead, changes, unchanged_why),
            action="set_budget",
            state=new_state,
            changes=changes,
            used_llm=used_llm,
        )

    if action == "exclude_creator":
        cid = intent.get("creator_id")
        if not cid or cid not in _known_creator_ids(new_state):
            return _result(
                reply=f"Unknown creator ID '{cid}'. No changes made.",
                action="unknown",
                state=new_state,
                used_llm=used_llm,
            )
        new_state["excluded_creators"].add(cid)
        new_state["allowed_excluded_creators"].discard(cid)
        new_plan = _rerun_plan(new_state)
        new_state["plan"] = new_plan
        changes = _diff_plans(prev_plan, new_plan)
        lead = f"Excluded {cid} and reran the planner."
        unchanged_why = f"{cid} was not booked in the previous plan."
        return _result(
            reply=_describe_rerun(lead, changes, unchanged_why),
            action="exclude_creator",
            state=new_state,
            changes=changes,
            used_llm=used_llm,
        )

    if action == "include_creator":
        cid = intent.get("creator_id")
        if not cid or cid not in _known_creator_ids(new_state):
            return _result(
                reply=f"Unknown creator ID '{cid}'. No changes made.",
                action="unknown",
                state=new_state,
                used_llm=used_llm,
            )

        orig_audit = _original_audit_row(new_state, cid)
        is_audit_excluded = orig_audit is not None and orig_audit["status"] == "exclude"
        if is_audit_excluded and cid not in new_state["allowed_excluded_creators"]:
            audit_reason = orig_audit["reasons"] or "worth checking"
            warning = (
                f"WARNING: {cid} was marked 'exclude' by the Campaign Auditor "
                f"({audit_reason}). Adding them back overrides that safety flag "
                "(they will still be capped at 1 post and 10% of budget). "
                f"Reply 'confirm' right now if you still want to include {cid}."
            )
            new_state["pending_confirmation"] = {
                "action": "confirm_include_excluded",
                "creator_id": cid,
                "reason": audit_reason,
            }
            return _result(
                reply=warning,
                action="include_creator_warning",
                state=new_state,
                changes=None,
                warning=warning,
                used_llm=used_llm,
            )

        new_state["excluded_creators"].discard(cid)
        new_plan = _rerun_plan(new_state)
        new_state["plan"] = new_plan
        changes = _diff_plans(prev_plan, new_plan)
        left_out_entry = next((e for e in new_plan["left_out"] if e["creator_id"] == cid), None)
        if left_out_entry:
            lead = f"Allowed {cid} back in consideration and reran the planner, but it is still not booked: {left_out_entry['reason']}"
            unchanged_why = f"{cid} still could not be booked ({left_out_entry['reason']})."
        else:
            lead = f"Included {cid} and reran the planner."
            unchanged_why = f"{cid} was already booked with the same posts and spend."
        return _result(
            reply=_describe_rerun(lead, changes, unchanged_why),
            action="include_creator",
            state=new_state,
            changes=changes,
            used_llm=used_llm,
        )

    if action == "change_topic":
        topics = intent["topics"]
        assumptions: list[str] = []
        expanded = _expand_related_topics(
            topics, " ".join(topics), _available_topics(new_state), assumptions
        )
        new_state["goal"]["topics"] = expanded
        # Clear creator_types derived from the old topic so stale tags don't keep old creators booked
        if "creator_types" in new_state["goal"]:
            new_state["goal"]["creator_types"] = []
        if "brand_tags" in new_state["goal"]:
            new_state["goal"]["brand_tags"] = []
        new_plan = _rerun_plan(new_state)
        new_state["plan"] = new_plan
        changes = _diff_plans(prev_plan, new_plan)
        lead = f"Updated topic focus to {', '.join(expanded)} and reran the planner."
        if assumptions:
            lead += f" ({' '.join(assumptions)})"
        unchanged_why = "the same creators remained the best fit for the updated topic list."
        return _result(
            reply=_describe_rerun(lead, changes, unchanged_why),
            action="change_topic",
            state=new_state,
            changes=changes,
            used_llm=used_llm,
        )

    if action == "change_audience":
        audience = intent["audience"]
        new_state["goal"]["audience"] = audience
        new_plan = _rerun_plan(new_state)
        new_state["plan"] = new_plan
        changes = _diff_plans(prev_plan, new_plan)
        lead = f"Updated target audience to '{audience}' and reran the planner."
        unchanged_why = (
            f"the available creator tags and budgets produced the same optimal bookings "
            f"for audience '{audience}'."
        )
        return _result(
            reply=_describe_rerun(lead, changes, unchanged_why),
            action="change_audience",
            state=new_state,
            changes=changes,
            used_llm=used_llm,
        )

    if action == "set_risk_mode":
        mode = intent["risk_mode"]
        settings = RISK_MODES[mode]
        new_state["risk_mode"] = mode
        new_state["risk_penalty"] = settings["risk_penalty"]
        new_state["wide_range_max_share"] = settings["wide_range_max_share"]
        new_state["wide_range_max_posts"] = settings["wide_range_max_posts"]
        new_plan = _rerun_plan(new_state)
        new_state["plan"] = new_plan
        changes = _diff_plans(prev_plan, new_plan)
        if mode == "bolder":
            share_pct = int(round(settings["wide_range_max_share"] * 100))
            lead = (
                "Switched to a bolder approach and reran the planner. "
                f"The wide-range limit is lifted, so creators with wide predicted ranges "
                f"can get up to {settings['wide_range_max_posts']} post(s) and {share_pct}% "
                "of the budget, and uncertain ranges carry less penalty."
            )
        elif mode == "safer":
            share_pct = int(round(settings["wide_range_max_share"] * 100))
            lead = (
                "Switched to a safer approach and reran the planner. "
                f"Uncertain ranges carry a heavier penalty, and creators with wide predicted "
                f"ranges are limited to {settings['wide_range_max_posts']} post and {share_pct}% "
                "of the budget."
            )
        else:
            share_pct = int(round(settings["wide_range_max_share"] * 100))
            lead = (
                "Switched back to a balanced approach and reran the planner. "
                f"Creators with wide predicted ranges are limited to "
                f"{settings['wide_range_max_posts']} post and {share_pct}% of the budget."
            )
        unchanged_why = (
            f"the current creator mix was still optimal under the {mode} approach."
        )
        return _result(
            reply=_describe_rerun(lead, changes, unchanged_why),
            action="set_risk_mode",
            state=new_state,
            changes=changes,
            used_llm=used_llm,
        )

    return _result(
        reply="No matching action was found; plan left unchanged.",
        action="unknown",
        state=new_state,
        used_llm=used_llm,
    )

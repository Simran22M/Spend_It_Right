"""Goal understanding for Spend It Right via ``shared.llm.call_llm``.

All LLM calls go strictly through ``shared.llm.call_llm(prompt)`` so the
provider and model remain swappable from ``.env`` without changing this file.

Guardrails:
    - Never invent a campaign budget: any budget stated in the message is
      parsed deterministically with ``parse_inr_budget()`` and cross-checked.
      If the message contains no recognizable budget, ``budget`` stays ``None``
      (an LLM-invented budget is rejected) and one clarifying question is asked.
    - Never crash on API failure or malformed LLM output: fall back cleanly to
      deterministic extraction and surface a clear ``warning`` with
      ``used_llm=False``.
    - Related topics from ``available_topics`` are added explicitly (e.g., a
      sunscreen goal includes ``skincare``) and recorded in ``assumptions``.
    - If ``result_wanted`` is not views, an assumption states explicitly that
      the plan is currently optimised for predicted views only.
"""

from __future__ import annotations

import json
import re
from typing import Any

from shared.llm import call_llm

REQUIRED_GOAL_KEYS = {
    "budget",
    "topics",
    "audience",
    "creator_types",
    "avoid",
    "result_wanted",
    "assumptions",
    "question",
}

DEFAULT_RESULT_WANTED = "views"

# Editable map of closely related topic links used to expand available_topics.
RELATED_TOPICS: dict[str, tuple[str, ...]] = {
    "sunscreen": ("skincare", "spf", "beauty"),
    "spf": ("sunscreen", "skincare"),
    "skincare": ("sunscreen", "beauty"),
    "serum": ("skincare",),
    "moisturizer": ("skincare",),
    "cleanser": ("skincare",),
    "college": ("college_lifestyle", "student_lifestyle"),
    "student": ("college_lifestyle", "student_lifestyle"),
    "students": ("college_lifestyle", "student_lifestyle"),
    "hostel": ("college_lifestyle",),
    "beauty": ("skincare", "makeup"),
    "makeup": ("beauty", "skincare"),
    "haircare": ("beauty",),
    "shampoo": ("haircare",),
    "gym": ("fitness",),
    "workout": ("fitness",),
    "protein": ("fitness",),
}

_NON_BUDGET_UNITS = r"(?!\s*(?:followers?|subscribers?|views?|likes?|comments?|posts?|reels?|videos?|days?|weeks?|months?|years?|hours?|mins?|minutes?|%|percent|spf|ml|g|gm|grams?|kg|liters?|litres?)\b)"


def _normalize_slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.strip().lower()).strip("_")


def _normalize_str_list(raw: Any, *, slugify: bool = False) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, str):
        items = [p.strip() for p in re.split(r"[;,]", raw) if p.strip()]
    elif isinstance(raw, list):
        items = [str(p).strip() for p in raw if str(p).strip()]
    else:
        raise ValueError(f"Expected a list of strings, got {type(raw).__name__}.")

    result: list[str] = []
    seen: set[str] = set()
    for item in items:
        cleaned = _normalize_slug(item) if slugify else item
        key = cleaned.lower()
        if cleaned and key not in seen:
            seen.add(key)
            result.append(cleaned)
    return result


def _keep_first_question(question: Any) -> str | None:
    if question is None:
        return None
    text = str(question).strip()
    if not text or text.lower() in {"none", "null", "n/a"}:
        return None
    if "?" in text:
        first = text.split("?", 1)[0].strip() + "?"
        # If there are multiple sentences before '?', keep just the question sentence
        parts = re.split(r"(?<=[.!])\s+", first)
        return parts[-1].strip()
    return text


def parse_inr_budget(text: str) -> int | None:
    """Deterministically parse an INR campaign budget from plain text.

    Supports formats such as ``10 lakh``, ``7.5 lac``, ``10L``, ``1.2 cr``,
    ``₹10,00,000``, ``Rs. 6,00,000``, ``INR 1,000,000``, ``75k``,
    ``50 thousand``, and plain numbers immediately following budget keywords.

    Avoids misreading unrelated quantities like ``SPF 50`` or ``10k followers``.
    Returns ``None`` if no budget is found.
    """
    if not isinstance(text, str) or not text.strip():
        return None

    # 1. Crore / cr (optional currency prefix)
    m = re.search(
        r"(?:(?:₹|rs\.?|inr)\s*)?(?<![a-z0-9.])(\d+(?:\.\d+)?)\s*(?:crores?|cr)\b"
        + _NON_BUDGET_UNITS,
        text,
        flags=re.IGNORECASE,
    )
    if m:
        return int(round(float(m.group(1)) * 10_000_000))

    # 2. Lakh / lac / L (optional currency prefix)
    m = re.search(
        r"(?:(?:₹|rs\.?|inr)\s*)?(?<![a-z0-9.])(\d+(?:\.\d+)?)\s*(?:lakhs?|lacs?|l(?![a-zA-Z0-9]))"
        + _NON_BUDGET_UNITS,
        text,
        flags=re.IGNORECASE,
    )
    if m:
        # Guard against lowercase standalone 'l' used for liters like "2l bottle"
        token = m.group(0)
        if re.search(r"(?:lakhs?|lacs?)", token, re.IGNORECASE) or re.search(r"\d\s*L\b", token):
            return int(round(float(m.group(1)) * 100_000))
        if re.search(r"(?:₹|rs\.?|inr)", token, re.IGNORECASE):
            return int(round(float(m.group(1)) * 100_000))

    # 3. Currency symbol/prefix + numeric amount (with optional k/thousand)
    m = re.search(
        r"(?:₹|rs\.?|inr)\s*(\d[\d,]*(?:\.\d+)?)\s*(k|thousand)?" + _NON_BUDGET_UNITS,
        text,
        flags=re.IGNORECASE,
    )
    if m:
        num = float(m.group(1).replace(",", ""))
        mult = 1_000 if m.group(2) else 1
        val = int(round(num * mult))
        if val > 0:
            return val

    # 4. k / thousand without currency prefix (reject "10k followers", "100k views", etc.)
    m = re.search(
        r"(?<![a-z0-9.])(\d+(?:\.\d+)?)\s*(?:k|thousand)\b" + _NON_BUDGET_UNITS,
        text,
        flags=re.IGNORECASE,
    )
    if m:
        return int(round(float(m.group(1)) * 1_000))

    # 5. Comma-formatted number (Indian or Western grouping, e.g. 6,00,000 or 1,000,000)
    m = re.search(
        r"(?<![\d,.])(\d{1,3}(?:,\d{2,3})+)(?![\d,.])" + _NON_BUDGET_UNITS,
        text,
        flags=re.IGNORECASE,
    )
    if m:
        val = int(m.group(1).replace(",", ""))
        if val >= 1_000:
            return val

    # 6. Plain integer near explicit budget keywords
    m = re.search(
        r"\b(?:budget|have|spend|spending|with|around|about)\s+(?:is|of|up\s+to)?\s*(\d{4,})\b"
        + _NON_BUDGET_UNITS,
        text,
        flags=re.IGNORECASE,
    )
    if m:
        return int(m.group(1))

    return None


def _strip_json_fences(raw: str) -> str:
    text = raw.strip()
    fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        return fence.group(1).strip()
    return text


def _expand_related_topics(
    topics: list[str],
    message: str,
    available_topics: list[str] | None,
    assumptions: list[str],
) -> list[str]:
    """Add closely related topics from ``available_topics`` and record assumptions."""
    if not available_topics:
        return topics

    avail_map = {_normalize_slug(t): _normalize_slug(t) for t in available_topics if str(t).strip()}
    avail_set = set(avail_map.keys())
    expanded = list(topics)
    seen = set(expanded)

    # Seed concepts come from already-picked topics and tokens in the user message
    msg_tokens = {tok for tok in re.split(r"[^a-z0-9]+", message.lower()) if tok}
    seeds = list(topics) + [tok for tok in sorted(msg_tokens) if tok in RELATED_TOPICS]

    for seed in seeds:
        for related in RELATED_TOPICS.get(seed, ()):
            rel_slug = _normalize_slug(related)
            if rel_slug in avail_set and rel_slug not in seen:
                expanded.append(rel_slug)
                seen.add(rel_slug)
                note = (
                    f"Included related topic '{rel_slug}' from available topics "
                    f"based on '{seed}'."
                )
                if note not in assumptions:
                    assumptions.append(note)

    return expanded


def _extract_number_tokens(text: str) -> set[str]:
    """Extract canonical numeric strings from text (commas stripped)."""
    tokens: set[str] = set()
    for match in re.findall(r"\d+(?:,\d+)*(?:\.\d+)?", text):
        cleaned = match.replace(",", "")
        if "." in cleaned:
            cleaned = cleaned.rstrip("0").rstrip(".")
        cleaned = cleaned.lstrip("0") or "0"
        tokens.add(cleaned)
    return tokens


def _allowed_numbers_from_message(message: str, parsed_budget: int | None) -> set[str]:
    allowed = _extract_number_tokens(message)
    if parsed_budget is not None:
        allowed.add(str(parsed_budget))
    return allowed


def _has_invented_number(text: str, allowed_numbers: set[str]) -> bool:
    return any(num not in allowed_numbers for num in _extract_number_tokens(text))


def _has_invented_number(text: str, allowed_numbers: set[str]) -> bool:
    return any(num not in allowed_numbers for num in _extract_number_tokens(text))


def _canonicalize_number(token: str) -> str:
    cleaned = token.replace(",", "")
    if "." in cleaned:
        cleaned = cleaned.rstrip("0").rstrip(".")
    return cleaned.lstrip("0") or "0"


def collect_allowed_numbers(
    plan: dict[str, Any],
    message: str = "",
) -> set[str]:
    """Collect every canonical number present in ``plan`` or ``message``."""
    allowed: set[str] = set()

    def _walk(node: Any) -> None:
        if node is None or isinstance(node, bool):
            return
        if isinstance(node, (int, float)):
            allowed.add(_canonicalize_number(str(node)))
        elif isinstance(node, str):
            allowed.update(_extract_number_tokens(node))
        elif isinstance(node, list):
            for entry in node:
                _walk(entry)
        elif isinstance(node, dict):
            for value in node.values():
                _walk(value)

    _walk(plan)
    if message:
        allowed.update(_extract_number_tokens(message))
        parsed_budget = parse_inr_budget(message)
        if parsed_budget is not None:
            allowed.add(str(parsed_budget))
    return allowed


def find_ungrounded_numbers(text: str, allowed_numbers: set[str]) -> list[str]:
    """Return raw number tokens in ``text`` not present in ``allowed_numbers``."""
    ungrounded: list[str] = []
    seen: set[str] = set()
    for raw in re.findall(r"\d+(?:,\d+)*(?:\.\d+)?", text):
        canon = _canonicalize_number(raw)
        if canon not in allowed_numbers and canon not in seen:
            seen.add(canon)
            ungrounded.append(raw)
    return ungrounded


_JARGON_TERMS = ("monte carlo", "split-normal", "split normal", "percentile", "pulp", "optimizer")


def _clean_plain_line(text: str) -> str:
    """Shorten a plan note by keeping its first sentence if jargon-free."""
    first = text.strip().split(". ", 1)[0].rstrip(".")
    return f"{first}." if first else ""


def _pick_main_risk(plan: dict[str, Any]) -> str:
    """Pick the most informative plain-language risk without technical jargon."""
    candidates = plan.get("could_be_wrong_if", [])
    for entry in candidates:
        lower = str(entry).lower()
        if any(term in lower for term in _JARGON_TERMS):
            continue
        if "simulated" in lower and "price" in lower:
            continue
        if "optimistic estimate" in lower:
            continue
        return _clean_plain_line(str(entry))
    return "The total view range is an optimistic estimate; real results may fall below it."


def _deterministic_plan_summary(plan: dict[str, Any]) -> str:
    """Short plain-language summary (<= ~120 words) built strictly from ``plan.json``."""
    items = plan.get("items", [])
    budget = plan.get("budget")
    total_spend = plan.get("total_spend")
    total_range = plan.get("total_range", {})

    if not items:
        reason = plan.get("unbookable_reason") or (
            f"No creators could be booked under budget {budget}."
        )
        return (
            f"Spend {total_spend} of {budget}; no creators booked. "
            f"Optimistic estimate: {total_range.get('expected', 0)} views "
            f"(range {total_range.get('low', 0)} to {total_range.get('high', 0)}; "
            "real results may fall below it). "
            f"{_clean_plain_line(str(reason))} "
            "Prices are simulated."
        )

    booked_parts = [
        f"{item['creator_id']} ({item['posts']} post{'s' if item['posts'] != 1 else ''}, spend {item['spend']})"
        for item in items
    ]
    lines = [
        f"Spend {total_spend} of budget {budget}. "
        f"Optimistic estimate: {total_range.get('expected')} views "
        f"(range {total_range.get('low')} to {total_range.get('high')}; "
        "real results may fall below it). "
        f"Back: {', '.join(booked_parts)}."
    ]

    given_up = plan.get("given_up", [])
    if given_up:
        lines.append(f"Main trade-off: {_clean_plain_line(str(given_up[0]))}")

    main_risk = _pick_main_risk(plan)
    lines.append(f"Main risk: {main_risk}")
    lines.append("Note: all creator prices are simulated.")

    return " ".join(lines)


def explain_plan(
    plan: dict[str, Any],
    message: str = "",
) -> dict[str, Any]:
    """Rephrase ``plan.json`` facts in short, plain language via ``shared.llm.call_llm``.

    Targets at most ~120 words for a non-technical manager, avoids technical
    jargon, notes that prices are simulated, and rejects any LLM reply
    containing a number not present in ``plan`` or ``message``.
    """
    if not isinstance(plan, dict):
        raise TypeError("plan must be a dict.")

    allowed_numbers = collect_allowed_numbers(plan, message)
    plan_json = json.dumps(plan, indent=2)
    prompt = (
        "Write a SHORT, plain-language summary of this campaign plan for a non-technical brand manager.\n"
        "Use natural, direct prose — never echo these instructions (do not write phrases like 'warn that' "
        "or repeat words like 'Main thing given up: Gave up').\n"
        "STRICT RULES:\n"
        "- Maximum 120 words total (aim for 70-110 words).\n"
        "- Start immediately with total spend (and budget), expected total views with the low-high range, "
        "and a natural note such as: 'This is an optimistic estimate; real results may fall below it.'\n"
        "- Next, state who to back (creator ID, posts, spend).\n"
        "- Add one natural sentence for the main trade-off (e.g. 'Main trade-off: <creator> was left out because...') "
        "and one for the main risk.\n"
        "- Explicitly say that creator prices are simulated.\n"
        "- Do NOT use technical words such as Monte Carlo, split-normal, percentile, optimizer, PuLP, p10, p50, or p90.\n"
        "- Copy every number EXACTLY as it appears in plan.json. Do NOT convert numbers to lakh or crore, "
        "do NOT round, do NOT calculate totals/differences/percentages, and do NOT invent any numbers.\n"
        "- If items is empty, clearly state why nothing could be booked.\n"
        f"Plan JSON:\n{plan_json}\n"
    )
    if message.strip():
        prompt += f"Manager's message: {message.strip()}\n"

    try:
        reply = call_llm(prompt)
    except Exception as exc:
        return {
            "text": _deterministic_plan_summary(plan),
            "used_llm": False,
            "rejected_numbers": [],
            "warning": (
                f"LLM explanation unavailable ({type(exc).__name__}); "
                "used deterministic summary instead."
            ),
        }

    ungrounded = find_ungrounded_numbers(reply, allowed_numbers)
    if ungrounded:
        return {
            "text": _deterministic_plan_summary(plan),
            "used_llm": False,
            "rejected_numbers": ungrounded,
            "warning": (
                "Rejected LLM reply containing number(s) not in plan.json or "
                f"the manager's message: {', '.join(ungrounded)}; "
                "used deterministic summary instead."
            ),
        }

    return {
        "text": reply,
        "used_llm": True,
        "rejected_numbers": [],
        "warning": None,
    }


def _is_views_goal(result_wanted: str) -> bool:
    return "view" in result_wanted.lower()


def _finalize_goal(
    data: dict[str, Any],
    *,
    message: str,
    available_topics: list[str] | None,
    used_llm: bool,
    warning: str | None = None,
) -> dict[str, Any]:
    """Validate and enforce guardrails on either LLM or fallback goal output."""
    parsed_budget = parse_inr_budget(message)
    assumptions = _normalize_str_list(data.get("assumptions"))
    raw_question = _keep_first_question(data.get("question"))

    if used_llm:
        allowed_numbers = _allowed_numbers_from_message(message, parsed_budget)
        assumptions = [a for a in assumptions if not _has_invented_number(a, allowed_numbers)]
        if raw_question is not None and _has_invented_number(raw_question, allowed_numbers):
            raw_question = None

    raw_budget = data.get("budget")
    if parsed_budget is not None:
        budget: int | None = parsed_budget
    elif raw_budget is not None:
        # Never allow the LLM to invent a budget that was not in the user's message.
        budget = None
        note = "Ignored a budget figure that was not stated in the manager's message."
        if note not in assumptions:
            assumptions.append(note)
    else:
        budget = None

    topics = _normalize_str_list(data.get("topics"), slugify=True)
    topics = _expand_related_topics(topics, message, available_topics, assumptions)

    audience = str(data.get("audience") or "").strip()
    if not audience:
        audience = "general audience"
        note = "No specific audience was stated; assumed a general audience."
        if note not in assumptions:
            assumptions.append(note)

    creator_types = _normalize_str_list(data.get("creator_types"), slugify=True)
    avoid = _normalize_str_list(data.get("avoid"), slugify=True)

    result_wanted = str(data.get("result_wanted") or "").strip()
    if not result_wanted:
        result_wanted = DEFAULT_RESULT_WANTED
        note = "No target metric was specified; assumed goal is maximizing predicted views."
        if note not in assumptions:
            assumptions.append(note)

    if not _is_views_goal(result_wanted):
        note = (
            f"The plan is currently optimised for predicted views only, "
            f"not '{result_wanted}'."
        )
        if note not in assumptions:
            assumptions.append(note)

    question = raw_question
    if budget is None:
        assumptions_note = "No campaign budget was stated in the message."
        if assumptions_note not in assumptions:
            assumptions.append(assumptions_note)
        if question is None:
            question = "What is your total campaign budget in INR?"

    return {
        "budget": budget,
        "topics": topics,
        "audience": audience,
        "creator_types": creator_types,
        "avoid": avoid,
        "result_wanted": result_wanted,
        "assumptions": assumptions,
        "question": question,
        "used_llm": used_llm,
        "warning": warning,
    }


def _fallback_parse(
    message: str, available_topics: list[str] | None, warning: str
) -> dict[str, Any]:
    """Deterministic fallback when the LLM API fails or returns invalid output."""
    lower = message.lower()
    topics: list[str] = []
    seen: set[str] = set()

    # Match available topics mentioned directly in the message
    for raw_topic in available_topics or []:
        slug = _normalize_slug(raw_topic)
        phrase = slug.replace("_", " ")
        if slug and (slug in lower or phrase in lower) and slug not in seen:
            topics.append(slug)
            seen.add(slug)

    # Also match known seed keywords even if available_topics wasn't passed
    if not topics:
        for tok in re.split(r"[^a-z0-9]+", lower):
            if tok in RELATED_TOPICS and tok not in seen:
                topics.append(tok)
                seen.add(tok)

    audience = ""
    aud_match = re.search(
        r"\bfor\s+([a-z][a-z\s]{1,40}?)(?:\s+(?:and|with|to|in|on)\b|[.,;!?]|$)",
        lower,
    )
    if aud_match:
        audience = aud_match.group(1).strip()

    result_wanted = DEFAULT_RESULT_WANTED
    for kw in ("sales", "conversions", "installs", "signups", "engagement", "likes", "comments"):
        if re.search(rf"\b{kw}\b", lower):
            result_wanted = kw
            break

    raw = {
        "budget": parse_inr_budget(message),
        "topics": topics,
        "audience": audience,
        "creator_types": [],
        "avoid": [],
        "result_wanted": result_wanted,
        "assumptions": [
            "Parsed goal using simple keyword fallback because the LLM was unavailable or returned invalid output."
        ],
        "question": None,
    }
    return _finalize_goal(
        raw,
        message=message,
        available_topics=available_topics,
        used_llm=False,
        warning=warning,
    )


def _build_prompt(message: str, available_topics: list[str] | None) -> str:
    topics_line = (
        f"Available topics in our data: {', '.join(sorted({_normalize_slug(t) for t in available_topics}))}\n"
        if available_topics
        else "No fixed topic list provided.\n"
    )
    return (
        "You help a brand manager plan a creator campaign.\n"
        "Read the short campaign goal below and return ONLY valid JSON (no markdown fences, no extra text).\n"
        "Rules:\n"
        "- Return 'budget' as an integer in INR (e.g. 1000000 for 10 lakh), or null if no budget is given.\n"
        "- Do NOT invent a budget or any number not present in the goal. Use null if no budget is given.\n"
        "- Make sensible assumptions for missing details and list them in 'assumptions'.\n"
        "- Include closely related topics from the available topics list if relevant.\n"
        "- Ask at most ONE short question in 'question' ONLY if different answers would change the plan; otherwise use null.\n"
        "- Include exact keys: budget, topics, audience, creator_types, avoid, result_wanted, assumptions, question.\n"
        f"{topics_line}"
        f"Goal: {message.strip()}\n"
    )


def _validate_llm_payload(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("LLM output must be a JSON object.")

    missing = REQUIRED_GOAL_KEYS - set(payload.keys())
    if missing:
        raise ValueError(f"LLM output is missing required key(s): {sorted(missing)}")

    budget = payload["budget"]
    if budget is not None:
        if isinstance(budget, str):
            parsed_str_budget = parse_inr_budget(budget)
            if parsed_str_budget is None:
                raise ValueError("budget must be a number or null.")
            payload["budget"] = parsed_str_budget
        elif isinstance(budget, bool) or not isinstance(budget, (int, float)):
            raise ValueError("budget must be a number or null.")
        elif budget < 0:
            raise ValueError("budget must be non-negative.")

    for list_key in ("topics", "creator_types", "avoid", "assumptions"):
        if not isinstance(payload[list_key], list):
            raise ValueError(f"'{list_key}' must be a list.")

    return payload


def parse_goal(
    message: str,
    *,
    available_topics: list[str] | None = None,
) -> dict[str, Any]:
    """Turn a 1-2 sentence campaign goal into a validated structured dict.

    Uses ``shared.llm.call_llm()`` for language understanding, cross-checks all
    budget parsing deterministically, and falls back gracefully if the LLM call
    fails or returns invalid JSON.
    """
    if not isinstance(message, str) or not message.strip():
        raise ValueError("message must be a non-empty string.")

    prompt = _build_prompt(message, available_topics)
    try:
        raw_reply = call_llm(prompt)
        cleaned = _strip_json_fences(raw_reply)
        parsed = json.loads(cleaned)
        validated = _validate_llm_payload(parsed)
    except Exception as exc:
        warning = (
            f"LLM goal parsing unavailable ({type(exc).__name__}); "
            "used deterministic fallback instead."
        )
        return _fallback_parse(message, available_topics, warning=warning)

    return _finalize_goal(
        validated,
        message=message,
        available_topics=available_topics,
        used_llm=True,
        warning=None,
    )

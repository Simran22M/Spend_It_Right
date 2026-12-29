"""Editable keyword-to-topic rules for Spend It Right.

All rules map strictly to the 16 exact topic names aligned with
``RELATED_TOPICS`` in ``planner/llm.py``.

Note on ``shared/schema.md``:
    ``posts.csv`` defines ``topic`` as a non-null ``string`` (no ``null``
    marker). ``assign_primary_topic()`` returns ``None`` when text matches
    none of the 16 topics so ``data/clean.py`` can avoid inventing an
    unapproved label (e.g., drop unmatched rows when building ``posts.csv``,
    or explicitly assign a fallback label only if approved by the team).
"""

from __future__ import annotations

import re

ALLOWED_TOPICS: tuple[str, ...] = (
    "skincare",
    "sunscreen",
    "spf",
    "serum",
    "moisturizer",
    "cleanser",
    "beauty",
    "makeup",
    "haircare",
    "shampoo",
    "college_lifestyle",
    "student_lifestyle",
    "fitness",
    "gym",
    "workout",
    "protein",
)

# Ordered from more specific to broader so assign_primary_topic() prefers
# concrete product/activity topics over broad category tags.
# Edit phrases here freely; every topic key MUST be in ALLOWED_TOPICS.
TOPIC_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("sunscreen", ("sunscreen", "sun screen", "sunblock", "sun block", "sun care", "suncare")),
    ("spf", ("spf", "pa+++", "pa++++", "uva", "uvb")),
    ("serum", ("serum", "niacinamide", "vitamin c serum", "retinol", "hyaluronic acid", "salicylic acid")),
    ("moisturizer", ("moisturizer", "moisturiser", "moisturizing", "moisturising", "day cream", "night cream", "gel cream", "hydrating cream", "lotion")),
    ("cleanser", ("cleanser", "face wash", "facewash", "micellar", "cleansing balm", "cleansing oil", "foaming wash")),
    ("skincare", ("skincare", "skin care", "skin routine", "acne", "pimple", "exfoliat", "toner", "sheet mask", "pore")),
    ("shampoo", ("shampoo", "dry shampoo", "anti dandruff", "anti-dandruff", "sulfate free")),
    ("haircare", ("haircare", "hair care", "hair routine", "conditioner", "hair mask", "hair oil", "hair growth", "scalp", "frizz", "leave-in")),
    ("makeup", ("makeup", "make up", "make-up", "lipstick", "mascara", "foundation", "concealer", "eyeliner", "eyeshadow", "blush", "highlighter", "brow", "primer", "lip gloss")),
    ("beauty", ("beauty", "cosmetic", "cosmetics", "grwm", "get ready with me", "glam", "nail polish", "nails", "perfume", "fragrance")),
    ("college_lifestyle", ("college", "university", "campus", "dorm", "hostel", "freshman", "sophomore", "sorority", "frat", "semester", "back to college")),
    ("student_lifestyle", ("student", "study vlog", "study with me", "exam week", "finals week", "back to school", "school routine", "study tips", "homework")),
    ("protein", ("protein", "whey", "creatine", "protein shake", "protein powder", "high protein", "macro", "macros", "meal prep")),
    ("gym", ("gym", "weightlifting", "weight lifting", "deadlift", "bench press", "squat rack", "bodybuilding", "powerlifting", "leg day", "push day", "pull day")),
    ("workout", ("workout", "work out", "hiit", "cardio", "pilates", "yoga", "abs routine", "home workout", "full body", "stretch routine", "calisthenics")),
    ("fitness", ("fitness", "fit check", "training", "fat loss", "weight loss", "muscle gain", "running", "marathon", "athletic", "wellness")),
]


def _compile_pattern(phrase: str) -> re.Pattern[str]:
    """Compile a case-insensitive word-boundary regex for a keyword phrase."""
    if phrase == "spf":
        # Match standalone "spf" or compact forms like "spf50" without matching "respectful".
        return re.compile(r"\bspf\d*\b", flags=re.IGNORECASE)
    if phrase.startswith("pa+"):
        return re.compile(r"(?<![a-z0-9])" + re.escape(phrase) + r"(?![a-z0-9+])", flags=re.IGNORECASE)
    if phrase == "exfoliat":
        return re.compile(r"\bexfoliat[a-z]*\b", flags=re.IGNORECASE)
    # Allow flexible whitespace between words (e.g., "skin  care" or "skin-care").
    parts = [re.escape(part) for part in phrase.split()]
    body = r"[\s\-]+".join(parts)
    return re.compile(r"(?<![a-z0-9])" + body + r"(?![a-z0-9])", flags=re.IGNORECASE)


def _validate_and_compile_rules() -> list[tuple[str, tuple[re.Pattern[str], ...]]]:
    allowed_set = set(ALLOWED_TOPICS)
    compiled: list[tuple[str, tuple[re.Pattern[str], ...]]] = []
    for topic, phrases in TOPIC_RULES:
        if topic not in allowed_set:
            raise ValueError(
                f"Topic {topic!r} is not in ALLOWED_TOPICS ({list(ALLOWED_TOPICS)})."
            )
        if not phrases:
            raise ValueError(f"Topic {topic!r} must have at least one keyword phrase.")
        compiled.append((topic, tuple(_compile_pattern(p) for p in phrases)))
    return compiled


_COMPILED_RULES = _validate_and_compile_rules()


def assign_topics(text: str | None) -> list[str]:
    """Return all matching topics from ``ALLOWED_TOPICS`` in rule priority order."""
    if not isinstance(text, str) or not text.strip():
        return []
    matched: list[str] = []
    seen: set[str] = set()
    for topic, patterns in _COMPILED_RULES:
        if topic in seen:
            continue
        if any(p.search(text) for p in patterns):
            matched.append(topic)
            seen.add(topic)
    return matched


def assign_primary_topic(text: str | None) -> str | None:
    """Return the highest-priority matching topic from ``ALLOWED_TOPICS``, or ``None``.

    Returns ``None`` when no rule matches so callers building ``posts.csv``
    (where ``shared/schema.md`` expects a non-empty string) explicitly decide
    whether to drop unmatched posts rather than silently inventing a label.
    """
    matches = assign_topics(text)
    return matches[0] if matches else None

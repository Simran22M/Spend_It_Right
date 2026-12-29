"""LLM zero-shot baseline evaluated against LightGBM p50, prev-10 median, and Baseline 1.

Uses ``call_llm`` from ``shared/llm.py`` on a fixed random sample of 50
validation posts. Each prompt receives the exact same 23 features used by the
trained LightGBM quantile model—NEVER creator IDs, creator names/handles, raw
post text, post IDs, followers, actual views/likes/comments, or target.

Test split is immediately discarded and never read, inspected, or scored.
Every answer is appended to a JSONL cache immediately so reruns resume cleanly.

Usage:
    python -m model.llm_baseline --input data/processed/posts.csv
    python -m model.llm_baseline --dry-run
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import lightgbm as lgb
import numpy as np
import pandas as pd

from model.baseline import pinball_loss, predict_recent_average
from model.config import (
    MEDIAN_WINDOW,
    RANDOM_SEED,
    REAL_DATA_PATH,
    RECENT_AVG_WINDOW,
    TARGET_SMOOTHING,
    TRAIN_FRAC,
    VAL_FRAC,
    resolve_input_path,
)
from model.features import build_features, load_posts, split_by_date
from model.train_lgbm import DEFAULT_OUTPUT_DIR, prepare_matrix, target_to_views
from shared.llm import call_llm

DEFAULT_SAMPLE_SIZE = 50
DEFAULT_DELAY_SECONDS = 6.5
DEFAULT_MAX_RETRIES = 3
DEFAULT_BACKOFF_SECONDS = 20.0
DEFAULT_CACHE_PATH = DEFAULT_OUTPUT_DIR / "llm_baseline_cache.jsonl"
DEFAULT_RESULTS_PATH = DEFAULT_OUTPUT_DIR / "llm_baseline_results.json"

# Never allow these columns inside any prompt sent to the LLM.
FORBIDDEN_PROMPT_FIELDS: frozenset[str] = frozenset(
    {
        "creator_id",
        "post_id",
        "published_at",
        "stats_recorded_at",
        "text",
        "views",
        "likes",
        "comments",
        "followers",
        "target",
    }
)

_WEEKDAY_NAMES = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")

_FATAL_ERROR_MARKERS = (
    "missing llm_api_key",
    "missing llm_model",
    "api_key_invalid",
    "invalid api key",
    "permission_denied",
    "not implemented",
)

_RATE_LIMIT_MARKERS = (
    "429",
    "resource_exhausted",
    "rate limit",
    "quota",
    "too many requests",
)

_TRANSIENT_MARKERS = (
    "500",
    "502",
    "503",
    "504",
    "unavailable",
    "timeout",
    "timed out",
    "deadline",
    "connection reset",
)


def _format_value(value: Any) -> str:
    if value is None or (isinstance(value, (float, np.floating)) and math.isnan(float(value))):
        return "missing"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        v = float(value)
        if v.is_integer():
            return str(int(v))
        return f"{v:.4f}"
    return str(value)


def build_prompt(row: pd.Series, feature_cols: list[str]) -> str:
    """Build a leak-free, anonymized prompt containing only the model's features."""
    bad = [c for c in feature_cols if c in FORBIDDEN_PROMPT_FIELDS]
    if bad:
        raise ValueError(f"Refusing to include forbidden field(s) in LLM prompt: {bad}")

    lines = []
    for col in feature_cols:
        val = row[col]
        if col == "weekday" and not pd.isna(val):
            idx = int(val)
            name = _WEEKDAY_NAMES[idx] if 0 <= idx < 7 else str(idx)
            lines.append(f"- weekday: {idx} ({name})")
        else:
            lines.append(f"- {col}: {_format_value(val)}")

    feature_block = "\n".join(lines)
    return (
        "You are estimating the view count for an upcoming social media post "
        "using only pre-publish features and statistics from strictly earlier posts "
        "by the same anonymous creator (no creator identity or actual outcome is given).\n\n"
        "Features:\n"
        f"{feature_block}\n\n"
        "Respond with ONLY a single JSON object containing one non-negative number:\n"
        '{"predicted_views": <number>}\n'
        "Do not include explanations, markdown fences, or extra keys."
    )


def make_cache_key(post_id: str, prompt: str, model_tag: str) -> str:
    """Return a deterministic opaque SHA-256 key for caching without storing IDs."""
    payload = f"{model_tag}|{post_id}|{prompt}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def parse_predicted_views(reply: str) -> float:
    """Extract a single non-negative finite view estimate from an LLM reply.

    Raises ValueError when the reply cannot be safely parsed (never invents numbers).
    """
    if not isinstance(reply, str) or not reply.strip():
        raise ValueError("Empty LLM reply.")

    text = reply.strip()
    # Strip optional markdown code fences.
    fence_match = re.search(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.IGNORECASE | re.DOTALL)
    if fence_match:
        text = fence_match.group(1).strip()

    # Prefer strict JSON object parsing first.
    json_match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if json_match:
        try:
            obj = json.loads(json_match.group(0))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in LLM reply: {exc}") from exc
        if not isinstance(obj, dict) or "predicted_views" not in obj:
            raise ValueError("JSON reply missing 'predicted_views' key.")
        raw_val = obj["predicted_views"]
        if isinstance(raw_val, bool):
            raise ValueError("predicted_views must be numeric, not bool.")
        if isinstance(raw_val, str):
            raw_val = raw_val.replace(",", "").strip()
        try:
            val = float(raw_val)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Non-numeric predicted_views: {raw_val!r}") from exc
    else:
        # Fallback: accept a reply that is purely a single number (commas allowed).
        cleaned = text.replace(",", "").strip()
        if not re.fullmatch(r"\d+(?:\.\d+)?(?:[eE][+-]?\d+)?", cleaned):
            raise ValueError(f"Could not parse single numeric estimate from: {text[:120]!r}")
        val = float(cleaned)

    if not math.isfinite(val) or val < 0:
        raise ValueError(f"predicted_views must be finite and >= 0, got {val!r}.")
    return val


def load_cache(cache_path: Path) -> dict[str, dict[str, Any]]:
    """Load cached LLM responses keyed by ``cache_key`` (latest entry wins)."""
    cache: dict[str, dict[str, Any]] = {}
    if not cache_path.exists():
        return cache
    with cache_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            key = entry.get("cache_key")
            if isinstance(key, str) and key:
                cache[key] = entry
    return cache


def append_cache(cache_path: Path, entry: dict[str, Any]) -> None:
    """Append one cache entry immediately and flush to disk for safe resume."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _is_fatal_error(msg: str) -> bool:
    low = msg.lower()
    return any(marker in low for marker in _FATAL_ERROR_MARKERS)


def _is_retryable_error(msg: str) -> bool:
    low = msg.lower()
    return any(marker in low for marker in _RATE_LIMIT_MARKERS) or any(
        marker in low for marker in _TRANSIENT_MARKERS
    )


def _is_daily_quota_error(msg: str) -> bool:
    low = msg.lower()
    return ("perday" in low or "per day" in low or "daily" in low) and (
        "quota" in low or "429" in low or "resource_exhausted" in low
    )


def _extract_retry_delay_seconds(msg: str, default_wait: float) -> float:
    match = re.search(r"retry(?:\s+in|\s+after|Delay[\"']?\s*[:=]\s*[\"']?)?\s*(\d+(?:\.\d+)?)\s*s", msg, flags=re.IGNORECASE)
    if match:
        return max(default_wait, min(120.0, float(match.group(1)) + 1.0))
    return default_wait


def call_with_retry(
    prompt: str,
    llm_fn: Callable[[str], str],
    max_retries: int = DEFAULT_MAX_RETRIES,
    base_backoff: float = DEFAULT_BACKOFF_SECONDS,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[str | None, str | None, bool]:
    """Call ``llm_fn`` with retry/backoff. Returns ``(reply, error, should_stop)``."""
    last_error = ""
    for attempt in range(max_retries + 1):
        try:
            reply = llm_fn(prompt)
            return reply, None, False
        except Exception as exc:  # pragma: no cover - defensive around provider SDK
            last_error = f"{type(exc).__name__}: {exc}"
            if _is_fatal_error(last_error) or _is_daily_quota_error(last_error):
                return None, last_error, True
            if attempt < max_retries and _is_retryable_error(last_error):
                wait = _extract_retry_delay_seconds(
                    last_error, base_backoff * (attempt + 1)
                )
                print(
                    f"    Transient/rate-limit error ({type(exc).__name__}); "
                    f"retrying in {wait:.1f}s ({attempt + 1}/{max_retries})..."
                )
                sleep_fn(wait)
                continue
            return None, last_error, False
    return None, last_error or "Unknown LLM error", False


def select_validation_sample(
    val_df: pd.DataFrame,
    sample_size: int = DEFAULT_SAMPLE_SIZE,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Select a fixed, deterministic random sample of valid validation posts."""
    eligible = (
        val_df[val_df["target"].notna() & val_df["views"].notna()]
        .sort_values("post_id", kind="mergesort")
        .reset_index(drop=True)
    )
    if eligible.empty:
        raise ValueError("No valid validation rows available for sampling.")
    k = min(sample_size, len(eligible))
    rng = np.random.default_rng(seed)
    chosen = np.sort(rng.choice(len(eligible), size=k, replace=False))
    return eligible.iloc[chosen].reset_index(drop=True)


def _metric_row(name: str, y_log_views: np.ndarray, p_log_views: np.ndarray) -> dict[str, Any]:
    mae = float(np.mean(np.abs(y_log_views - p_log_views)))
    rmse = float(np.sqrt(np.mean((y_log_views - p_log_views) ** 2)))
    pb50 = pinball_loss(y_log_views, p_log_views, 0.5)
    return {
        "model": name,
        "mae_log_views": mae,
        "rmse_log_views": rmse,
        "pinball_q50_log_views": pb50,
    }


def compute_comparison(
    answered_df: pd.DataFrame,
    llm_pred_views: np.ndarray,
    lgbm_pred_log_views: np.ndarray,
) -> dict[str, Any]:
    """Compare LLM, LightGBM p50, prev-10 median, and Baseline 1 on identical rows."""
    n = len(answered_df)
    if n == 0:
        return {"n_answered": 0, "models": []}

    y_views = answered_df["views"].to_numpy(dtype=np.float64)
    y_lv = np.log1p(np.maximum(y_views, 0.0))

    llm_lv = np.log1p(np.maximum(np.asarray(llm_pred_views, dtype=np.float64), 0.0))
    med10_lv = np.log1p(
        np.maximum(answered_df["prev_views_median_10"].to_numpy(dtype=np.float64), 0.0)
    )
    b1_lv = predict_recent_average(answered_df, smoothing=TARGET_SMOOTHING)[
        "pred_log_views"
    ].to_numpy(dtype=np.float64)

    models = [
        _metric_row("LLM baseline", y_lv, llm_lv),
        _metric_row("LightGBM p50", y_lv, lgbm_pred_log_views),
        _metric_row("Prev-10 median", y_lv, med10_lv),
        _metric_row("Baseline 1 (recent mean)", y_lv, b1_lv),
    ]
    lgbm_mae = models[1]["mae_log_views"]
    for m in models:
        m["diff_vs_lgbm_mae"] = m["mae_log_views"] - lgbm_mae

    return {"n_answered": int(n), "models": models}


def run_llm_baseline(
    input_path: Path,
    artifacts_dir: Path = DEFAULT_OUTPUT_DIR,
    cache_path: Path = DEFAULT_CACHE_PATH,
    results_path: Path = DEFAULT_RESULTS_PATH,
    sample_size: int = DEFAULT_SAMPLE_SIZE,
    seed: int = RANDOM_SEED,
    delay_seconds: float = DEFAULT_DELAY_SECONDS,
    max_retries: int = DEFAULT_MAX_RETRIES,
    dry_run: bool = False,
    retry_errors: bool = True,
    llm_fn: Callable[[str], str] = call_llm,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Run (or resume) the 50-post validation LLM baseline and compare models."""
    meta_path = artifacts_dir / "metadata.json"
    lgbm_path = artifacts_dir / "lgbm_q50.txt"
    if not meta_path.exists() or not lgbm_path.exists():
        raise FileNotFoundError(
            f"Missing saved LightGBM artifacts in {artifacts_dir}. "
            "Run `python -m model.train_lgbm` first."
        )

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    num_cols: list[str] = meta["features"]["numeric"]
    cat_cols: list[str] = meta["features"]["categorical"]
    categories: dict[str, list[str]] = meta["features"]["categories"]
    feature_cols = num_cols + cat_cols
    smoothing = float(meta.get("smoothing", TARGET_SMOOTHING))

    posts = load_posts(input_path)
    featured = build_features(
        posts,
        median_window=MEDIAN_WINDOW,
        recent_avg_window=RECENT_AVG_WINDOW,
        smoothing=smoothing,
        include_followers=False,
    )
    split = split_by_date(featured, train_frac=TRAIN_FRAC, val_frac=VAL_FRAC)
    val_df = split.val
    # Explicitly discard test split so it is never read, inspected, or scored.
    del split

    sample_df = select_validation_sample(val_df, sample_size=sample_size, seed=seed)
    booster = lgb.Booster(model_file=str(lgbm_path))
    x_sample = prepare_matrix(sample_df, num_cols, cat_cols, categories)
    lgbm_target_all = booster.predict(x_sample)
    lgbm_views_all = target_to_views(
        lgbm_target_all,
        sample_df["prev_views_median_10"].to_numpy(dtype=np.float64),
        smoothing=smoothing,
    )
    lgbm_lv_all = np.log1p(np.maximum(lgbm_views_all, 0.0))

    model_tag = f"{os.getenv('LLM_PROVIDER', 'gemini').strip().lower()}:{os.getenv('LLM_MODEL', 'default').strip()}"
    cache = load_cache(cache_path)

    print("=== Spend It Right: LLM Zero-Shot Baseline (Validation Sample) ===")
    print(f"Input: {input_path} | Sample: {len(sample_df)} validation posts (seed={seed})")
    print(f"Model tag: {model_tag} | Features sent: {len(feature_cols)} (no creator IDs, no actuals)")
    print(f"Cache: {cache_path} ({len(cache)} existing entries)")

    if dry_run:
        sample_prompt = build_prompt(sample_df.iloc[0], feature_cols)
        print("\n--- Dry-run Sample Prompt (Post 1 of sample) ---")
        print(sample_prompt)
        return {"dry_run": True, "sample_size": len(sample_df)}

    answered_indices: list[int] = []
    answered_llm_views: list[float] = []
    n_cached = 0
    n_called = 0
    n_errors = 0
    n_pending = 0
    stopped_early_reason: str | None = None

    made_previous_call = False
    for i in range(len(sample_df)):
        row = sample_df.iloc[i]
        prompt = build_prompt(row, feature_cols)
        key = make_cache_key(str(row["post_id"]), prompt, model_tag)

        existing = cache.get(key)
        if existing is not None and existing.get("status") == "ok" and existing.get("pred_views") is not None:
            answered_indices.append(i)
            answered_llm_views.append(float(existing["pred_views"]))
            n_cached += 1
            continue

        if existing is not None and existing.get("status") == "error" and not retry_errors:
            n_errors += 1
            continue

        if stopped_early_reason is not None:
            n_pending += 1
            continue

        if made_previous_call and delay_seconds > 0:
            sleep_fn(delay_seconds)

        print(f"  [{i + 1}/{len(sample_df)}] Calling LLM...", end=" ", flush=True)
        reply, err, should_stop = call_with_retry(
            prompt, llm_fn=llm_fn, max_retries=max_retries
        )
        made_previous_call = True
        n_called += 1
        now_iso = datetime.now(timezone.utc).isoformat()

        if err is not None:
            entry = {
                "cache_key": key,
                "status": "error",
                "pred_views": None,
                "raw_reply": None,
                "error": err[:300],
                "timestamp": now_iso,
            }
            append_cache(cache_path, entry)
            cache[key] = entry
            n_errors += 1
            print(f"ERROR ({err[:100]})")
            if should_stop:
                stopped_early_reason = err[:300]
                print(f"  Stopping early due to fatal/daily-quota error: {stopped_early_reason}")
            continue

        try:
            pred_val = parse_predicted_views(reply or "")
        except ValueError as parse_exc:
            entry = {
                "cache_key": key,
                "status": "error",
                "pred_views": None,
                "raw_reply": (reply or "")[:200],
                "error": f"ParseError: {parse_exc}",
                "timestamp": now_iso,
            }
            append_cache(cache_path, entry)
            cache[key] = entry
            n_errors += 1
            print(f"PARSE ERROR ({parse_exc})")
            continue

        entry = {
            "cache_key": key,
            "status": "ok",
            "pred_views": pred_val,
            "raw_reply": (reply or "")[:200],
            "error": None,
            "timestamp": now_iso,
        }
        append_cache(cache_path, entry)
        cache[key] = entry
        answered_indices.append(i)
        answered_llm_views.append(pred_val)
        print(f"OK (pred={pred_val:,.0f})")

    answered_df = sample_df.iloc[answered_indices].reset_index(drop=True)
    comparison = compute_comparison(
        answered_df=answered_df,
        llm_pred_views=np.asarray(answered_llm_views, dtype=np.float64),
        lgbm_pred_log_views=lgbm_lv_all[answered_indices],
    )

    print("\n--- Run Summary ---")
    print(
        f"Sample size: {len(sample_df)} | Answered: {comparison['n_answered']} "
        f"(cached={n_cached}, new_calls={n_called}) | Errors: {n_errors} | Pending: {n_pending}"
    )
    if stopped_early_reason:
        print(f"Stopped early: {stopped_early_reason}")

    if comparison["n_answered"] > 0:
        print(f"\n--- Comparison on Same {comparison['n_answered']} Answered Validation Posts ---")
        print(
            f"{'Model':<26s} {'MAE_log_views':>14s} {'RMSE_log_views':>15s} "
            f"{'Pinball_q50':>12s} {'vs_LightGBM':>12s}"
        )
        for m in comparison["models"]:
            print(
                f"{m['model']:<26s} {m['mae_log_views']:>14.4f} "
                f"{m['rmse_log_views']:>15.4f} {m['pinball_q50_log_views']:>12.4f} "
                f"{m['diff_vs_lgbm_mae']:>+12.4f}"
            )
    else:
        print("\nNo answered posts yet — cannot compute comparison metrics.")

    results: dict[str, Any] = {
        "input_path": str(input_path),
        "model_tag": model_tag,
        "seed": seed,
        "sample_size": int(len(sample_df)),
        "n_answered": int(comparison["n_answered"]),
        "n_cached": int(n_cached),
        "n_new_calls": int(n_called),
        "n_errors": int(n_errors),
        "n_pending": int(n_pending),
        "stopped_early_reason": stopped_early_reason,
        "features_sent": feature_cols,
        "comparison": comparison,
    }
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved summary to {results_path}")
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate zero-shot LLM baseline on 50 sampled validation posts."
    )
    parser.add_argument(
        "--input",
        type=str,
        default=str(REAL_DATA_PATH),
        help="Path to posts.csv (default: data/processed/posts.csv).",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=DEFAULT_SAMPLE_SIZE,
        help=f"Number of validation posts to sample (default: {DEFAULT_SAMPLE_SIZE}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=RANDOM_SEED,
        help=f"Fixed RNG seed for sampling (default: {RANDOM_SEED}).",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=DEFAULT_DELAY_SECONDS,
        help=f"Seconds to wait between live LLM calls (default: {DEFAULT_DELAY_SECONDS}).",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=DEFAULT_MAX_RETRIES,
        help=f"Max retries on rate-limit/transient errors (default: {DEFAULT_MAX_RETRIES}).",
    )
    parser.add_argument(
        "--cache-path",
        type=str,
        default=str(DEFAULT_CACHE_PATH),
        help=f"Path to JSONL resume cache (default: {DEFAULT_CACHE_PATH}).",
    )
    parser.add_argument(
        "--results-path",
        type=str,
        default=str(DEFAULT_RESULTS_PATH),
        help=f"Path to save comparison JSON summary (default: {DEFAULT_RESULTS_PATH}).",
    )
    parser.add_argument(
        "--no-retry-errors",
        action="store_true",
        help="Skip previously errored cache entries instead of retrying them.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print one anonymized sample prompt without calling the LLM.",
    )
    args = parser.parse_args(argv)

    run_llm_baseline(
        input_path=resolve_input_path(args.input),
        cache_path=Path(args.cache_path),
        results_path=Path(args.results_path),
        sample_size=args.sample_size,
        seed=args.seed,
        delay_seconds=args.delay,
        max_retries=args.max_retries,
        dry_run=args.dry_run,
        retry_errors=not args.no_retry_errors,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

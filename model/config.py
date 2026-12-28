"""Central configuration for the Spend It Right modeling pipeline.

Change ``DEFAULT_INPUT_PATH`` (or pass ``--input`` on the CLI) to switch from
the FAKE sample file to the real processed dataset once available.
"""

from pathlib import Path

# Repository root resolved relative to this file (model/config.py -> repo root).
REPO_ROOT = Path(__file__).resolve().parent.parent

# Input dataset path. Switch to "data/processed/posts.csv" when real data exists.
DEFAULT_INPUT_PATH = Path("shared/samples/posts.csv")
REAL_DATA_PATH = Path("data/processed/posts.csv")

# Chronological split fractions (oldest -> train, middle -> val, newest -> test).
TRAIN_FRAC = 0.70
VAL_FRAC = 0.15
TEST_FRAC = 0.15

# Rolling window sizes over each creator's strictly earlier posts.
MEDIAN_WINDOW = 10
RECENT_AVG_WINDOW = 10
RECENT_ACTIVITY_DAYS = 30

# Reproducibility seed for any downstream stochastic steps.
RANDOM_SEED = 42

# Target definition note:
# We define target = log((views + 1) / (prev_views_median_10 + 1)).
# The "+1" smoothing is our own choice to handle zero views/medians safely;
# it is NOT specified by the team playbook.
TARGET_SMOOTHING = 1.0

# Required input schema columns from shared/schema.md.
REQUIRED_POST_COLUMNS = (
    "creator_id",
    "post_id",
    "published_at",
    "text",
    "topic",
    "views",
    "likes",
    "comments",
)
OPTIONAL_POST_COLUMNS = ("followers", "stats_recorded_at")


def resolve_input_path(input_path: str | Path | None = None) -> Path:
    """Resolve an input CSV path relative to the repo root if not absolute."""
    path = Path(input_path) if input_path is not None else DEFAULT_INPUT_PATH
    if not path.is_absolute():
        candidate = Path.cwd() / path
        if candidate.exists():
            return candidate
        return REPO_ROOT / path
    return path


def is_fake_sample_path(path: Path) -> bool:
    """Return True if *path* points inside shared/samples/."""
    parts = [part.lower() for part in path.resolve().parts]
    for i in range(len(parts) - 1):
        if parts[i] == "shared" and parts[i + 1] == "samples":
            return True
    return False


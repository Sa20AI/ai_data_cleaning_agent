"""Shared test setup. Runs before any project module is imported."""

import os
import sys
import tempfile
from pathlib import Path

# Tests must not write to the real logs or call a paid API.
os.environ["AI_CLEANER_LOG_DIR"] = tempfile.mkdtemp(prefix="ai_cleaner_tests_")
os.environ["AI_CLEANER_RECIPE_DIR"] = tempfile.mkdtemp(prefix="ai_cleaner_recipes_")
os.environ["AI_CLEANER_BASELINE_DIR"] = tempfile.mkdtemp(prefix="ai_cleaner_baselines_")
# Empty values also stop the pages from loading real keys out of .env.
for setting in ("GROQ_API_KEY", "OPENAI_API_KEY", "AI_PROVIDER", "GROQ_MODEL", "OPENAI_MODEL"):
    os.environ[setting] = ""

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def nothing_remembered():
    """Recipes and baselines saved by one test must not reach the next."""
    for setting in ("AI_CLEANER_RECIPE_DIR", "AI_CLEANER_BASELINE_DIR"):
        for file in Path(os.environ[setting]).glob("*"):
            file.unlink()

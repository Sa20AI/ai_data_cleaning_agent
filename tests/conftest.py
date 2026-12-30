"""Shared test setup. Runs before any project module is imported."""

import os
import sys
import tempfile
from pathlib import Path

# Tests must not write to the real logs or call a paid API.
os.environ["AI_CLEANER_LOG_DIR"] = tempfile.mkdtemp(prefix="ai_cleaner_tests_")
os.environ.pop("OPENAI_API_KEY", None)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

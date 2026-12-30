"""Shared test setup. Runs before any project module is imported."""

import os
import sys
import tempfile
from pathlib import Path

# Tests must not write to the real logs or call a paid API.
os.environ["AI_CLEANER_LOG_DIR"] = tempfile.mkdtemp(prefix="ai_cleaner_tests_")
# Empty values also stop the pages from loading real keys out of .env.
for setting in ("GROQ_API_KEY", "OPENAI_API_KEY", "AI_PROVIDER", "GROQ_MODEL", "OPENAI_MODEL"):
    os.environ[setting] = ""

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

"""Recipes: what was learned about a dataset, kept for the next file like it.

A recipe is one readable JSON file. It holds column types, agreed spellings,
settings and review decisions. It never holds rows of data. A recipe only
learns from a run that a person approved, so unattended runs cannot slowly
change what counts as normal.
"""

from __future__ import annotations

import copy
import json
import math
import os
import re
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .approval import CLEAR, KEEP, PENDING, REMOVE
from .auto_clean import LABEL_KINDS, spelling_groups_key, unique_names


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RECIPE_DIR = Path(os.getenv("AI_CLEANER_RECIPE_DIR") or PROJECT_ROOT / "recipes")

VERSION = 1
SIMILAR = 0.8          # share of columns in common before a recipe is offered
MAX_SPELLINGS = 200
MAX_CORRECTIONS = 500
MORE_THAN_BEFORE = 2   # ask again when a problem is over twice as common

# Settings that belong to one dataset, as opposed to every dataset.
DATASET_SETTINGS = (
    "mode", "gap_filling", "leftover_rows", "numeric_columns", "date_columns", "parse_dates",
    "category_mappings", "boolean_mappings", "missing_strategies", "default_missing_strategy",
    "missing_constant_value", "numeric_ranges", "quality_rules", "duplicate_subset",
    "decimal_separator", "dayfirst", "date_format",
)
_LEARNED = {
    "Corrected likely typos", "Merged values the AI matched", "Applied corrections from the recipe",
}
_MONTHS = (
    "jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec|january|february|march|april|june|"
    "july|august|september|october|november|december"
)


# =========================================================
# NAMES AND FILES
# =========================================================

def safe_stem(name) -> str:
    stem = re.sub(r"[^\w\- ]+", "_", Path(str(name).replace("\\", "/")).stem).strip(" _")
    return stem or "dataset"


def series_name(name) -> str:
    """The part of a file name that stays the same: sales_feb_2024 gives sales."""
    words = re.split(r"[\W_]+|(?<=[a-z])(?=\d)|(?<=\d)(?=[a-z])", safe_stem(name).lower())
    changing = re.compile(rf"\d+|{_MONTHS}|q|w|week|copy|final|new|latest|v")
    return "_".join(w for w in words if w and not changing.fullmatch(w))


def _path(name) -> Path:
    return RECIPE_DIR / f"{safe_stem(name)}.json"


def load_recipe(name) -> dict:
    path = _path(name)
    if not path.is_file():
        raise FileNotFoundError(f"There is no recipe called '{name}'.")
    try:
        recipe = json.loads(path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as error:
        raise ValueError(f"The recipe {path.name} is not valid JSON: {error}") from error
    if not isinstance(recipe, dict) or not isinstance(recipe.get("columns"), list):
        raise ValueError(f"The recipe {path.name} has no list of columns.")
    # The file name is the identity, so a renamed or copied file still works.
    recipe["name"] = path.stem
    return recipe


def load_recipes() -> tuple[list[dict], list[str]]:
    """Return (recipes, problems). One damaged file does not hide the others."""
    recipes, problems = [], []
    for path in sorted(RECIPE_DIR.glob("*.json")) if RECIPE_DIR.is_dir() else []:
        try:
            recipes.append(load_recipe(path.stem))
        except (OSError, ValueError) as error:
            problems.append(str(error))
    return recipes, problems


def save_recipe(recipe: dict) -> Path:
    RECIPE_DIR.mkdir(parents=True, exist_ok=True)
    path = _path(recipe["name"])
    # Written beside the old file first, so a crash cannot leave half a recipe.
    draft = path.with_suffix(".tmp")
    draft.write_text(json.dumps(recipe, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    draft.replace(path)
    return path


def delete_recipe(name) -> None:
    _path(name).unlink(missing_ok=True)


def new_recipe_name(source_name) -> str:
    base = name = safe_stem(source_name)
    number = 2
    while _path(name).exists():
        name, number = f"{base}_{number}", number + 1
    return name


# =========================================================
# FINDING THE RIGHT RECIPE
# =========================================================

def find_recipe(columns, source_name, recipes=None) -> dict | None:
    """Find the recipe that fits a file.

    "certain" is True only if a person has already used the recipe for this
    file name or series, and the columns still agree. Otherwise it is a
    suggestion that someone has to accept.
    """
    recipes = load_recipes()[0] if recipes is None else recipes
    mine, stem, series = set(unique_names(columns)), safe_stem(source_name).lower(), series_name(source_name)

    best = None
    for recipe in recipes:
        theirs = set(recipe["columns"])
        shared = len(mine & theirs) / max(1, len(mine | theirs))
        if shared < SIMILAR:
            continue
        known = stem in recipe.get("files", []) or bool(series and series in recipe.get("series", []))
        rank = (known, shared, recipe.get("updated_at") or "")
        if best is None or rank > best["rank"]:
            best = {
                "name": recipe["name"], "certain": known, "shared": len(mine & theirs),
                "new_columns": sorted(mine - theirs), "missing_columns": sorted(theirs - mine),
                "rank": rank,
            }
    if best:
        del best["rank"]
    return best


# =========================================================
# USING A RECIPE
# =========================================================

def apply_recipe(config: dict, recipe: dict | None) -> dict:
    """Return the configuration with the recipe's settings and knowledge added."""
    config = copy.deepcopy(config)
    if not recipe:
        return config
    cleaning = config.setdefault("cleaning", {})
    for key, value in (recipe.get("cleaning") or {}).items():
        if isinstance(value, dict) and isinstance(cleaning.get(key), dict):
            cleaning[key] = {**cleaning[key], **value}
        else:
            cleaning[key] = value
    cleaning["recipe_kinds"] = recipe.get("kinds") or {}
    cleaning["recipe_spellings"] = recipe.get("spellings") or {}
    cleaning["recipe_corrections"] = recipe.get("corrections") or {}
    config["recipe"] = recipe["name"]
    drift = config.setdefault("drift_detection", {})
    drift.setdefault("enabled", True)
    drift["baseline_name"] = recipe["name"]
    return config


def _numbers(anomalies) -> dict:
    """The lowest and highest flagged number for each problem."""
    limits = {}
    for item in anomalies.get("anomalies", []):
        value = item.get("value")
        if isinstance(value, float) and math.isfinite(value):
            low, high = limits.get((item["column"], item["reason"]), (value, value))
            limits[item["column"], item["reason"]] = min(low, value), max(high, value)
    return limits


def recall_decisions(groups: pd.DataFrame, recipe: dict | None, anomalies: dict, rows: int) -> pd.DataFrame:
    """Fill in decisions made before, unless the problem has become worse.

    Adds "remembered" (True if the recipe decided) and "last_time" (what was
    decided before, and why that is not being reused if it is not).
    """
    groups = groups.copy()
    groups["remembered"], groups["last_time"] = False, ""
    before = {(d["column"], d["reason"]): d for d in (recipe or {}).get("decisions", [])}
    limits = _numbers(anomalies)

    for index, group in groups.iterrows():
        key = (group["column"], group["reason"])
        old = before.get(key)
        if not old or old.get("decision") not in {KEEP, CLEAR, REMOVE}:
            continue
        said = f"{old['decision']} ({old['count']:,} of {old['rows']:,} rows)"
        problem = ""
        if group["count"] / max(1, rows) > MORE_THAN_BEFORE * old["count"] / max(1, old["rows"]):
            problem = "more common now"
        elif old["decision"] == KEEP and key in limits and old.get("low") is not None:
            low, high = limits[key]
            if low < old["low"] - abs(old["low"]) or high > old["high"] + abs(old["high"]):
                problem = "more extreme now"
        groups.loc[index, "last_time"] = f"{said}, but {problem}" if problem else said
        if not problem:
            groups.loc[index, "decision"] = old["decision"]
            groups.loc[index, "remembered"] = True
    return groups


# =========================================================
# LEARNING FROM AN APPROVED RUN
# =========================================================

def _learn_spellings(recipe, cleaned_df, kinds):
    spellings = dict(recipe.get("spellings") or {})
    for column, kind in kinds.items():
        if kind not in LABEL_KINDS or column not in cleaned_df:
            continue
        values = [v for v in cleaned_df[column].dropna().unique() if isinstance(v, str) and v != "Unknown"]
        known = {spelling_groups_key(v, kind): v for v in reversed(spellings.get(column, []))}
        merged = list(spellings.get(column, []))
        for value in values:
            key = spelling_groups_key(value, kind)
            if key not in known:
                known[key] = value
                merged.append(value)
        # A column with this many values is not a list of categories.
        if len(merged) <= MAX_SPELLINGS:
            spellings[column] = merged
        else:
            spellings.pop(column, None)
    return spellings


def _learn_corrections(recipe, changes, spellings):
    corrections = {c: dict(m) for c, m in (recipe.get("corrections") or {}).items()}
    if changes is not None and not changes.empty:
        learned = changes[changes["why"].isin(_LEARNED)].drop_duplicates(["column", "before"])
        for column, old, new in learned[["column", "before", "after"]].itertuples(index=False):
            if new in spellings.get(column, []):
                corrections.setdefault(column, {})[old] = new
    kept = {}
    for column, mapping in corrections.items():
        good = {old: new for old, new in mapping.items() if old not in spellings.get(column, [])}
        if good:
            kept[column] = dict(list(good.items())[-MAX_CORRECTIONS:])
    return kept


def _learn_decisions(recipe, groups, anomalies, rows):
    decisions = {(d["column"], d["reason"]): d for d in recipe.get("decisions", [])}
    limits = _numbers(anomalies)
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for group in groups.to_dict("records"):
        # Reusing a decision must not raise its limit, or it would creep upwards.
        if group["decision"] == PENDING or group.get("remembered"):
            continue
        low, high = limits.get((group["column"], group["reason"]), (None, None))
        decisions[group["column"], group["reason"]] = {
            "column": group["column"], "reason": group["reason"], "decision": group["decision"],
            "count": int(group["count"]), "rows": int(rows), "low": low, "high": high,
            "decided_at": now,
        }
    return list(decisions.values())


def _without_empty(value):
    if isinstance(value, dict):
        value = {k: _without_empty(v) for k, v in value.items()}
        return {k: v for k, v in value.items() if v not in (None, [], {}, "")}
    return value


def learn_recipe(name, source_name, raw_df, result, groups, config) -> dict:
    """Create or update a recipe from a run that a person approved."""
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    try:
        recipe = load_recipe(name)
    except FileNotFoundError:
        recipe = {"version": VERSION, "name": safe_stem(name), "created_at": now, "runs": 0}

    audit, cleaned = result["cleaning_audit"], result["cleaned_df"]
    kinds = audit.get("kinds", {})
    stem, series = safe_stem(source_name).lower(), series_name(source_name)

    recipe["updated_at"] = now
    recipe["runs"] = int(recipe.get("runs", 0)) + 1
    # Using a recipe for a second file name is what confirms the series.
    files = [f for f in recipe.get("files", []) if f != stem]
    if files and series:
        recipe["series"] = sorted({*recipe.get("series", []), series})
    recipe["files"] = [*files, stem][-50:]
    recipe["columns"] = unique_names(raw_df.columns)
    recipe["cleaning"] = _without_empty({
        key: config.get("cleaning", {}).get(key) for key in DATASET_SETTINGS
    })
    recipe["use_ai"] = bool(config.get("llm_enabled", True))
    recipe["kinds"] = {**recipe.get("kinds", {}), **kinds}
    recipe["spellings"] = _learn_spellings(recipe, cleaned, kinds)
    recipe["corrections"] = _learn_corrections(recipe, result.get("changes"), recipe["spellings"])
    recipe["decisions"] = _learn_decisions(recipe, groups, result["anomalies"], len(cleaned))
    save_recipe(recipe)
    return recipe

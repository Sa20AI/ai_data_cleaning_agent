"""Automatic cleaning that works from evidence in the data.

The order follows how an analyst works through an unfamiliar table:

1. Structure   - headers, blank rows and columns, hidden "no value" text
2. Types       - what each column really holds, then convert it
3. Consistency - one spelling per category
4. Validity    - placeholder and impossible values
5. Duplicates  - after conversion, so "1" and "1.0" count as the same
6. Recovery    - gaps that other columns prove, such as total = price x quantity
7. Estimation  - remaining gaps, only where an estimate is defensible

Names, contact details, identifiers and dates are never invented. Whatever
cannot be repaired honestly is counted and reported instead.
"""

from __future__ import annotations

import math
import re
import unicodedata

import numpy as np
import pandas as pd

from .value_parsing import (
    NULL_TOKENS,
    dayfirst_that_fits,
    detect_dayfirst,
    looks_like_date,
    name_role,
    name_tokens,
    parse_date,
    parse_number_values,
)


SAMPLE_ROWS = 5_000
MAX_RELATION_COLUMNS = 12
TYPE_THRESHOLD = 0.8
FREE_TEXT = {"text", "email", "phone", "url", "person_name", "identifier"}
LABEL_KINDS = {"category", "gender", "country", "place"}

_TRUE = {"yes", "y", "true", "t"}
_FALSE = {"no", "n", "false", "f"}
_SENTINELS = {
    float(sign * int("9" * width)) for width in range(2, 10) for sign in (1, -1)
}
_GENDER = {"m": "Male", "male": "Male", "man": "Male",
           "f": "Female", "female": "Female", "woman": "Female"}
_COUNTRY = {
    "us": "United States", "usa": "United States",
    "unitedstates": "United States", "unitedstatesofamerica": "United States",
    "uk": "United Kingdom", "gb": "United Kingdom",
    "unitedkingdom": "United Kingdom", "greatbritain": "United Kingdom",
    "uae": "United Arab Emirates", "unitedarabemirates": "United Arab Emirates",
}


# =========================================================
# SMALL HELPERS
# =========================================================

def normalize_name(name) -> str:
    text = unicodedata.normalize("NFKC", str(name))
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", text)
    text = re.sub(r"[\W_]+", "_", text.lower()).strip("_")
    return text or "unnamed_column"


def unique_names(columns) -> list[str]:
    used, result = set(), []
    for column in columns:
        base = normalize_name(column)
        name, n = base, 2
        while name in used:
            name, n = f"{base}_{n}", n + 1
        used.add(name)
        result.append(name)
    return result


def tidy_text(value: str) -> str:
    value = unicodedata.normalize("NFKC", value)
    value = re.sub(r"[\u200b-\u200f\ufeff]", "", value)
    value = "".join(ch for ch in value if ch.isprintable() or ch.isspace())
    return re.sub(r"\s+", " ", value).strip()


def map_strings(series: pd.Series, function) -> pd.Series:
    """Apply a function once per distinct string and leave other values alone."""
    values = series.to_numpy(dtype=object)
    cache: dict[str, object] = {}
    out = np.empty(len(values), dtype=object)
    for i, value in enumerate(values):
        if isinstance(value, str):
            if value not in cache:
                cache[value] = function(value)
            out[i] = cache[value]
        else:
            out[i] = value
    return pd.Series(out, index=series.index, dtype=object)


def _is_text(series: pd.Series) -> bool:
    return (
        pd.api.types.is_object_dtype(series)
        or pd.api.types.is_string_dtype(series)
        or isinstance(series.dtype, pd.CategoricalDtype)
    )


def _codes(series: pd.Series):
    """Number the distinct values 0, 1, 2... with -1 for a blank.

    Comparing every pair of columns is only affordable on whole numbers.
    """
    return pd.factorize(series)


def _plural(count: int, noun: str) -> str:
    return f"{count:,} {noun}{'' if count == 1 else 's'}"


class Audit:
    """Records what was done, why, and every value that was changed."""

    def __init__(self):
        self.steps: list[dict] = []
        self._changes: list[pd.DataFrame] = []

    def step(self, stage, action, count, reason, column=None, risk="low"):
        if count:
            self.steps.append({
                "stage": stage, "action": action, "column": column,
                "count": int(count), "reason": reason, "risk": risk,
            })

    def change(self, column, before: pd.Series, after: pd.Series, why):
        if len(before):
            self._changes.append(pd.DataFrame({
                "data_row": before.index + 1, "column": column,
                "before": before.astype(object).where(before.notna(), "").astype(str),
                "after": after.astype(object).where(after.notna(), "").astype(str),
                "why": why,
            }))

    def changes(self) -> pd.DataFrame:
        if not self._changes:
            return pd.DataFrame(columns=["data_row", "column", "before", "after", "why"])
        return pd.concat(self._changes, ignore_index=True)


# =========================================================
# 1. STRUCTURE
# =========================================================

def _clean_structure(df, plan, audit):
    tokens = NULL_TOKENS | {
        str(t).strip().casefold() for t in plan.get("missing_tokens", [])
    }

    for column in df.columns:
        if not _is_text(df[column]):
            continue
        before = df[column].astype(object)
        tidy = map_strings(before, tidy_text)
        audit.step(
            "Structure", "Trimmed stray spaces and hidden characters",
            int((before.notna() & (tidy.astype(str) != before.astype(str))).sum()),
            "Extra spaces make equal values look different.", column,
        )
        nulls = {v for v in set(x for x in tidy if isinstance(x, str))
                 if v.casefold() in tokens}
        blank = tidy.isin(nulls)
        labelled = blank & tidy.ne("")
        audit.step(
            "Structure", "Marked placeholder text as missing", int(labelled.sum()),
            "Text such as ERROR, UNKNOWN or N/A means no value was recorded.", column,
        )
        df[column] = tidy.mask(blank | tidy.isna(), None)

    if len(df.columns) > 1:
        names = [normalize_name(c) for c in df.columns]
        head = pd.DataFrame({
            c: df[c].isin({
                v for v in df[c].dropna().unique()
                if isinstance(v, str) and len(v) <= len(n) + 10
                and v[:1].casefold() == str(c)[:1].casefold()
                and normalize_name(v) == n
            })
            for c, n in zip(df.columns, names)
        })
        repeated = head.mean(axis=1) >= 0.8
        audit.step("Structure", "Removed repeated header rows", int(repeated.sum()),
                   "The column titles appeared again as data.")
        df = df.loc[~repeated]

    empty = df.isna().all(axis=1)
    audit.step("Structure", "Removed empty rows", int(empty.sum()),
               "Every cell in these rows was blank.")
    df = df.loc[~empty]

    bare = [c for c in df.columns if df[c].isna().all()]
    if bare and len(bare) < len(df.columns):
        audit.step("Structure", "Removed empty columns", len(bare),
                   "No row had a value in: " + ", ".join(bare) + ".")
        df = df.drop(columns=bare)

    ids = [c for c in df.columns if name_role(c) == "identifier"]
    rest = [c for c in df.columns if c not in ids]
    if ids and len(rest) >= 2:
        hollow = df[rest].isna().all(axis=1)
        audit.step("Structure", "Removed rows holding only an ID", int(hollow.sum()),
                   "These rows had an identifier but no information.")
        df = df.loc[~hollow]

    # A spreadsheet total left at the bottom would be counted as a record.
    if len(df) > 5 and len(df.columns) > 2:
        tail = df.tail(3)
        first = tail.apply(lambda row: str(next(iter(row.dropna()), "")).casefold().rstrip(":"), axis=1)
        totals = tail.index[
            first.isin({"total", "grand total", "subtotal", "sub total", "totals"})
            & (tail.isna().mean(axis=1) >= 1 / 3)
        ]
        audit.step("Structure", "Removed summary rows", len(totals),
                   "A total at the bottom of the sheet is not a record.")
        df = df.drop(index=totals)
    return df


# =========================================================
# 2. TYPES
# =========================================================

def _is_mostly_numbers(counts, numbers) -> bool:
    """True if a text column is really numeric and its exceptions are junk.

    "2007/08" among years, or "10-12" among sizes, is information in another
    form. Converting that column would erase it, so it stays as text.
    """
    total = counts.sum()
    failed = {v: n for v, n in counts.items() if numbers[v] is None}
    structured = sum(n for v, n in failed.items() if re.search(r"\d", v))
    return (
        1 - sum(failed.values()) / total >= TYPE_THRESHOLD
        and structured <= max(1, 0.02 * total)
    )


def _infer_kind(series: pd.Series, name: str) -> str:
    """Decide what a column holds. Values outrank the column's name."""
    role = name_role(name)
    values = series.dropna()

    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "date"
    if role == "identifier":
        return "identifier"
    if pd.api.types.is_numeric_dtype(series):
        return "date" if role == "date" and values.between(10_000, 80_000).all() \
            and len(values) else "numeric"
    if values.empty:
        return "text"
    if role in {"email", "phone", "url"}:
        return role

    counts = values.astype(str).value_counts()
    total = counts.sum()

    def share(test):
        return sum(n for v, n in counts.items() if test(v)) / total

    if set(v.casefold() for v in counts.index) <= _TRUE | _FALSE and len(counts) > 1:
        return "boolean"
    if share(lambda v: bool(re.fullmatch(r"0\d+", v))) >= 0.01 and \
            share(lambda v: v.isdigit()) >= TYPE_THRESHOLD:
        return "identifier"
    date_share = share(looks_like_date)
    if date_share >= (0.5 if role == "date" else TYPE_THRESHOLD):
        return "date"

    numbers = parse_number_values(counts.index)
    number_share = sum(n for v, n in counts.items() if numbers[v] is not None) / total
    if role == "date" and number_share >= TYPE_THRESHOLD:
        serials = [numbers[v] for v in counts.index if numbers[v] is not None]
        compact = all(len(v) == 8 and v.isdigit() for v in counts.index[:20])
        if compact or all(10_000 <= x <= 80_000 for x in serials):
            return "date"
    if _is_mostly_numbers(counts, numbers):
        return "numeric"
    if share(lambda v: bool(re.fullmatch(r"[^@\s]+@[^@\s]+\.[A-Za-z]{2,}", v))) >= TYPE_THRESHOLD:
        return "email"
    if share(lambda v: v.lower().startswith(("http://", "https://"))) >= TYPE_THRESHOLD:
        return "url"

    if role in LABEL_KINDS:
        return role
    if role in {"text", "person_name"}:
        return role
    average_length = sum(len(v) * n for v, n in counts.items()) / total
    if len(counts) <= 100 and len(counts) / total <= 0.5 and average_length <= 40:
        return "category"
    return "text"


def _kinds(df, plan, notes):
    """Combine explicit settings, the recipe, AI advice and the data itself."""
    kinds = {c: _infer_kind(df[c], c) for c in df.columns}

    # The recipe comes last, because a person approved it.
    suggestions = [
        ("AI suggested", c, advice.get("kind"))
        for c, advice in plan.get("column_advice", {}).items()
    ] + [("The recipe says", c, kind) for c, kind in (plan.get("recipe_kinds") or {}).items()]

    for who, column, wanted in suggestions:
        if column not in kinds or not wanted or wanted == kinds[column]:
            continue
        values = df[column].dropna().astype(str).unique()[:SAMPLE_ROWS]
        ok = True
        if len(values) and wanted == "numeric":
            counts = df[column].dropna().astype(str).value_counts()
            ok = _is_mostly_numbers(counts, parse_number_values(counts.index))
        elif len(values) and wanted == "date":
            ok = np.mean([parse_date(v) is not None for v in values]) >= TYPE_THRESHOLD
        elif wanted == "boolean":
            ok = set(v.casefold() for v in values) <= _TRUE | _FALSE
        elif wanted in LABEL_KINDS:
            ok = kinds[column] in LABEL_KINDS | {"text", "person_name"}
        if ok:
            kinds[column] = wanted
        else:
            notes.append(f"{who} '{column}' is {wanted}, but the values disagree. Ignored.")

    for key, kind in (("numeric_columns", "numeric"), ("date_columns", "date"),
                      ("parse_dates", "date")):
        for column in plan.get(key) or []:
            if normalize_name(column) in kinds:
                kinds[normalize_name(column)] = kind
    return kinds


def _convert_types(df, kinds, plan, audit, notes):
    for column, kind in kinds.items():
        series = df[column]
        text = series.dropna().astype(str)

        if kind == "numeric" and not pd.api.types.is_numeric_dtype(series):
            decimal = plan.get("decimal_separator")
            lookup = parse_number_values(
                text.unique(), decimal if decimal == "," else None
            )
            converted = series.map(
                {v: lookup[str(v)] for v in series.dropna().unique()}
            ).astype(float)
            formatted = sum(
                n for v, n in text.value_counts().items()
                if lookup[v] is not None and not re.fullmatch(r"[-+]?\d*\.?\d+", v)
            )
            audit.step("Types", "Converted formatted numbers", formatted,
                       "Currency signs, separators or units were stored as text.", column)
            lost = series.notna() & converted.isna()
            audit.step("Types", "Cleared text found in a number column", int(lost.sum()),
                       "These entries are not numbers.", column, "medium")
            audit.change(column, series[lost], converted[lost], "Not a number")
            df[column] = converted

        elif kind == "date" and not pd.api.types.is_datetime64_any_dtype(series):
            numeric = pd.api.types.is_numeric_dtype(series)
            source = series.astype(object)
            values = source.dropna().unique()
            dayfirst, proven = detect_dayfirst(values, bool(plan.get("dayfirst")))
            fits = None
            if not proven and not plan.get("dayfirst"):
                fits = dayfirst_that_fits(values)
                dayfirst = dayfirst if fits is None else fits
            lookup = {
                v: parse_date(v, dayfirst, numeric or name_role(column) == "date")
                for v in values
            }
            converted = pd.to_datetime(
                source.map(lambda v: pd.NaT if pd.isna(v) else (lookup[v] or pd.NaT)),
                errors="coerce",
            )
            both = sum(
                bool(re.match(r"^(0?\d|1[0-2])[-/.](0?\d|1[0-2])[-/.]\d", str(v)))
                for v in values
            )
            if both and not proven:
                notes.append(
                    f"'{column}' has dates like 03/04/2024 that could be read two ways. "
                    f"Read as {'day' if dayfirst else 'month'} first"
                    + (", which fits the other dates in the column." if fits is not None else ".")
                )
            changed = sum(
                n for v, n in text.value_counts().items()
                if not re.match(r"^\d{4}-\d{2}-\d{2}", v)
            )
            lost = source.notna() & converted.isna()
            audit.step("Types", "Standardised date formats", changed - int(lost.sum()),
                       "Dates now use one format.", column)
            audit.step("Types", "Cleared impossible dates", int(lost.sum()),
                       "These entries are not real calendar dates.", column, "medium")
            audit.change(column, source[lost], converted[lost], "Not a valid date")
            df[column] = converted

        elif kind == "boolean" and _is_text(series):
            df[column] = series.map(
                lambda v: pd.NA if pd.isna(v) else str(v).casefold() in _TRUE
            ).astype("boolean")
            audit.step("Types", "Converted yes/no answers", len(text),
                       "Stored as true or false.", column)

        elif kind == "identifier" and _is_text(series):
            if len(text) and text.str.fullmatch(r"[1-9]\d{0,14}|0").all():
                df[column] = pd.to_numeric(series).astype("Int64")

        elif kind == "email":
            lower = map_strings(series.astype(object), str.lower)
            audit.step("Consistency", "Lower-cased email addresses",
                       int((series.notna() & (lower != series)).sum()),
                       "Email addresses ignore capital letters.", column)
            df[column] = lower
    return df


# =========================================================
# 3. CONSISTENCY
# =========================================================

def _spelling_key(value: str) -> str:
    folded = value.casefold()
    if any(ch.isdigit() for ch in folded):
        return re.sub(r"\s+", " ", folded)
    # "+" and "#" are kept so that C++ and C# stay different.
    return re.sub(r"[^\w+#]|_", "", folded) or folded


def _one_typo_apart(a: str, b: str) -> bool:
    """True for one inserted, missing, replaced or swapped letter."""
    if a == b or abs(len(a) - len(b)) > 1:
        return False
    i = 0
    while i < min(len(a), len(b)) and a[i] == b[i]:
        i += 1
    if len(a) == len(b):
        return a[i + 1:] == b[i + 1:] or (
            a[i:i + 2] == b[i:i + 2][::-1] and a[i + 2:] == b[i + 2:]
        )
    longer, shorter = (a, b) if len(a) > len(b) else (b, a)
    return longer[i + 1:] == shorter[i:]


def _is_typo(rare: str, common: str) -> bool:
    a, b = rare.casefold().split(), common.casefold().split()
    if len(a) != len(b) or any(ch.isdigit() for ch in rare + common):
        return False
    different = [(x, y) for x, y in zip(a, b) if x != y]
    # Short words are skipped: "Plan A" and "Plan B" are not typos.
    return len(different) == 1 and min(map(len, different[0])) >= 5 and \
        different[0][0][0] == different[0][1][0] and _one_typo_apart(*different[0])


def spelling_groups_key(value: str, kind: str) -> str:
    """Values with the same key are the same thing written differently."""
    aliases = {"gender": _GENDER, "country": _COUNTRY}.get(kind, {})
    key = _spelling_key(value)
    return "=" + aliases[key] if key in aliases else key


def _category_mapping(series, kind, allow_typos, known=()):
    """known: spellings agreed for earlier files, which win over the most common one."""
    counts = series.dropna().astype(str).value_counts()
    mapping, typos = {}, {}

    agreed = {spelling_groups_key(v, kind): v for v in known}
    known = set(known)
    groups: dict[str, list[str]] = {}
    for value in counts.index:
        groups.setdefault(spelling_groups_key(value, kind), []).append(value)

    for key, members in groups.items():
        if len(members) < 2 and key not in agreed:
            continue
        if key in agreed:
            best = agreed[key]
        elif key.startswith("="):
            best = key[1:]
        else:
            # Most common spelling wins; a tie prefers normal capitals.
            best = max(members, key=lambda v: (
                counts[v], v[:1].isupper() and not (v.isupper() and len(v) > 3), v,
            ))
        mapping.update({v: best for v in members if v != best})

    if allow_typos:
        settled: dict[str, int] = {}
        for value, n in counts.items():
            target = mapping.get(value, value)
            settled[target] = settled.get(target, 0) + int(n)
        common = [(other, m) for other, m in settled.items() if m >= 10]
        for value, n in settled.items():
            if value in known:
                continue
            matches = [
                other for other, m in common
                if n <= max(1, 0.02 * m) and _is_typo(value, other)
            ]
            if len(matches) == 1:
                typos[value] = matches[0]
    return mapping, typos


def _agreed_corrections(df, kinds, advice, known=None):
    """Check the AI's corrections against the data and keep related columns in step.

    A team renamed in 'home_team' must also be renamed in 'winner', so each accepted
    correction applies to every column that draws on the same set of values.
    """
    values = {
        c: set(df[c].dropna().astype(str))
        for c, k in kinds.items() if k in LABEL_KINDS and _is_text(df[c])
    }
    agreed = {c: {} for c in values}
    ignored = {}
    for column, item in advice.items():
        for old, new in (item.get("corrections") or {}).items():
            mine = values.get(column, set())
            related = [
                c for c, other in values.items() if c == column or (
                    kinds[c] == kinds[column]
                    and len(mine & other) >= max(3, 0.5 * min(len(mine), len(other)))
                )
            ] if old in mine and new in mine and old != new \
                and old not in (known or {}).get(column, ()) else []
            clash = any(
                agreed[c].get(old, new) != new or new in agreed[c] or old in agreed[c].values()
                for c in related
            )
            if not related or clash:
                ignored[column] = ignored.get(column, 0) + 1
                continue
            for c in related:
                if old in values[c]:
                    agreed[c][old] = new
    return agreed, ignored


def _standardise_categories(df, kinds, plan, audit, notes):
    explicit = {normalize_name(k): v for k, v in (plan.get("category_mappings") or {}).items()}
    recipe = plan.get("recipe_corrections") or {}
    known = plan.get("recipe_spellings") or {}

    mapped = df.copy()
    for mappings in (explicit, recipe):
        for column, mapping in mappings.items():
            if column in mapped and _is_text(mapped[column]):
                mapped[column] = map_strings(
                    mapped[column], lambda v, mapping=mapping: mapping.get(v, v))
    agreed, ignored = _agreed_corrections(mapped, kinds, plan.get("column_advice", {}), known)

    for column, kind in kinds.items():
        if not _is_text(df[column]):
            continue

        def apply(mapping, action, reason, risk="low", column=column):
            before = df[column]
            after = map_strings(before, lambda v: mapping.get(v, v))
            hit = before.notna() & (before.astype(str) != after.astype(str))
            audit.step("Consistency", action, int(hit.sum()), reason, column, risk)
            audit.change(column, before[hit], after[hit], action)
            df[column] = after

        if explicit.get(column):
            apply(explicit[column], "Applied your category mapping", "Set in the configuration.")

        if recipe.get(column):
            apply(recipe[column], "Applied corrections from the recipe",
                  "You approved these for an earlier file.")

        if ignored.get(column):
            notes.append(f"Ignored {_plural(ignored[column], 'AI correction')} for '{column}' "
                         "that did not fit the existing values.")
        if agreed.get(column):
            apply(agreed[column], "Merged values the AI matched",
                  "The AI judged these to mean the same thing.", "medium")

        if kind in LABEL_KINDS:
            mapping, typos = _category_mapping(
                df[column], kind, not plan.get("cautious"), known.get(column, ()))
            if mapping:
                apply(mapping, "Merged spelling variants",
                      "Differed only in capitals, spaces, punctuation or abbreviation.")
            if typos:
                pairs = ", ".join(f"{a} to {b}" for a, b in list(typos.items())[:3])
                apply(typos, "Corrected likely typos",
                      f"Rare values one letter from a common one ({pairs}).", "medium")

        if kind in {"person_name", "place"}:
            values = df[column].dropna().astype(str)
            if len(values) and values.map(str.istitle).mean() >= 0.6:
                fix = {
                    v: v.title() for v in values.unique()
                    if len(v) > 3 and "'" not in v and (v.islower() or v.isupper())
                }
                apply(fix, "Fixed capital letters", "Most of the column uses Title Case.")
    return df


# =========================================================
# 4. VALIDITY
# =========================================================

def _clear_invalid_numbers(df, kinds, plan, audit):
    for column, kind in kinds.items():
        if kind != "numeric" or not pd.api.types.is_numeric_dtype(df[column]):
            continue
        series = df[column].astype(float)
        present = series.dropna()
        if len(present) < 5:
            continue

        q1, median, q3 = present.quantile([0.25, 0.5, 0.75])
        spread = max(q3 - q1, abs(median) * 0.1, 1e-9)
        placeholder = series.isin(_SENTINELS) & ((series - median).abs() > 10 * spread)
        reasons = [(placeholder, "Cleared placeholder numbers",
                    "Codes such as -999 or 99999 stand in for missing data.")]

        if "age" in name_tokens(column):
            impossible = (series < 0) | (series > 120)
            reasons.append((impossible & ~placeholder, "Cleared impossible ages",
                            "A person's age must be between 0 and 120."))

        for mask, action, reason in reasons:
            # A value this common is part of the data, not a mistake.
            if mask.any() and mask.sum() <= 0.3 * len(present):
                audit.step("Validity", action, int(mask.sum()), reason, column, "medium")
                audit.change(column, series[mask], series[mask] * np.nan, action)
                series = series.mask(mask)
        df[column] = series

    for raw, bounds in (plan.get("numeric_ranges") or {}).items():
        column = normalize_name(raw)
        if column in df and pd.api.types.is_numeric_dtype(df[column]):
            before = df[column].astype(float)
            after = before.clip(bounds.get("min"), bounds.get("max"))
            hit = before.notna() & (before != after)
            audit.step("Validity", "Limited values to your range", int(hit.sum()),
                       "Set in the configuration.", column, "medium")
            audit.change(column, before[hit], after[hit], "Outside the configured range")
            df[column] = after
    return df


# =========================================================
# 6. RECOVERY FROM OTHER COLUMNS
# =========================================================

def find_relationships(df, kinds) -> list[dict]:
    """Find exact arithmetic between columns: c = a x b, or c = a + b."""
    columns = [
        c for c, k in kinds.items()
        if k == "numeric" and c in df and pd.api.types.is_numeric_dtype(df[c])
        and df[c].nunique() > 1
    ][:MAX_RELATION_COLUMNS]
    if len(columns) < 3:
        return []

    sample = df[columns].astype(float)
    if len(sample) > SAMPLE_ROWS:
        sample = sample.sample(SAMPLE_ROWS, random_state=0)
    data = {c: sample[c].to_numpy() for c in columns}

    found = []
    for c in columns:
        for i, a in enumerate(columns):
            for b in columns[i + 1:]:
                if c in (a, b):
                    continue
                complete = ~(np.isnan(data[a]) | np.isnan(data[b]) | np.isnan(data[c]))
                n = int(complete.sum())
                if n < 5:
                    continue
                x, y, z = data[a][complete], data[b][complete], data[c][complete]
                for sign, value, neutral in (("×", x * y, 1.0), ("+", x + y, 0.0)):
                    # Multiplying by 1 or adding 0 would match without meaning anything.
                    telling = (x != neutral) & (y != neutral)
                    small = n < 10 or telling.sum() < 8
                    if small:
                        # With few rows, accept only a perfect match on varied examples.
                        useful = telling & (z != 0)
                        examples = set(zip(x[useful], y[useful]))
                        if len(examples) < 4 or len(np.unique(z[useful])) < 4:
                            continue
                    if sign == "×" and np.mean(z != 0) < 0.5:
                        continue
                    match = np.abs(value - z) <= np.maximum(0.011, np.abs(z) * 1e-6)
                    needed = 1.0 if small else 0.97
                    if min(match.mean(), match[telling].mean()) >= needed and len(np.unique(z)) > 2:
                        found.append({"result": c, "a": a, "b": b, "op": sign,
                                      "rows_checked": n, "rows_matching": int(match.sum())})
    return found


def _fill(df, column, values: pd.Series, action, reason, audit, tally, risk="low",
          stage="Recovery"):
    target = df[column].isna() & values.notna()
    if not target.any():
        return 0
    before = df.loc[target, column]
    filled = values[target]
    if not _is_text(df[column]):
        filled = filled.astype(df[column].dtype, errors="ignore")
    df.loc[target, column] = filled
    audit.step(stage, action, int(target.sum()), reason, column, risk)
    audit.change(column, before, filled, reason)
    tally.setdefault(column, set()).update(df.index[target])
    return int(target.sum())


def _recover_by_arithmetic(df, relationships, audit, tally, estimated=False):
    total = 0
    for rel in relationships:
        a, b, c = rel["a"], rel["b"], rel["result"]
        proof = (f"{c} = {a} {rel['op']} {b} held in {rel['rows_matching']:,} of "
                 f"{rel['rows_checked']:,} complete rows checked.")
        A, B, C = (df[x].astype(float) for x in (a, b, c))
        if rel["op"] == "×":
            options = ((c, A * B), (a, C / B.where(B != 0)), (b, C / A.where(A != 0)))
        else:
            options = ((c, A + B), (a, C - B), (b, C - A))
        for column, values in options:
            present = df[column].dropna().astype(float)
            whole = len(present) and np.allclose(present, present.round())
            if whole:
                # A quantity of 2.37 would show that some input was wrong.
                near = (values - values.round()).abs() < 1e-6
                values = values.round().where(near)
            else:
                values = values.round(6)
            if estimated:
                total += _fill(df, column, values, "Calculated from an estimate",
                               f"Keeps {c} = {a} {rel['op']} {b} true after estimating.",
                               audit, tally, "medium", "Estimation")
            else:
                total += _fill(df, column, values, "Calculated missing values", proof,
                               audit, tally)
    return total


def _estimate_known_pairs(df, relationships, audit, estimated):
    """When both inputs of a formula are missing, reuse the pair seen most often
    with the same result, so the estimate is a combination that really occurs."""
    for rel in relationships:
        a, b, c = rel["a"], rel["b"], rel["result"]
        gaps = df[a].isna() & df[b].isna() & df[c].notna()
        if not gaps.any():
            continue
        known = df[[a, b, c]].dropna().astype(float).round(6)
        value = known[a] * known[b] if rel["op"] == "×" else known[a] + known[b]
        known = known[(value - known[c]).abs() <= 0.011]
        pairs = (
            known.value_counts().rename("n").reset_index()
            .sort_values(["n", a, b], ascending=False, kind="stable")
            .drop_duplicates(c).set_index(c)
        )
        results = df[c].astype(float).round(6).where(gaps)
        for column in (a, b):
            _fill(df, column, results.map(pairs[column]), "Estimated from similar rows",
                  f"Most common {a} and {b} among rows with the same {c}.",
                  audit, estimated, "medium", "Estimation")


def find_meaningful_blanks(df, kinds) -> dict[str, str]:
    """Find columns that are blank for a reason, such as "how was the player out"
    when nobody was out. Filling those would invent facts.
    """
    sources = [
        c for c, k in kinds.items()
        if c in df and k in LABEL_KINDS | {"numeric", "boolean"} and 2 <= df[c].nunique() <= 50
    ]
    codes = {}
    for source in sources:
        numbers, values = _codes(df[source])
        # One extra slot collects the blanks, and is then left out.
        codes[source] = (numbers, np.bincount(numbers + 1, minlength=len(values) + 1)[1:])

    found = {}
    for target in df.columns:
        blank = df[target].isna()
        gaps, rate = int(blank.sum()), float(blank.mean())
        if gaps < 3 or rate == 1:
            continue
        empty = blank.to_numpy()
        clearest = 0.5
        for source in sources:
            if source == target:
                continue
            numbers, size = codes[source]
            blanks = np.bincount(numbers[empty] + 1, minlength=len(size) + 1)[1:]
            explained = blanks.sum()
            if explained < 0.8 * gaps:
                continue
            always = (blanks / size >= 0.95) & (size * math.log(rate) < math.log(1e-6))
            if not always.any() or always.all() or blanks[always].sum() < 0.9 * explained:
                continue
            # The other rows must mostly have a value, or this explains nothing.
            elsewhere = blanks[~always].sum() / size[~always].sum()
            if elsewhere < clearest:
                clearest = elsewhere
                rows = np.append(always, False)[numbers]
                names = df[source][rows].groupby(df[source][rows], observed=True).size().index
                values = ", ".join(
                    f"{v:g}" if isinstance(v, float) else str(v) for v in names[:3]
                )
                found[target] = (
                    f"Blank when {source} is {values}, so it probably does not apply there."
                )
    return found


def _recover_by_lookup(df, kinds, audit, tally, skip=()):
    """Fill gaps where one column's value always goes with another's.

    A rule counts only if it is consistent and far too regular to be chance.
    """
    usable = [
        c for c, k in kinds.items()
        if c in df and k in LABEL_KINDS | {"numeric", "identifier", "boolean"}
        and 1 < df[c].nunique() <= 1_000
    ][:30]
    codes = {c: _codes(df[c]) for c in usable}
    total = 0
    for target in usable:
        if target in skip:
            continue
        goal, answers = codes[target]
        if (goal >= 0).all() or len(answers) > 200:
            continue
        frequency = np.bincount(goal[goal >= 0], minlength=len(answers)) / (goal >= 0).sum()
        rarity = np.log(frequency.clip(1e-12, 1 - 1e-12))
        for source in usable:
            given, keys = codes[source]
            if source == target or not ((goal < 0) & (given >= 0)).any():
                continue
            both = (goal >= 0) & (given >= 0)
            table = np.bincount(
                given[both].astype(np.int64) * len(answers) + goal[both],
                minlength=len(keys) * len(answers),
            ).reshape(len(keys), len(answers))
            support = table.sum(axis=1)
            best = table.argmax(axis=1)
            agreeing = table.max(axis=1)
            usual = support > 0
            # If most rows for this value are blank, the blank is the pattern.
            rows = np.bincount(given[given >= 0], minlength=len(keys))
            regular = support >= 2
            fixed = regular.sum() >= 5 and (agreeing == support)[regular].mean() >= 0.9
            # A venue has one city, however often the city was left out.
            if not fixed:
                usual &= support >= 0.5 * rows
            rules = (
                usual & (support >= 5) & (agreeing / np.maximum(support, 1) >= 0.995)
                & (support * rarity[best] < math.log(1e-6))
            )
            if not rules.any():
                continue
            values = df[source].map(dict(zip(keys[rules], answers[best[rules]])))
            filled = _fill(
                df, target, values, "Recovered from a linked column",
                f"Each matching {source} always has the same {target}.", audit, tally,
            )
            if filled:
                total += filled
                gained = np.append(rules, False)[given] & (goal < 0)
                goal = np.where(gained, best[given], goal)
                codes[target] = (goal, answers)
    return total


# =========================================================
# 7. ESTIMATION
# =========================================================

def _best_group(df, target, kinds):
    """Find the category that best explains a numeric column."""
    values = df[target].astype(float).to_numpy()
    filled = ~np.isnan(values)
    best, score = None, 0.2
    for column, kind in kinds.items():
        if column == target or kind not in LABEL_KINDS or column not in df:
            continue
        numbers, groups = _codes(df[column])
        if not 2 <= len(groups) <= 50:
            continue
        # Compare like with like: only rows where the category is known.
        rows = filled & (numbers >= 0)
        known, group = values[rows], numbers[rows]
        count = np.bincount(group, minlength=len(groups))
        if (count >= 5).mean() < 0.8:
            continue
        overall = ((known - known.mean()) ** 2).sum()
        if not overall:
            continue
        means = np.bincount(group, known, minlength=len(groups)) / np.maximum(count, 1)
        explained = 1 - ((known - means[group]) ** 2).sum() / overall
        if explained > score:
            best, score = column, explained
    return best, score


def _apply_strategy(df, column, strategy, constant, audit, tally):
    series = df[column]
    if isinstance(strategy, dict):
        constant, strategy = strategy.get("value", constant), strategy.get("strategy", "preserve")
    if strategy == "drop_rows":
        gone = series.isna()
        audit.step("Estimation", "Removed rows with a blank here", int(gone.sum()),
                   "Set in the configuration.", column, "medium")
        return df.loc[~gone]
    if strategy == "drop_column":
        audit.step("Estimation", "Removed column", 1, "Set in the configuration.", column, "medium")
        return df.drop(columns=[column])

    numeric = pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)
    value = None
    if strategy == "constant":
        value = constant
    elif strategy in {"mean", "median"} and numeric:
        value = getattr(series, strategy)()
    elif strategy == "mode" and series.notna().any():
        value = series.mode().iloc[0]
    if value is not None:
        values = pd.Series([value] * len(df), index=df.index)
    elif strategy in {"ffill", "bfill"}:
        values = getattr(series, strategy)()
    elif strategy == "interpolate" and numeric:
        values = series.astype(float).interpolate(limit_area="inside")
    elif strategy in {"preserve", "mean", "median", "mode", "interpolate", "constant"}:
        return df
    else:
        raise ValueError(f"Unsupported missing strategy {strategy!r} for {column!r}")
    _fill(df, column, values, f"Filled gaps ({strategy})", "Set in the configuration.",
          audit, tally, "medium", "Estimation")
    return df


def _estimate_gaps(df, kinds, plan, audit, estimated, labelled, relationships, skip=()):
    strategies = {normalize_name(k): v for k, v in (plan.get("missing_strategies") or {}).items()}
    default = plan.get("default_missing_strategy", "preserve")
    smart = plan.get("gap_filling", "smart") == "smart" and not plan.get("cautious")

    if smart:
        advice = plan.get("column_advice", {})
        _estimate_known_pairs(df, [
            rel for rel in relationships
            if not any(
                c in skip or c in strategies or default != "preserve"
                or advice.get(c, {}).get("missing") == "leave_blank"
                for c in (rel["a"], rel["b"])
            )
        ], audit, estimated)

    # Estimate the inputs of a formula first, then calculate its result.
    results = {rel["result"] for rel in relationships}
    for column in sorted(df.columns, key=lambda c: c in results):
        gaps = int(df[column].isna().sum())
        if not gaps:
            continue
        chosen = strategies.get(column, default if default != "preserve" else None)
        if chosen is not None:
            df = _apply_strategy(df, column, chosen, plan.get("missing_constant_value"),
                                 audit, estimated)
            continue
        if not smart or column in skip:
            continue

        kind, share = kinds.get(column, "text"), gaps / len(df)
        advice = plan.get("column_advice", {}).get(column, {}).get("missing")
        # The label Unknown is not a made-up value, so categories still get it.
        if advice == "leave_blank" and kind not in LABEL_KINDS:
            continue

        if kind == "numeric" and share <= 0.6 and df[column].notna().sum() >= 5:
            series = df[column].astype(float)
            middle = pd.Series(series.median(), index=df.index)
            group, power = _best_group(df, column, kinds)
            reason = "Typical (median) value of the column."
            if group:
                by_group = series.groupby(df[group], observed=True).transform("median")
                middle = by_group.reindex(df.index).fillna(middle)
                reason = (f"Typical (median) value for the same {group}, which explains "
                          f"{power:.0%} of the differences.")
            present = series.dropna()
            if np.allclose(present, present.round()):
                middle = middle.round()
            _fill(df, column, middle, "Estimated missing numbers", reason, audit,
                  estimated, "medium", "Estimation")
            _recover_by_arithmetic(df, relationships, audit, estimated, estimated=True)

        elif kind == "date":
            series = df[column]
            order = series.dropna()
            if len(order) >= 10 and (order.array[1:] >= order.array[:-1]).mean() >= 0.98:
                before, after = series.ffill(), series.bfill()
                close = (after - before) <= pd.Timedelta("1D")
                _fill(df, column, before.where(close), "Estimated missing dates",
                      "Rows are in date order and the dates on both sides agree within a day.",
                      audit, estimated, "medium", "Estimation")

        elif kind in LABEL_KINDS and share <= 0.6:
            shares = df[column].value_counts(normalize=True)
            if advice != "leave_blank" and share <= 0.05 and \
                    len(shares) and shares.iloc[0] >= 0.8:
                value = shares.index[0]
                reason = f"{shares.iloc[0]:.0%} of rows have this value."
                action = "Filled with the usual value"
            else:
                value, action = "Unknown", "Labelled missing categories as Unknown"
                reason = "No value is likely enough to assume, so the gap is labelled."
            _fill(df, column, pd.Series([value] * len(df), index=df.index), action, reason,
                  audit, labelled if value == "Unknown" else estimated,
                  "low" if value == "Unknown" else "medium", "Estimation")
    return df


def describe(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Tidy a copy and say what each column holds, without repairing anything."""
    out = df.copy().reset_index(drop=True)
    out.columns = unique_names(out.columns)
    out = _clean_structure(out, {}, Audit())
    return out, {c: _infer_kind(out[c], c) for c in out.columns}


# =========================================================
# MAIN ENTRY POINT
# =========================================================

def auto_clean(df: pd.DataFrame, plan: dict | None = None):
    """Clean a table. Returns (cleaned dataframe, audit dictionary)."""
    plan = dict(plan or {})
    plan["column_advice"] = {
        normalize_name(k): v for k, v in (plan.get("column_advice") or {}).items()
    }
    audit, notes = Audit(), []
    rows_before, columns_before = df.shape

    out = df.copy().reset_index(drop=True)
    old_names = [str(c) for c in out.columns]
    out.columns = unique_names(out.columns)
    renamed = sum(a != b for a, b in zip(old_names, out.columns))
    audit.step("Structure", "Standardised column names", renamed,
               "Names now use lower case with underscores.")

    out = _clean_structure(out, plan, audit).copy()
    if out.empty:
        raise ValueError("The file has no usable rows: every row was blank.")

    kinds = _kinds(out, plan, notes)
    out = _convert_types(out, kinds, plan, audit, notes)
    out = _standardise_categories(out, kinds, plan, audit, notes)
    out = _clear_invalid_numbers(out, kinds, plan, audit)

    if plan.get("drop_exact_duplicates", True):
        subset = [normalize_name(c) for c in plan.get("duplicate_subset") or []]
        subset = [c for c in subset if c in out.columns] or None
        repeated = out.duplicated(subset=subset, keep=plan.get("duplicate_keep", "first"))
        audit.step("Duplicates", "Removed duplicate rows", int(repeated.sum()),
                   "Every value matched another row." if not subset
                   else "Matched another row on: " + ", ".join(subset) + ".")
        out = out.loc[~repeated].copy()

    missing_found = int(out.isna().sum().sum())
    recovered: dict[str, set] = {}
    estimated: dict[str, set] = {}
    labelled: dict[str, set] = {}
    relationships = find_relationships(out, kinds)
    by_design = find_meaningful_blanks(out, kinds)
    for _ in range(4):
        filled = _recover_by_arithmetic(out, relationships, audit, recovered)
        filled += _recover_by_lookup(out, kinds, audit, recovered, by_design)
        if not filled:
            break
    out = _estimate_gaps(
        out, kinds, plan, audit, estimated, labelled, relationships, by_design
    ).copy()

    if plan.get("leftover_rows") == "drop":
        blank = out.isna().any(axis=1)
        if blank.all():
            notes.append("Kept rows with blanks, because removing them would leave nothing.")
        else:
            audit.step("Estimation", "Removed rows that still had blanks", int(blank.sum()),
                       "You chose to remove rows that could not be completed.", risk="medium")
            out = out.loc[~blank].copy()

    if plan.get("drop_constant_columns"):
        same = [c for c in out if out[c].nunique(dropna=False) <= 1]
        audit.step("Structure", "Removed constant columns", len(same),
                   "Set in the configuration.")
        out = out.drop(columns=same)

    # Whole numbers read better as 5 than 5.0.
    for column in out.columns:
        if pd.api.types.is_float_dtype(out[column]):
            present = out[column].dropna()
            if len(present) and (present.abs() < 2 ** 53).all() and (present % 1 == 0).all():
                out[column] = out[column].astype("Int64")

    leftovers = []
    for column in out.columns:
        gaps = int(out[column].isna().sum())
        if gaps:
            kind = kinds.get(column, "text")
            if column in by_design:
                why = by_design[column]
            elif gaps > 0.6 * len(out):
                why = "Most rows are blank, so it probably applies to only some of them."
            elif kind in FREE_TEXT | {"date", "boolean"}:
                why = "Cannot be worked out from the other columns. Check the source."
            elif plan.get("gap_filling", "smart") != "smart":
                why = "Estimates are switched off."
            else:
                why = "Too little data to estimate safely."
            leftovers.append({"column": column, "blank": gaps, "why": why})

    position = pd.Series(range(len(out)), index=out.index)
    kept = set(out.index)
    touched = set().union(*recovered.values(), *estimated.values(), *labelled.values()) & kept

    def count(cells):
        return sum(len(rows & kept) for c, rows in cells.items() if c in out)

    summary = {
        "action": "summary",
        "rows_before": rows_before, "rows_after": len(out),
        "columns_before": columns_before, "columns_after": len(out.columns),
        "missing_found": missing_found,
        "recovered": count(recovered), "estimated": count(estimated),
        "labelled": count(labelled),
        "missing_cells_after": int(out.isna().sum().sum()),
    }
    details = {
        "mode": "auto",
        "steps": audit.steps + [summary],
        "summary": summary,
        "kinds": {c: k for c, k in kinds.items() if c in out},
        "relationships": relationships,
        "leftovers": leftovers,
        "meaningful_blanks": by_design,
        "notes": notes,
        "filled_rows": sorted(int(position[i]) for i in touched),
        "changes": audit.changes(),
    }
    return out.reset_index(drop=True), details

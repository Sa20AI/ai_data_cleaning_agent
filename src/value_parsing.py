"""Strict parsers for numbers, dates and column meaning.

Every parser returns "no result" when a value is not clearly what it is being
parsed as. Guessing here would silently turn text such as "2 to 5" into 25.
"""

from __future__ import annotations

import re
from datetime import datetime

import numpy as np
import pandas as pd


# Text that means "no value was recorded".
NULL_TOKENS = {
    "", "na", "n/a", "n.a.", "n.a", "#n/a", "#na", "nan", "nat", "<na>",
    "none", "null", "nil", "#null!", "missing", "unknown", "undefined",
    "not available", "not provided", "not specified", "(blank)", "tbd", "tba",
    "error", "#error", "#error!", "#value!", "#ref!", "#div/0!", "#name?",
    "#num!", "-", "--", "---", "?", "??", "???", ".",
}

_CURRENCY = (
    r"(?:[$€£¥₹]|(?:US|A|C|S|HK)\$|R\$|\b(?:USD|EUR|GBP|INR|JPY|AUD|CAD|CHF|CNY)\b|\bRs\.?)"
)

_NUMBER = re.compile(
    rf"^(?P<open>\()?\s*(?P<sign1>[-+−])?\s*(?P<cur1>{_CURRENCY})?\s*"
    rf"(?P<sign2>[-+−])?\s*(?P<num>\d[\d,.\u00a0' ]*|\.\d+)(?P<exp>[eE][-+]?\d+)?"
    rf"\s*(?P<pct>%)?\s*(?P<cur2>{_CURRENCY})?\s*(?P<unit>[A-Za-z°]{{1,12}}\.?)?"
    rf"\s*(?P<close>\))?$",
    re.IGNORECASE,
)

_SIMPLE_NUMBER = re.compile(r"[-+]?\d+\.?\d*")
_COMMA_DECIMAL = re.compile(r"\d\.\d{3},\d+|(?<![\d,.])\d+,\d{1,2}(?!\d)(?![,.])")
_DOT_DECIMAL = re.compile(r"\d,\d{3}\.\d+|(?<![\d,.])\d+\.\d{1,2}(?!\d)(?![,.])")

_WORDS = {
    word: value for value, word in enumerate(
        "zero one two three four five six seven eight nine ten eleven twelve "
        "thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
    )
}
_TENS = {
    word: (i + 2) * 10 for i, word in enumerate(
        "twenty thirty forty fifty sixty seventy eighty ninety".split()
    )
}


# =========================================================
# COLUMN MEANING FROM ITS NAME
# =========================================================

def name_tokens(name) -> list[str]:
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", str(name))
    return [t for t in re.split(r"[\W_]+", text.lower()) if t]


_ID_LAST = {
    "uuid", "guid", "sku", "isbn", "code", "zip", "zipcode", "postcode",
    "pincode", "ssn", "barcode", "ean", "upc", "vin", "iban",
}
_NON_NEGATIVE = {
    "quantity", "qty", "price", "amount", "total", "spent", "cost", "salary",
    "age", "count", "stock", "units", "weight", "height", "distance",
    "duration", "rating", "wage", "income", "revenue", "fare", "area",
}
_MAY_BE_NEGATIVE = {
    "net", "balance", "change", "diff", "difference", "delta", "profit",
    "loss", "margin", "refund", "adjustment", "growth", "return", "returns",
    "lat", "latitude", "lon", "longitude", "temperature",
}


def name_role(name) -> str:
    """Best guess at meaning using whole words, so 'estimate' is not a date."""
    tokens = name_tokens(name)
    words = set(tokens)

    if not tokens:
        return "unknown"
    if words & {"email", "mail"}:
        return "email"
    if words & {"phone", "mobile", "telephone", "tel", "fax"}:
        return "phone"
    if words & {"url", "website", "link", "homepage"}:
        return "url"
    if (
        "id" in words or tokens[-1] in _ID_LAST
        or ({"postal", "account", "invoice", "passport"} & words
            and tokens[-1] in {"code", "number", "no"})
    ):
        return "identifier"
    if words & {"date", "datetime", "timestamp", "dob", "birthday"} or (
        tokens[-1] == "at" and len(tokens) > 1
    ):
        return "date"
    if words & {"address", "street", "description", "comment", "comments",
                "notes", "note", "remarks", "review", "message"}:
        return "text"
    if "name" in words and not words & {"product", "item", "category",
                                        "company", "brand", "store", "team"}:
        return "person_name"
    if words & {"gender", "sex"}:
        return "gender"
    if words & {"country", "nation", "nationality"}:
        return "country"
    if words & {"city", "town", "state", "region", "province", "district"}:
        return "place"
    if words & {"status", "category", "type", "department", "dept", "segment",
                "method", "class", "grade", "level", "group", "channel"}:
        return "category"
    return "unknown"


def cannot_be_negative(name) -> bool:
    words = set(name_tokens(name))
    return bool(words & _NON_NEGATIVE) and not words & _MAY_BE_NEGATIVE


# =========================================================
# NUMBERS
# =========================================================

def _plain_number(text: str, decimal: str) -> float | None:
    text = re.sub(r"[\u00a0' ]", " ", text).strip()
    group = "." if decimal == "," else ","
    dec, grp = re.escape(decimal), re.escape(group)

    if re.fullmatch(rf"\d+(?:{dec}\d*)?|{dec}\d+", text):
        pass
    # 1,234,567 and the Indian style 12,34,567.
    elif re.fullmatch(rf"\d{{1,3}}(?:{grp}\d{{2,3}})*{grp}\d{{3}}(?:{dec}\d*)?", text):
        text = text.replace(group, "")
    elif re.fullmatch(rf"\d{{1,3}}(?: \d{{3}})+(?:{dec}\d*)?", text):
        text = text.replace(" ", "")
    else:
        return None
    return float(text.replace(decimal, "."))


def _word_number(text: str) -> float | None:
    parts = re.split(r"[\s-]+", text.lower().strip())
    if len(parts) == 1:
        value = _WORDS.get(parts[0], _TENS.get(parts[0]))
        return None if value is None else float(value)
    if len(parts) == 2 and parts[0] in _TENS and 0 < _WORDS.get(parts[1], 0) < 10:
        return float(_TENS[parts[0]] + _WORDS[parts[1]])
    return None


def parse_number(value, decimal: str = ".") -> tuple[float | None, str]:
    """Return (number, unit). The number is None when the text is not one."""
    if isinstance(value, (bool, np.bool_)):
        return None, ""
    if isinstance(value, (int, float, np.number)):
        return (None, "") if pd.isna(value) else (float(value), "")

    text = str(value).strip()
    # Most numbers need no interpretation, so skip the full pattern for them.
    if decimal == "." and _SIMPLE_NUMBER.fullmatch(text):
        number = float(text)
        return (number if np.isfinite(number) else None), ""
    match = _NUMBER.match(text)
    if not match:
        return _word_number(text), ""

    parts = match.groupdict()
    if bool(parts["open"]) != bool(parts["close"]):
        return None, ""
    if parts["sign1"] and parts["sign2"]:
        return None, ""

    number = _plain_number(parts["num"], decimal)
    if number is None:
        return None, ""
    if parts["exp"]:
        number *= 10.0 ** int(parts["exp"][1:])

    unit = (parts["unit"] or "").lower().rstrip(".")
    has_currency = bool(parts["cur1"] or parts["cur2"])
    if unit == "k":
        number, unit = number * 1_000, ""
    elif has_currency and unit in {"m", "mn"}:
        number, unit = number * 1_000_000, ""
    elif has_currency and unit in {"b", "bn"}:
        number, unit = number * 1_000_000_000, ""

    negative = parts["open"] or (parts["sign1"] or parts["sign2"]) in {"-", "−"}
    if not np.isfinite(number):
        return None, ""
    return (-number if negative else number), unit


def detect_decimal(values) -> str:
    """Decide between 1,234.56 and 1.234,56 from values that settle it."""
    comma = dot = 0
    for value in values:
        text = str(value)
        if "," in text and _COMMA_DECIMAL.search(text):
            comma += 1
        elif "." in text and _DOT_DECIMAL.search(text):
            dot += 1
    return "," if comma > dot else "."


def parse_number_values(values, decimal: str | None = None) -> dict:
    """Parse distinct values together, allowing one shared unit such as 'kg'."""
    values = list(values)
    decimal = decimal or detect_decimal(values)
    parsed = {value: parse_number(value, decimal) for value in values}

    units: dict[str, int] = {}
    for _, unit in parsed.values():
        if unit:
            base = unit[:-1] if unit.endswith("s") and len(unit) > 2 else unit
            units[base] = units.get(base, 0) + 1

    # "fifty" is a believable age, but not a salary in a column of thousands.
    digits = [abs(n) for v, (n, _) in parsed.items()
              if n is not None and re.search(r"\d", str(v))]
    if digits and np.median(digits) > 1_000:
        parsed = {
            v: (n if re.search(r"\d", str(v)) else None, unit)
            for v, (n, unit) in parsed.items()
        }

    # "5 kg" next to "5 lb" is not one measurement, so neither is accepted.
    mixed = len(units) > 1
    return {
        value: (None if number is None or (unit and mixed) else number)
        for value, (number, unit) in parsed.items()
    }


# =========================================================
# DATES
# =========================================================

_YMD = re.compile(r"^(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})(?:[T ]+(.+))?$")
_DMY = re.compile(r"^(\d{1,2})[-/.](\d{1,2})[-/.](\d{4}|\d{2})(?:[T ,]+(.+))?$")
_MONTH = re.compile(
    r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\b", re.IGNORECASE
)
_COMPACT = re.compile(r"^(?:19|20)\d{6}$")


def looks_like_date(value) -> bool:
    if isinstance(value, (datetime, pd.Timestamp)):
        return True
    text = str(value).strip()
    if _YMD.match(text) or _DMY.match(text):
        return True
    return bool(_MONTH.search(text) and re.search(r"\d{4}|\d{1,2}[-/ ]", text)
                and len(text) <= 40)


def detect_dayfirst(values, default: bool = False) -> tuple[bool, bool]:
    """Return (dayfirst, proven) using dates where only one order is possible."""
    day = month = 0
    for value in values:
        match = _DMY.match(str(value).strip())
        if match:
            first, second = int(match[1]), int(match[2])
            day += first > 12 >= second
            month += second > 12 >= first
    if day == month:
        return default, False
    return day > month, True


def dayfirst_that_fits(values) -> bool | None:
    """Choose the day/month order that keeps unclear dates within the clear ones.

    Returns None when the clear dates do not favour either order.
    """
    clear, unclear = [], []
    for value in values:
        day, month = parse_date(value, True), parse_date(value, False)
        if day is None or month is None:
            continue
        if day == month:
            clear.append(day)
        else:
            unclear.append((day, month))
    if len(clear) < 5 or not unclear:
        return None
    first, last = min(clear), max(clear)
    as_day = sum(first <= day <= last for day, _ in unclear)
    as_month = sum(first <= month <= last for _, month in unclear)
    return None if as_day == as_month else as_day > as_month


def _timestamp(value) -> pd.Timestamp | None:
    try:
        stamp = pd.Timestamp(value)
    except (ValueError, TypeError, OverflowError):
        return None
    if stamp is pd.NaT:
        return None
    if stamp.tzinfo is not None:
        stamp = stamp.tz_convert("UTC").tz_localize(None)
    return stamp


def parse_date(value, dayfirst: bool = False, excel_serial: bool = False):
    if isinstance(value, (datetime, pd.Timestamp)):
        return _timestamp(value)
    if excel_serial:
        number, unit = parse_number(value)
        if number is not None and not unit and 10_000 <= number <= 80_000:
            return pd.Timestamp("1899-12-30") + pd.Timedelta(f"{round(number * 86_400)}s")

    text = str(value).strip()
    match = _YMD.match(text)
    if match:
        year, month, day, rest = int(match[1]), int(match[2]), int(match[3]), match[4]
    else:
        match = _DMY.match(text)
        if match:
            first, second, year = int(match[1]), int(match[2]), int(match[3])
            rest = match[4]
            if len(match[3]) == 2:
                year += 2000 if year <= (datetime.now().year % 100) + 5 else 1900
            if first > 12:
                day, month = first, second
            elif second > 12:
                month, day = first, second
            else:
                day, month = (first, second) if dayfirst else (second, first)
        elif _COMPACT.match(text):
            year, month, day, rest = int(text[:4]), int(text[4:6]), int(text[6:]), None
        elif _MONTH.search(text) and re.search(r"\d{4}|'\d{2}|\d{2}$", text):
            return _timestamp(re.sub(r"(\d)(st|nd|rd|th)\b", r"\1", text))
        else:
            return None

    return _timestamp(f"{year:04d}-{month:02d}-{day:02d}" + (f" {rest}" if rest else ""))

import hashlib
import io
import json
import uuid
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from src.ai_provider import current_provider
from src.agent import run_pipeline
from src.approval import PENDING, group_anomalies
from src.connectors import load_source, read_table
from src.publishing import publish, remember
from src.quality_comparison import compare_quality
from src.quality_metrics import calculate_quality_metrics
from src.recipes import apply_recipe, find_recipe, load_recipe, load_recipes, recall_decisions
from src.session import (
    LONG, csv_bytes, metric_row, reset_state, safe_stem, short_table, summarise_steps,
)


ROOT = Path(__file__).resolve().parent.parent
SAMPLE = ROOT / "data" / "raw" / "dirty_cafe_sales.csv"
EXCEL_ROWS = 200_000
NO_RECIPE = "None"

load_dotenv()


@st.cache_data(show_spinner="Reading the file", max_entries=3)
def load_file(data: bytes, name: str) -> pd.DataFrame:
    return read_table(data, name)


@st.cache_data(show_spinner=False, max_entries=3)
def first_look(digest: str, _df: pd.DataFrame) -> dict:
    return calculate_quality_metrics(_df)


def choose_recipe(name):
    """Use a recipe, or none, and set the choices below to match it."""
    recipe = load_recipe(name) if name else {}
    saved = recipe.get("cleaning", {})
    st.session_state.recipe_name = name
    st.session_state.gap_choice = (
        "Recover only" if saved.get("gap_filling") == "exact" else "Recover and estimate"
    )
    st.session_state.leftover_choice = "Remove" if saved.get("leftover_rows") == "drop" else "Keep"
    st.session_state.use_ai = recipe.get("use_ai", True)


def start_with(raw: pd.DataFrame, name: str, digest: str):
    match = find_recipe(raw.columns, name)
    reset_state(source_name=name, source_hash=digest, raw_df=raw, recipe_match=match)
    choose_recipe(match["name"] if match and match["certain"] else None)


def use_file(data: bytes, name: str):
    # The contents decide, so a changed file with the same name starts afresh.
    digest = hashlib.sha256(data).hexdigest()
    if digest != st.session_state.source_hash or name != st.session_state.source_name:
        raw = load_file(data, name)
        if raw.empty:
            raise ValueError("The file has headings but no rows.")
        start_with(raw, name, digest)


def use_connection(source: dict, name: str, secret: str = ""):
    """Load a database query or web API. The connection details are not kept."""
    try:
        raw = load_source(source)
    except Exception as error:
        message = str(error).splitlines()[0] if str(error) else type(error).__name__
        raise ValueError(message.replace(secret, "***") if secret else message) from None
    if raw.empty:
        raise ValueError("No rows came back.")
    start_with(raw, name.strip(), uuid.uuid4().hex)


def excel_bytes(data: pd.DataFrame) -> bytes:
    buffer = io.BytesIO()
    data.to_excel(buffer, index=False)
    return buffer.getvalue()


st.title("Clean data")

# =========================================================
# 1. CHOOSE A FILE
# =========================================================

place = st.segmented_control(
    "Where is the data?", ["File", "Database", "Web API"], default="File", required=True,
    key="source_choice",
)
try:
    if place == "File":
        uploaded = st.file_uploader("CSV or Excel file", type=["csv", "xlsx", "xls"])
        sample = st.button("Try the sample file", icon=":material/table_view:")
        if uploaded is not None:
            use_file(uploaded.getvalue(), uploaded.name)
        elif sample:
            use_file(SAMPLE.read_bytes(), SAMPLE.name)

    elif place == "Database":
        with st.form("database", border=False):
            name = st.text_input("Name for this dataset", "database_query")
            address = st.text_input(
                "Connection address", type="password",
                placeholder="postgresql+psycopg://user:password@host:5432/database",
                help="Leave this empty to use DATABASE_URL from the .env file. "
                     "Use an account that can only read.",
            )
            query = st.text_area("SELECT query", placeholder="SELECT * FROM customers")
            if st.form_submit_button("Load data", icon=":material/database:"):
                if not name.strip() or not query.strip():
                    raise ValueError("Enter a name and a query.")
                with st.spinner("Running the query"):
                    use_connection({"type": "sql", "url": address.strip(), "query": query},
                                   name, address.strip())

    else:
        with st.form("api", border=False):
            name = st.text_input("Name for this dataset", "api_data")
            address = st.text_input("Web address", placeholder="https://api.example.com/customers")
            records = st.text_input(
                "Where the records are (optional)", placeholder="data.items",
                help="The path to the list of records inside the response.",
            )
            token = st.text_input("Access token (optional)", type="password")
            if st.form_submit_button("Load data", icon=":material/cloud_download:"):
                if not name.strip() or not address.strip().startswith(("https://", "http://")):
                    raise ValueError("Enter a name and an address that starts with https://.")
                headers = {"Authorization": f"Bearer {token.strip()}"} if token.strip() else {}
                with st.spinner("Asking the web API"):
                    use_connection({"type": "api", "url": address.strip(), "headers": headers,
                                    "records_path": records.strip()}, name, token.strip())
except Exception as error:
    reset_state()
    st.error(str(error), title="This data could not be read")

raw_df = st.session_state.raw_df
if raw_df is None:
    st.stop()

st.subheader(st.session_state.source_name)
look = first_look(st.session_state.source_hash, raw_df)
metric_row([
    ("Rows", len(raw_df)),
    ("Columns", len(raw_df.columns)),
    ("Missing values", look["missing_cells"],
     "Includes text such as ERROR, UNKNOWN and N/A."),
    ("Duplicate rows", look["duplicate_rows"]),
])

# =========================================================
# 2. CLEAN
# =========================================================

recipes, damaged = load_recipes()
names = [recipe["name"] for recipe in recipes]
for problem in damaged:
    st.warning(problem, title="A recipe could not be read")
# Leaving this page clears its choices, so they are restored here.
if st.session_state.recipe_name not in [None, *names] or "gap_choice" not in st.session_state:
    choose_recipe(st.session_state.recipe_name if st.session_state.recipe_name in names else None)

match = st.session_state.recipe_match
if match and match["name"] in names and not match["certain"] and not st.session_state.recipe_name:
    st.info(
        f"{match['shared']} of {len(raw_df.columns)} columns match the recipe **{match['name']}**. "
        "Use it to repeat the same settings, spellings and decisions.",
        title="This looks familiar",
    )
    st.button("Use this recipe", on_click=choose_recipe, args=(match["name"],),
              icon=":material/menu_book:")
if names:
    st.session_state.recipe_choice = st.session_state.recipe_name or NO_RECIPE
    st.selectbox(
        "Recipe", [NO_RECIPE, *names], key="recipe_choice",
        on_change=lambda: choose_recipe(
            None if st.session_state.recipe_choice == NO_RECIPE else st.session_state.recipe_choice
        ),
        help="What was learned from an earlier file: column types, spellings, settings and decisions.",
    )
if match and match["name"] == st.session_state.recipe_name:
    changed = [f"{label}: {', '.join(match[key])}." for label, key in
               (("New columns", "new_columns"), ("Missing columns", "missing_columns")) if match[key]]
    if changed:
        st.caption("Compared with the recipe. " + " ".join(changed))

with st.container(horizontal=True, vertical_alignment="bottom"):
    gaps = st.segmented_control(
        "Missing values", ["Recover and estimate", "Recover only"],
        required=True, key="gap_choice",
        help="Recover: fill a gap only when other columns prove the value. "
             "Estimate: also use a typical value, or the label Unknown.",
    )
    leftovers = st.segmented_control(
        "Rows that still have gaps", ["Keep", "Remove"],
        required=True, key="leftover_choice",
        help="Names, dates and contact details are never invented, so some gaps can remain.",
    )
    use_ai = st.toggle(
        "Use AI", key="use_ai",
        help=f"Sends column names, categories, number ranges and a few dates to {current_provider().name}. "
             "Names, contact details, IDs and free text are not sent.",
    )
    start = st.button("Clean data", type="primary", icon=":material/cleaning_services:")

if start:
    try:
        config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
        recipe = load_recipe(st.session_state.recipe_name) if st.session_state.recipe_name else None
        config["llm_enabled"] = use_ai
        config["source"] = {"type": "upload", "path": st.session_state.source_name}
        config["drift_detection"] = {
            "enabled": True, "baseline_name": safe_stem(st.session_state.source_name),
        }
        config = apply_recipe(config, recipe)
        config.setdefault("cleaning", {}).update(
            gap_filling="smart" if gaps == "Recover and estimate" else "exact",
            leftover_rows="drop" if leftovers == "Remove" else "keep",
        )
        with st.spinner("Studying and cleaning the data"):
            result = run_pipeline(raw_df, config)
            rules = result["quality_rules"]
            filled = result["cleaning_audit"].get("filled_rows", ())
            comparison = compare_quality(raw_df, result["cleaned_df"], rules, filled)
            reset_state(
                source_name=st.session_state.source_name,
                source_hash=st.session_state.source_hash,
                raw_df=raw_df, result=result, cleaned_df=result["cleaned_df"], config=config,
                comparison=comparison, before=comparison["before"], after=comparison["after"],
                groups=recall_decisions(group_anomalies(result["anomalies"]), recipe,
                                        result["anomalies"], len(result["cleaned_df"])),
                recipe_name=st.session_state.recipe_name, recipe_match=st.session_state.recipe_match,
            )
    except Exception as error:
        st.error(str(error), title="The data could not be cleaned")

result = st.session_state.result
if result is None:
    st.stop()

# =========================================================
# 3. RESULT
# =========================================================

cleaned_df = st.session_state.cleaned_df
before, after = st.session_state.before, st.session_state.after
audit = result["cleaning_audit"]
summary = audit["steps"][-1]
groups = st.session_state.groups
planner = result.get("planner", {})
by_design = audit.get("meaningful_blanks", {})
leftover = audit.get("leftovers", [])
unsolved = [item for item in leftover if item["column"] not in by_design]

st.subheader("Result")
if planner.get("used") == "ai":
    st.caption(f":material/smart_toy: Planned with AI ({planner.get('provider', '')}). {planner.get('summary', '')}")
elif st.session_state.config.get("llm_enabled"):
    st.warning(
        f"{planner.get('reason', '')} The built-in rules cleaned the file instead.",
        title="AI was not used",
    )

metric_row([
    ("Quality score", f"{after['quality_score']:.1f}%",
     f"It was {before['quality_score']:.1f}% before cleaning."),
    ("Rows kept", len(cleaned_df), f"{len(raw_df) - len(cleaned_df):,} rows were removed."),
    ("Values recovered", summary.get("recovered", 0),
     "Worked out from other columns in the same data."),
    ("Values estimated", summary.get("estimated", 0),
     "Filled with a typical value. These are not facts."),
])
metric_row([
    ("Labelled Unknown", summary.get("labelled", 0),
     "Categories nobody can determine from this file."),
    ("Still blank", sum(item["blank"] for item in unsolved),
     "Not invented, because a made-up value would mislead."),
    ("Blank for a reason", sum(i["blank"] for i in leftover if i["column"] in by_design),
     "The value does not apply to these rows."),
    ("Values to review", int(groups["count"].sum()),
     "Unusual values that a person should check."),
])

steps_tab, preview_tab, gaps_tab = st.tabs(["What was done", "Preview", "What is left"])
with steps_tab:
    steps = summarise_steps(audit["steps"])
    if steps.empty:
        st.caption("The file was already clean.")
    else:
        short_table(steps, LONG, "Cleaning actions with how many values each one changed", "actions")
with preview_tab:
    st.dataframe(cleaned_df.head(LONG), hide_index=True, alt="First rows of the cleaned data")
with gaps_tab:
    for note in audit.get("notes", [])[:3]:
        st.caption(note)
    if leftover:
        short_table(
            pd.DataFrame(leftover).rename(
                columns={"column": "Column", "blank": "Blank", "why": "Why"}
            ).sort_values("Blank", ascending=False),
            LONG, "Columns that still have blanks, and why", "columns",
        )
    else:
        st.caption("Every cell has a value.")

# =========================================================
# 4. PUBLISH AND DOWNLOAD
# =========================================================

st.subheader("Publish")
pending = int((groups["decision"] == PENDING).sum())
recalled = int(groups["remembered"].sum())
used_recipe = st.session_state.config.get("recipe")
if recalled and not st.session_state.published:
    st.caption(f":material/menu_book: The recipe **{used_recipe}** decided {recalled} of "
               f"{len(groups)} kinds of unusual value. You can change this on the Review page.")

if not result["validation"]["passed"]:
    st.error(" ".join(result["validation"]["errors"]), title="Checks failed")
elif pending:
    st.write(f"**{pending}** kinds of unusual value need a decision before you can publish.")
    st.page_link("app_pages/4_Review_Approval.py", label="Review them", icon=":material/rule:")
elif not st.session_state.published:
    keep_recipe = st.toggle(
        "Remember this for the next file", value=True, key="remember",
        help="Saves column types, category spellings, settings and your review decisions as a "
             "recipe on this computer. Rows of data are not saved.",
    )
    if st.button("Approve and publish", type="primary", icon=":material/check:"):
        try:
            final, outputs = publish(
                raw_df, result, groups, st.session_state.comparison, st.session_state.source_name,
                ROOT / st.session_state.config.get("output_dir", "data/cleaned"),
                safe_stem(st.session_state.source_name),
            )
            st.session_state.update(final_df=final, outputs=outputs, published=True)
        except Exception as error:
            st.error(str(error), title="The dataset could not be published")
        if st.session_state.published:
            # The data is already safe, so a recipe problem must not look like a failure.
            if keep_recipe:
                try:
                    st.session_state.recipe_saved = remember(
                        raw_df, result, groups, final, st.session_state.config,
                        st.session_state.source_name,
                    )
                except Exception as error:
                    st.session_state.recipe_saved = f"!{error}"
            st.rerun()

if st.session_state.published:
    final = st.session_state.final_df
    stem = safe_stem(st.session_state.source_name)
    st.success(f"{len(final):,} rows are ready to download.", title="Published")
    saved_as = st.session_state.recipe_saved
    if saved_as and saved_as.startswith("!"):
        st.warning(saved_as[1:], title="The recipe could not be saved")
    elif saved_as:
        st.caption(f":material/menu_book: Saved as the recipe **{saved_as}**. "
                   "The next file like this will offer it.")
    with st.container(horizontal=True):
        st.download_button(
            "Cleaned CSV", lambda: csv_bytes(final), f"{stem}_cleaned.csv", "text/csv",
            icon=":material/download:", type="primary", on_click="ignore",
        )
        if len(final) <= EXCEL_ROWS:
            st.download_button(
                "Cleaned Excel", lambda: excel_bytes(final), f"{stem}_cleaned.xlsx",
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                icon=":material/download:", on_click="ignore",
            )
        changes = result.get("changes")
        if changes is not None and not changes.empty:
            st.download_button(
                "List of changes", lambda: csv_bytes(changes), f"{stem}_changes.csv", "text/csv",
                icon=":material/download:", on_click="ignore",
                help="Every value that was changed, with before, after and the reason.",
            )

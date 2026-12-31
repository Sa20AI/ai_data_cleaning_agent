import pandas as pd
import streamlit as st

from src.recipes import delete_recipe, load_recipe, load_recipes, save_recipe
from src.session import LONG, metric_row, short_table


st.title("Recipes")
st.write("A recipe remembers how a dataset was cleaned, so the next file like it needs less work.")
recipes, damaged = load_recipes()
for problem in damaged:
    st.warning(problem, title="A recipe could not be read")
if not recipes:
    st.info("Publish a dataset with \"Remember this for the next file\" switched on, "
            "and its recipe will appear here.")
    st.stop()

by_name = {recipe["name"]: recipe for recipe in recipes}
if st.session_state.get("recipe_shown") not in by_name:
    st.session_state.recipe_shown = max(by_name, key=lambda n: by_name[n].get("updated_at") or "")
recipe = by_name[st.selectbox("Recipe", list(by_name), key="recipe_shown")]
name = recipe["name"]
decisions = recipe.get("decisions", [])
corrections = [
    {"Column": column, "Found": old, "Changed to": new}
    for column, mapping in recipe.get("corrections", {}).items() for old, new in mapping.items()
]

metric_row([
    ("Approved runs", int(recipe.get("runs", 0))),
    ("Columns", len(recipe["columns"])),
    ("Decisions", len(decisions)),
    ("Corrections", len(corrections)),
])
files = recipe.get("files", [])
if files:
    st.caption("Learned from: " + ", ".join(files[-3:]) + (f" and {len(files) - 3} more" if len(files) > 3 else "") + ".")


def forget(part):
    changed = load_recipe(name)
    changed[part] = type(changed.get(part, []))()
    save_recipe(changed)


decisions_tab, corrections_tab, columns_tab = st.tabs(["Decisions", "Corrections", "Columns"])
with decisions_tab:
    if decisions:
        st.caption("You are asked again if a problem becomes twice as common, or the values you "
                   "kept become much more extreme.")
        short_table(pd.DataFrame([
            {"Column": d["column"], "Problem": d["reason"], "Decision": d["decision"],
             "Values then": d["count"], "Rows then": d["rows"]} for d in decisions
        ]), LONG, "Decisions this recipe repeats", "decisions")
        st.button("Forget these decisions", on_click=forget, args=("decisions",), icon=":material/undo:")
    else:
        st.caption("No decisions are saved.")
with corrections_tab:
    if corrections:
        short_table(pd.DataFrame(corrections), LONG, "Values this recipe corrects", "corrections")
        st.button("Forget these corrections", on_click=forget, args=("corrections",), icon=":material/undo:")
    else:
        st.caption("No corrections are saved.")
with columns_tab:
    short_table(pd.DataFrame([
        {"Column": c, "Holds": recipe.get("kinds", {}).get(c, "Not known yet"),
         "Agreed spellings": len(recipe.get("spellings", {}).get(c, []))} for c in recipe["columns"]
    ]), LONG, "Columns this recipe expects", "columns")

st.subheader("Delete")
sure = st.checkbox(f"I want to delete the recipe {name}", key=f"sure_{name}")
st.button("Delete recipe", disabled=not sure, on_click=delete_recipe, args=(name,),
          icon=":material/delete:")

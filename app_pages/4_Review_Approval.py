import pandas as pd
import streamlit as st

from src.approval import DECISIONS, KEEP, PENDING
from src.auto_clean import FREE_TEXT
from src.feedback import save_feedback
from src.feedback_learning_agent import analyze_feedback
from src.recommendation_agent import generate_recommendations
from src.root_cause_agent import analyze_root_causes
from src.session import LONG, csv_bytes, metric_row, require_result


st.title("Review")
result = require_result()
groups = st.session_state.groups

if groups.empty:
    st.success("Nothing unusual was found, so there is nothing to review.")
    st.page_link("app_pages/1_Quick_Clean.py", label="Publish the data",
                 icon=":material/arrow_forward:")
    st.stop()

st.write("Unusual values are grouped by problem. One decision covers the whole group.")
decided = groups["decision"] != PENDING
metric_row([
    ("Values flagged", int(groups["count"].sum())),
    ("Kinds of problem", len(groups)),
    ("Decided", int(decided.sum())),
    ("Waiting", int((~decided).sum())),
])

# =========================================================
# DECISIONS
# =========================================================

causes = analyze_root_causes(pd.DataFrame(), {
    "anomalies": [{**g, "row": None, "value": None} for g in groups.to_dict("records")]
})["findings"]
# The decision comes early, so it is visible without scrolling sideways.
table = pd.DataFrame({
    "Column": groups["column"], "Problem": groups["reason"], "Decision": groups["decision"],
    "Last time": groups["last_time"], "Values": groups["count"], "Examples": groups["examples"],
    "Severity": groups["severity"], "Priority": groups["priority"],
    "Suggested check": [c["recommended_action"] for c in causes],
})
if not groups["last_time"].any():
    table = table.drop(columns="Last time")
if groups["remembered"].any():
    st.caption(":material/menu_book: Decisions you made for an earlier file are filled in. "
               "Problems that became worse are left for you.")


def set_all(decision):
    updated = st.session_state.groups.copy()
    updated.loc[updated["decision"] != decision, "remembered"] = False
    updated["decision"] = decision
    st.session_state.groups = updated
    st.session_state.update(published=False, final_df=None, outputs=None)
    st.session_state.pop("review_editor", None)


# The most serious groups come first. Any beyond the table follow "Keep all".
with st.form("decisions", border=False):
    edited = st.data_editor(
        table.head(LONG), key="review_editor", hide_index=True, num_rows="fixed",
        disabled=[c for c in table.columns if c != "Decision"],
        alt="Groups of unusual values, with a decision for each",
        column_config={
            "Priority": st.column_config.NumberColumn(
                help="From 4 to 100. Rises with severity and the number of values affected."),
            "Decision": st.column_config.SelectboxColumn(
                options=DECISIONS, required=True,
                help="Keep leaves the values. Clear values blanks them. "
                     "Remove rows deletes the rows they are in.",
            ),
        },
    )
    saved = st.form_submit_button("Save decisions", type="primary", icon=":material/save:")

if saved:
    updated = groups.copy()
    updated.loc[edited.index, "decision"] = edited["Decision"]
    if not updated["decision"].equals(groups["decision"]):
        updated.loc[updated["decision"] != groups["decision"], "remembered"] = False
        st.session_state.groups = updated
        st.session_state.update(published=False, final_df=None, outputs=None)
        st.rerun()

if len(groups) > LONG:
    st.caption(f"Showing the {LONG} most serious of {len(groups)} kinds of problem. "
               "Decide these, then keep the rest.")

    def keep_rest():
        updated = st.session_state.groups.copy()
        updated.loc[updated["decision"] == PENDING, "decision"] = KEEP
        st.session_state.groups = updated
        st.session_state.pop("review_editor", None)

with st.container(horizontal=True):
    if len(groups) > LONG:
        st.button("Keep everything still waiting", on_click=keep_rest)
    else:
        st.button("Keep all", on_click=set_all, args=(KEEP,))
    st.download_button(
        "All flagged values", lambda: csv_bytes(pd.DataFrame(result["anomalies"]["anomalies"])),
        "flagged_values.csv", "text/csv", icon=":material/download:", on_click="ignore",
    )

if decided.all():
    st.success("Every problem has a decision.")
    st.page_link("app_pages/1_Quick_Clean.py", label="Publish the data",
                 icon=":material/arrow_forward:")

# =========================================================
# AI SUGGESTIONS
# =========================================================

st.subheader("AI suggestions")
try:
    learned = analyze_feedback()
except ValueError as error:
    learned = {"total_feedback": 0, "patterns": [], "learning_insights": []}
    st.error(str(error), title="Feedback could not be read")
if st.button("Ask AI about these problems", icon=":material/smart_toy:"):
    with st.spinner("Asking the AI"):
        # Names, contact details, IDs and free text stay on this computer.
        kinds = result["cleaning_audit"].get("kinds", {})
        items = [
            {"column": g["column"], "reason": g["reason"], "severity": g["severity"],
             "values_affected": g["count"],
             "examples": "" if kinds.get(g["column"], "text") in FREE_TEXT else g["examples"]}
            for g in groups.head(LONG).to_dict("records")
        ]
        answers = generate_recommendations(
            {"anomalies": items}, result.get("profile", {}), learned["patterns"]
        )
        st.session_state.recommendations = [
            {**answer, "column": item["column"]} for item, answer in zip(items, answers)
        ]

suggestions = st.session_state.recommendations
if suggestions and not any(s["confidence"] for s in suggestions):
    st.warning(suggestions[0]["explanation"], title="No AI suggestions")
elif suggestions:
    choice = st.selectbox(
        "Problem", range(len(suggestions)), key="suggestion_choice",
        format_func=lambda i: f"{suggestions[i]['column']}: {suggestions[i]['issue']}",
    )
    suggestion = suggestions[choice]
    with st.container(border=True):
        st.markdown(f"**{suggestion['recommended_action']}**")
        st.write(suggestion["explanation"])
        st.caption("This is advice only. Your decision in the table is what changes the data.")

    with st.form("feedback", border=False, clear_on_submit=True):
        helpful = st.segmented_control("Was this helpful?", ["Yes", "No"], default="Yes", required=True)
        comment = st.text_input("Comment (optional)")
        if st.form_submit_button("Send feedback"):
            save_feedback(
                dataset_name=st.session_state.source_name, column_name=suggestion["column"],
                recommendation=suggestion["recommended_action"],
                helpful=helpful == "Yes", comments=comment,
            )
            st.success("Thank you. Your feedback was saved.")

if learned["total_feedback"]:
    disliked = sum(p["finding"] == "Needs Improvement" for p in learned["patterns"])
    st.caption(
        f"{learned['total_feedback']} ratings so far, {learned['helpful_percentage']:.0f}% helpful."
        + (f" The AI is told to avoid {disliked} kinds of advice that were rated unhelpful."
           if disliked else "")
    )

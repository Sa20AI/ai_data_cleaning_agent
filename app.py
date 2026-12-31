"""Entry point. Run with: streamlit run app.py"""

import streamlit as st

from src.session import init_state


st.set_page_config(layout="wide", page_icon=":material/cleaning_services:")
init_state()

page = st.navigation({
    "": [
        st.Page("app_pages/0_Overview.py", title="Overview", icon=":material/home:", default=True,
                help="Totals for past runs, and the place to start."),
        st.Page("app_pages/1_Quick_Clean.py", title="Clean data", icon=":material/cleaning_services:",
                help="Upload a file, clean it, and download the result."),
    ],
    "Current file": [
        st.Page("app_pages/2_Data_Quality.py", title="Data quality", icon=":material/bar_chart:",
                help="Quality scores before and after cleaning."),
        st.Page("app_pages/3_AI_Insights.py", title="Insights", icon=":material/lightbulb:",
                help="What the agent learned about your columns, and what changed since last time."),
        st.Page("app_pages/4_Review_Approval.py", title="Review", icon=":material/rule:",
                help="Decide what happens to unusual values before publishing."),
    ],
    "Saved": [
        st.Page("app_pages/7_Recipes.py", title="Recipes", icon=":material/menu_book:",
                help="What was learned from earlier files, and how to undo it."),
    ],
    "History": [
        st.Page("app_pages/5_Monitoring.py", title="Monitoring", icon=":material/monitoring:",
                help="How reliably and how fast the pipeline is running."),
        st.Page("app_pages/6_Audit_History.py", title="Audit history", icon=":material/history:",
                help="Every dataset that has been approved and published."),
    ],
})
page.run()

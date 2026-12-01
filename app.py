"""Streamlit entry point. Only the selected prediction page is executed."""
import streamlit as st

st.set_page_config(
    page_title="活动档线预测 · BanG Dream! CN",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed",
)

page = st.navigation(
    [
        st.Page("chronos_web/page.py", title="实时预测", default=True),
        st.Page("skeleton.py", title="Skeleton 参照", url_path="skeleton"),
    ],
    position="top",
)

if page.url_path == "skeleton" and st.session_state.get("last_page") != "skeleton":
    st.session_state["has_initialized"] = False
st.session_state["last_page"] = page.url_path
page.run()

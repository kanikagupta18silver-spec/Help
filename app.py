"""Renders the exact index.html Pure Veg Indian Dhaba ML & NLP Studio inside Streamlit."""

from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(
    page_title="Pure Veg Dhaba — ML & NLP Studio",
    page_icon="🟢",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Remove default Streamlit header/padding so index.html fills the page cleanly
st.markdown(
    """
    <style>
      #MainMenu, header, footer { visibility: hidden; height: 0; }
      .block-container { padding: 0 !important; max-width: 100% !important; }
      iframe { border: none !important; display: block; width: 100%; }
    </style>
    """,
    unsafe_allow_html=True,
)

html_path = Path(__file__).parent / "index.html"
if hasattr(st, "iframe"):
    st.iframe(html_path, width="stretch", height=1050)
else:
    components.html(html_path.read_text(encoding="utf-8"), height=1050, scrolling=True)

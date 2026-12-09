"""Entry point:  streamlit run app.py"""
import streamlit as st

from gui.components.segmenter_picker import apply_segmenter_choice
from gui.styles import inject_css

# "sidebar" = classic left menu, "top" = website-style top navigation bar
NAV_POSITION = "top"

st.set_page_config(
    page_title="Fine-Grained Animal Recognition",
    page_icon="🐾",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_css()

pages = [
    st.Page("gui/home.py", title="Home", icon=":material/home:", default=True),
    st.Page("gui/pages/1_Animal_Classification.py", title="Animal Classification", icon=":material/category:"),
    st.Page("gui/pages/5_Segmentation.py", title="Segmentation", icon=":material/layers:"),
    st.Page("gui/pages/6_Bird_Detection.py", title="Bird Detection", icon=":material/center_focus_strong:"),
    st.Page("gui/pages/2_Bird_Recognition.py", title="Bird Recognition", icon=":material/flutter_dash:"),
    st.Page("gui/pages/3_Cat_Dog_Recognition.py", title="Cat / Dog Recognition", icon=":material/pets:"),
    st.Page("gui/pages/4_Individual_Test.py", title="Individual Test", icon=":material/compare:"),
    st.Page("gui/pages/7_Integrated_Test.py", title="Integrated Test", icon=":material/account_tree:"),
]

if NAV_POSITION == "top":
    try:
        nav = st.navigation(pages, position="top")
    except TypeError:  # older Streamlit without top navigation
        nav = st.navigation(pages)
else:
    nav = st.navigation(pages)
    with st.sidebar:
        st.markdown(
            '<div class="brand">Animal Recognition'
            '<span>Computer Vision Project</span></div>',
            unsafe_allow_html=True,
        )

apply_segmenter_choice()   # the segmenter picked on the pages that use segmentation
nav.run()

st.divider()
st.caption("Fine-Grained Animal Recognition  |  Computer Vision project")

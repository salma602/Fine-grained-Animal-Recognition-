import streamlit as st

# Theme-neutral: no hard-coded text/background colors, so it works in both
# light and dark mode. Only the accent color and subtle borders are set.
_CSS = """
<style>
html { font-size: 13px; }  /* scales all rem-based Streamlit sizes down */
:root {
  --accent: #14917D;
  --line: rgba(128, 128, 128, 0.20);
  --soft: rgba(128, 128, 128, 0.07);
}

/* Layout */
.block-container { max-width: 920px; padding-top: 5.5rem; padding-bottom: 2rem; }
h1, h2, h3 { letter-spacing: -0.01em; }
h3 { font-size: 1.15rem !important; }
[data-testid="stMetricValue"] { font-size: 1.5rem; }
[data-testid="stMetricLabel"] { font-size: .85rem; opacity: .7; }

/* Sidebar navigation */
[data-testid="stSidebar"] { border-right: 1px solid var(--line); }
[data-testid="stSidebarNav"] a { border-radius: 8px; font-size: .92rem; }
[data-testid="stAppDeployButton"], .stDeployButton, #MainMenu, footer { display: none !important; }
header[data-testid="stHeader"] { background: transparent; }
/* never hide the button that reopens the sidebar */
[data-testid="stExpandSidebarButton"], [data-testid="stSidebarCollapsedControl"] {
  display: flex !important; visibility: visible !important; }

/* Page header */
.page-title { font-size: 1.4rem; font-weight: 600; line-height: 1.25; margin: 0 0 .3rem; }
.page-desc { font-size: .95rem; opacity: .65; max-width: 64ch; padding-bottom: 1.1rem; margin-bottom: 1.4rem; line-height: 1.5; border-bottom: 1px solid var(--line); }

.step-label { font-size: .95rem; font-weight: 600; margin: 0 0 .5rem; }
.step-hint { font-size: .88rem; opacity: .65; margin: -.25rem 0 .6rem; }

/* Containers */
[data-testid="stVerticalBlockBorderWrapper"] { border-color: var(--line) !important; border-radius: 8px; }

/* Buttons */
.stButton > button { border-radius: 8px; font-weight: 600; }
.stButton > button[kind="primary"],
.stButton > button[data-testid="stBaseButton-primary"] {
  background: var(--accent); border: 1px solid var(--accent); color: #fff;
}
.stButton > button[kind="primary"]:hover,
.stButton > button[data-testid="stBaseButton-primary"]:hover {
  background: #0F7A69; border-color: #0F7A69; color: #fff;
}

/* Uploader: keep Streamlit's own colors, only soften the border */
[data-testid="stFileUploaderDropzone"] { border-radius: 8px; border: 1.5px dashed var(--line); }

/* Empty result state */
.pending { border: 1px solid var(--line); border-radius: 8px; padding: .9rem 1rem; background: var(--soft); }
.pending-title { font-weight: 600; font-size: .95rem; margin-bottom: .15rem; }
.pending-text { font-size: .9rem; opacity: .7; }

/* Sidebar brand */
.brand { font-size: 1rem; font-weight: 600; padding: .4rem .2rem .8rem; line-height: 1.2; }
.brand span { display: block; font-weight: 400; font-size: .82rem; opacity: .65; margin-top: .15rem; }

/* Home */
.hero { padding: .5rem 0 1.5rem; border-bottom: 1px solid var(--line); margin-bottom: 1.5rem; }
.hero-title { font-size: 1.7rem; font-weight: 700; line-height: 1.15; margin: 0 0 .6rem; }
.hero-description { font-size: 1rem; opacity: .72; max-width: 56ch; line-height: 1.5; }

.modules { display: grid; grid-template-columns: repeat(3, 1fr);
  border: 1px solid var(--line); border-radius: 12px; overflow: hidden; }
.module { padding: 1.2rem 1.2rem; border-right: 1px solid var(--line); }
.module:last-child { border-right: none; }
.module-title { font-size: 1rem; font-weight: 600; margin-bottom: .25rem; }
.module-desc { font-size: .9rem; opacity: .7; line-height: 1.45; }
@media (max-width: 800px) {
  .modules { grid-template-columns: 1fr; }
  .module { border-right: none; border-bottom: 1px solid var(--line); }
  .module:last-child { border-bottom: none; }
}

.status-panel { display: flex; gap: .7rem; align-items: flex-start; padding: .8rem .9rem;
  border: 1px solid var(--line); border-radius: 8px; }
.status-panel + .status-panel { margin-top: .5rem; }
.status-dot { width: 9px; height: 9px; border-radius: 50%; background: var(--accent); margin-top: .4rem; flex: none; }
.status-dot.pending { background: #D9A441; }
.status-title { font-weight: 600; font-size: .95rem; }
.status-subtitle { font-size: .85rem; opacity: .7; }

/* ---- Depth & color accents (softer dark look) ---- */
.stApp { background-image: radial-gradient(900px 380px at 50% -140px, rgba(31,181,155,.10), transparent 70%); }

/* cards sit slightly above the page background */
[data-testid="stVerticalBlockBorderWrapper"] { background: rgba(255,255,255,.03); }
.modules, .status-panel { background: rgba(255,255,255,.03); }

/* small accent bar before section titles */
.step-label { border-left: 3px solid var(--accent); padding-left: .6rem; }

/* accent on icons and key numbers */
header [data-testid="stIconMaterial"],
[data-testid="stSidebarNav"] [data-testid="stIconMaterial"],
[data-testid="stPageLink-NavLink"] [data-testid="stIconMaterial"] { color: var(--accent); }
[data-testid="stMetricValue"] { color: var(--accent); }

/* empty-state tinted with the accent instead of flat grey */
.pending { background: rgba(31,181,155,.05); border-color: rgba(31,181,155,.22); }
</style>
"""


def inject_css():
    st.markdown(_CSS, unsafe_allow_html=True)


def page_header(icon, title, description):
    """`icon` is kept for compatibility but no longer shown (cleaner look)."""
    st.markdown(
        f'<div class="page-title">{title}</div>'
        f'<div class="page-desc">{description}</div>',
        unsafe_allow_html=True,
    )


def step_label(text, hint=None):
    st.markdown(f'<div class="step-label">{text}</div>', unsafe_allow_html=True)
    if hint:
        st.markdown(f'<div class="step-hint">{hint}</div>', unsafe_allow_html=True)


def model_not_connected_toast(name="model"):
    st.toast(f"The {name} is not connected yet.", icon="⚠️")

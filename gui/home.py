import streamlit as st

from gui.components import bird_fewshot_service as fewshot_svc

st.markdown(
    '<div class="hero">'
    '<div class="hero-title">Fine-Grained Animal Recognition</div>'
    '<div class="hero-description">'
    'Classify animals, separate them from the background, locate birds, '
    'and identify the exact species or breed, all in one workflow.'
    '</div></div>',
    unsafe_allow_html=True,
)

st.markdown("### Choose a module")

st.markdown(
    """
    <div class="modules">
      <div class="module">
        <div class="module-title">Animal Classification</div>
        <div class="module-desc">Sort an image into Bird, Cat, or Dog.</div>
      </div>
      <div class="module">
        <div class="module-title">Bird Recognition</div>
        <div class="module-desc">Identify the bird species using detection or segmentation.</div>
      </div>
      <div class="module">
        <div class="module-title">Cat / Dog Recognition</div>
        <div class="module-desc">Find the specific breed of a cat or dog.</div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.write("")
c1, c2, c3 = st.columns(3)
with c1:
    st.page_link(
        "gui/pages/1_Animal_Classification.py",
        label="Open classification",
        icon=":material/category:"
    )

with c2:
    st.page_link(
        "gui/pages/2_Bird_Recognition.py",
        label="Open bird recognition",
        icon=":material/flutter_dash:"
    )

with c3:
    st.page_link(
        "gui/pages/3_Cat_Dog_Recognition.py",
        label="Open cat / dog recognition",
        icon=":material/pets:"
    )
st.write("")
left, right = st.columns([1.5, 1], gap="large")

with left:
    st.markdown("### What each task does")
    st.markdown(
        """
- **Classification** assigns the image to Bird, Cat, or Dog.
- **Segmentation** cuts the animal out from the background.
- **Detection** finds where the birds are in the image.
- **Fine-grained recognition** names the exact species or breed.
- **Individual test** checks whether bird images match a reference image.
        """
    )

def _status_panel(title, subtitle, pending=False):
    """One status panel as a single-line HTML string."""
    if pending:
        # styles.py also uses the class "pending" for the empty-result box (it adds
        # padding and a border), which inflates the dot. Reset those on the dot only.
        dot = (
            '<span class="status-dot pending" '
            'style="padding:0;border:0;border-radius:50%"></span>'
        )
    else:
        dot = '<span class="status-dot"></span>'

    return (
        '<div class="status-panel">'
        f'{dot}'
        f'<div><div class="status-title">{title}</div>'
        f'<div class="status-subtitle">{subtitle}</div></div>'
        '</div>'
    )

with right:
    st.markdown("### System status")

    panels = [
        _status_panel("Interface ready", "You can upload and preview images."),
    ]

    if fewshot_svc.models_available():
        panels.append(
            _status_panel(
                "Few-shot matching ready",
                "Available in the Individual Test page.",
            )
        )
    else:
        panels.append(
            _status_panel(
                "Few-shot models missing",
                "Model files were not found in models/bird_fewshot_segmentation/.",
                pending=True,
            )
        )

    panels.append(
        _status_panel(
            "Other models not connected",
            "Results appear once the models are integrated.",
            pending=True,
        )
    )

    st.markdown("".join(panels), unsafe_allow_html=True)
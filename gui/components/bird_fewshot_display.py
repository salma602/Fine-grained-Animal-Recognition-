"""Display helpers for the Few-Shot Bird Matching results (Individual Test page).

Takes the dict returned by bird_fewshot_service.compare_images() and draws it.
No models and no calculations here, so this file does not import TensorFlow.

    from gui.components.bird_fewshot_display import show_fewshot_results

    show_fewshot_results(None)      # "No results yet" placeholder
    show_fewshot_results(output)    # ranked candidates with scores and status
"""
import streamlit as st

from gui.components.result_display import show_pending_status
from gui.styles import step_label

# Display-only: below this share of "bird" pixels we warn that the score may be
# unreliable. It does not change the model, the similarity, or the decision.
LOW_BIRD_SHARE = 0.02

_LOW_BIRD_MESSAGE = (
    "Very few bird pixels were found in this image, so the similarity "
    "score may be unreliable."
)


def _status_markdown(result):
    """Coloured status text (the label itself comes from the service)."""
    color = "green" if result["is_match"] else "orange"
    return f":{color}[**{result['status']}**]"


def _show_candidate(rank, result, threshold):
    with st.container(border=True):
        image_col, info_col = st.columns([1, 1.4], gap="medium")

        with image_col:
            st.image(result["segmented"], caption="Segmented bird", width=170)

        with info_col:
            st.markdown(f"**Rank {rank}**")
            st.text(result["name"])
            st.metric("Cosine similarity", f"{result['similarity']:.4f}")
            st.markdown(_status_markdown(result))
            st.caption(f"Decision threshold: {threshold:.4f}")

            if result["bird_share"] < LOW_BIRD_SHARE:
                st.warning(_LOW_BIRD_MESSAGE)


def show_fewshot_results(output=None):
    """Draw the comparison results, or the empty placeholder if output is None."""
    step_label("Comparison results")

    if output is None:
        show_pending_status(
            "Similarity scores and Match / No match results will appear here."
        )
        return

    results = output["results"]
    threshold = output["threshold"]
    anchor = output["anchor"]

    matches = sum(1 for item in results if item["is_match"])
    st.markdown(
        f"**{matches} of {len(results)}** image(s) are a potential match "
        f"(threshold {threshold:.4f})."
    )
    st.caption(
        "Cosine similarity is not a probability: higher means more similar. "
        "The threshold is experimental, not a guaranteed accuracy."
    )

    best = output.get("best_match")
    if best:
        st.success(f"Best match: {best}")
    else:
        st.info("No match: the reference is not similar to any of the images.")

    if anchor["bird_share"] < LOW_BIRD_SHARE:
        st.warning("Reference image: " + _LOW_BIRD_MESSAGE)

    with st.expander("Segmented reference image"):
        st.image(anchor["segmented"], caption=anchor["name"], width=260)
        st.caption(f"Bird pixels: {anchor['bird_share'] * 100:.1f}% of the image")

    for rank, result in enumerate(results, start=1):
        _show_candidate(rank, result, threshold)
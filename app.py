
import streamlit as st

st.set_page_config(
    page_title="Fine-Grained Animal Recognition",
    page_icon="🐾",
    layout="wide"
)

def main():
    st.title("🐾 Fine-Grained Animal Recognition")

    st.write(
        "An intelligent system for animal classification, "
        "segmentation, detection, and fine-grained recognition."
    )

    st.info(
        "The models are currently under development. "
        "The integrated pipeline will be available soon."
    )

if __name__ == "__main__":
    main()

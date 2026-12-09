# ============================================================
# WASTEVISION AI - STREAMLIT WEB APPLICATION
# ============================================================

import sys
from pathlib import Path
from io import BytesIO

import streamlit as st
import cv2
import torch
from PIL import Image

# ============================================================
# PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(PROJECT_ROOT))

from src.prediction import load_model, predict_image
from src.explainability.gradcam import generate_gradcam


# ============================================================
# STREAMLIT PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="WasteVision AI",
    page_icon="♻️",
    layout="wide"
)


# ============================================================
# APPLICATION HEADER
# ============================================================

st.title("♻️ WasteVision AI")

st.markdown(
    """
    ### Intelligent Waste Classification System Using Deep Learning

    Upload an image of waste, and WasteVision AI will automatically
    identify its category using a fine-tuned ResNet18 deep learning model.

    **Supported Categories:**
    Cardboard | Glass | Metal | Paper | Plastic | Trash
    """
)

st.divider()


# ============================================================
# LOAD TRAINED MODEL
# ============================================================

@st.cache_resource
def get_model():

    return load_model()


model = get_model()


# ============================================================
# IMAGE UPLOAD SECTION
# ============================================================

st.subheader("Upload Waste Image")

uploaded_file = st.file_uploader(
    "Choose an image to classify",
    type=["jpg", "jpeg", "png"],
    help="Upload a JPG, JPEG, or PNG image."
)


if uploaded_file is not None:

    # Read uploaded image
    image_bytes = uploaded_file.getvalue()

    image = Image.open(
        BytesIO(image_bytes)
    ).convert("RGB")

    # Display uploaded image
    st.image(
        image,
        caption="Uploaded Waste Image",
        width=400
    )


    # ========================================================
    # CLASSIFICATION SECTION
    # ========================================================

    if st.button(
        "🔍 Classify Waste",
        width="stretch"
    ):

        # ----------------------------------------------------
        # PREDICTION
        # ----------------------------------------------------

        with st.spinner("Analyzing image... Please wait."):

            result = predict_image(
                model,
                BytesIO(image_bytes)
            )


        st.divider()

        st.subheader("Classification Results")

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Predicted Category",
                result["predicted_category"].capitalize()
            )

        with col2:

            st.metric(
                "Model Confidence",
                f'{result["confidence"]:.2f}%'
            )

        st.success(
            f'Image successfully classified as '
            f'{result["predicted_category"].upper()}!'
        )


        # ====================================================
        # GRAD-CAM EXPLAINABILITY
        # ====================================================

        st.divider()

        st.subheader("🔍 Model Explainability - Grad-CAM")

        st.markdown(
            """
            Grad-CAM highlights the image regions that influenced
            the model's classification decision.
            """
        )

        with st.spinner(
            "Generating Grad-CAM visualization..."
        ):

            (
                original,
                heatmap,
                overlay,
                predicted_label,
                confidence
            ) = generate_gradcam(
                model,
                BytesIO(image_bytes)
            )


        # ----------------------------------------------------
        # DISPLAY GRAD-CAM VISUALIZATIONS
        # ----------------------------------------------------

        col1, col2, col3 = st.columns(3)

        with col1:

            st.image(
                cv2.cvtColor(
                    original,
                    cv2.COLOR_BGR2RGB
                ),
                caption="Original Image",
                width="stretch"
            )

        with col2:

            st.image(
                cv2.cvtColor(
                    heatmap,
                    cv2.COLOR_BGR2RGB
                ),
                caption="Grad-CAM Heatmap",
                width="stretch"
            )

        with col3:

            st.image(
                cv2.cvtColor(
                    overlay,
                    cv2.COLOR_BGR2RGB
                ),
                caption="Grad-CAM Overlay",
                width="stretch"
            )


        st.info(
            "The Grad-CAM heatmap visualizes regions that "
            "contributed to the model's prediction. It is an "
            "explainability aid, not a guarantee of model correctness."
        )


# ============================================================
# APPLICATION FOOTER
# ============================================================

st.divider()

st.markdown(
    """
    <div style="text-align: center;">
        <p><b>WasteVision AI</b></p>
        <p>Powered by PyTorch, ResNet18 and Grad-CAM</p>
        <p>Intelligent Waste Classification Using Deep Learning</p>
    </div>
    """,
    unsafe_allow_html=True
)

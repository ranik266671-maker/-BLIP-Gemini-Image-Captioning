import streamlit as st
import os
import tempfile

from PIL import Image

from model.blip_model import BLIPCaptionGenerator
from gemini_model import GeminiCaptionEnhancer


# Page Configuration
st.set_page_config(
    page_title="AI Image Captioning",
    page_icon="🖼️",
    layout="centered"
)


# Load Models
@st.cache_resource
def load_blip():
    return BLIPCaptionGenerator()


@st.cache_resource
def load_gemini():
    return GeminiCaptionEnhancer()


# Application Title
st.title("AI Image Captioning System")

st.write(
    "Upload an image to generate captions using "
    "BLIP and Gemini AI."
)


# Image Upload
uploaded_file = st.file_uploader(
    "Upload Your Image",
    type=["jpg", "jpeg", "png"]
)


if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded Image",
        use_container_width=True
    )

    if st.button("Generate Caption"):

        with st.spinner("Loading AI Models..."):

            blip_model = load_blip()
            gemini_model = load_gemini()

        # Save uploaded image temporarily
        temp_path = None

        try:
            with tempfile.NamedTemporaryFile(
                suffix=".jpg",
                delete=False
            ) as temp_file:

                temp_path = temp_file.name
                image.save(temp_path)

            # BLIP Caption
            with st.spinner("BLIP is generating caption..."):

                blip_caption = blip_model.generate_caption(
                    temp_path
                )

            st.subheader("BLIP Generated Caption")
            st.success(blip_caption)

            # Gemini Caption
            with st.spinner("Gemini is improving caption..."):

                try:
                    gemini_caption = gemini_model.enhance_caption(
                        blip_caption
                    )

                    st.subheader("BLIP + Gemini Caption")
                    st.success(gemini_caption)

                except Exception as error:

                    st.warning(
                        "Gemini is temporarily unavailable. "
                        "Showing BLIP caption instead."
                    )

                    st.info(blip_caption)

        except Exception as error:

            st.error(f"Error: {error}")

        finally:

            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)


st.markdown("---")

st.caption("Developed using BLIP and Gemini AI.")
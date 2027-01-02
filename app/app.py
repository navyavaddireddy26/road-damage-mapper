import streamlit as st
from PIL import Image, ImageOps

from detector import detect, draw_boxes, load_model

st.set_page_config(page_title="Road Damage Mapper", page_icon="🛣️", layout="wide")

st.title("Road Damage Mapper")
st.write("Upload a road photo to report potholes and cracks.")

if load_model() is None:
    st.warning("Demo mode: the box and score are fake until best.pt is added.")

min_conf = st.slider("Minimum confidence", 0.05, 0.95, 0.25, 0.05)
uploaded = st.file_uploader("Road photo", type=["jpg", "jpeg", "png"])

if uploaded:
    image = ImageOps.exif_transpose(Image.open(uploaded)).convert("RGB")
    detections = detect(image, min_conf)

    left, right = st.columns([2, 1])
    left.image(draw_boxes(image, detections), width="stretch")

    right.subheader("Detected damage")
    if detections:
        for d in detections:
            right.write(f"**{d['label']}**: {d['confidence']:.0%} confidence")
    else:
        right.info("No damage detected.")
else:
    st.info("Choose a photo to begin.")

    
import streamlit as st
from PIL import Image, ImageOps

from detector import detect, draw_boxes, load_model
from severity import ACTIONS, rate
from video import worst_frame
from location import pick_on_map, read_gps
from db import save_report

st.set_page_config(page_title="Road Damage Mapper", page_icon="🛣️", layout="wide")

st.title("Road Damage Mapper")
st.write("Upload a road photo or short video to report potholes and cracks.")

if load_model() is None:
    st.warning("Demo mode: the box and score are fake until best.pt is added.")

min_conf = st.slider("Minimum confidence", 0.05, 0.95, 0.25, 0.05)
uploaded = st.file_uploader("Road photo or short video",
                            type=["jpg", "jpeg", "png", "mp4", "mov"])

if uploaded:
    name = uploaded.name.lower()
    if name.endswith((".mp4", ".mov")):
        result = worst_frame(uploaded.getvalue(), name[-4:], min_conf)
        if result is None:
            st.error("Could not read this video. Try another MP4.")
            st.stop()
        image, detections = result
    else:
        image = ImageOps.exif_transpose(Image.open(uploaded)).convert("RGB")
        detections = detect(image, min_conf)

    left, right = st.columns([2, 1])
    left.image(draw_boxes(image, detections), width="stretch")

    level = rate(detections, image.width, image.height)
    right.subheader("Result")
    if level:
        types = ", ".join(sorted({d["label"] for d in detections}))
        show = {"High": right.error, "Medium": right.warning, "Low": right.success}[level]
        show(f"Detected: {types}, {level} → {ACTIONS[level]}")
        for d in detections:
            right.write(f"**{d['label']}**: {d['confidence']:.0%} confidence")
    else:
        right.info("No damage detected.")

    st.subheader("Location")
    location = None if name.endswith((".mp4", ".mov")) else read_gps(uploaded)
    if location is None:
        location = pick_on_map(f"map_{uploaded.file_id}")
    if location:
        st.success(f"Location: {location[0]:.5f}, {location[1]:.5f}")

        if location and level:
         saved = st.session_state.setdefault("saved", set())
        if st.button("Save report", disabled=uploaded.file_id in saved):
            save_report(*location, detections, level, ACTIONS[level],
                        demo=load_model() is None)
            saved.add(uploaded.file_id)
            st.rerun()
        if uploaded.file_id in saved:
            st.success("Report saved.")

else:
    st.info("Choose a photo or video to begin.")




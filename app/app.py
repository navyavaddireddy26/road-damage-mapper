import streamlit as st
from PIL import Image, ImageOps

st.set_page_config(page_title="Road Damage Mapper", page_icon="🛣️", layout="wide")

st.title("Road Damage Mapper")
st.write("Upload a road photo to report potholes and cracks.")

uploaded = st.file_uploader("Road photo", type=["jpg", "jpeg", "png"])

if uploaded:
    image = ImageOps.exif_transpose(Image.open(uploaded)).convert("RGB")
    st.image(image, caption=uploaded.name, width="stretch")
else:
    st.info("Choose a photo to begin.")


    
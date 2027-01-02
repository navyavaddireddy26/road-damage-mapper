import os
import tempfile

import cv2
import streamlit as st
from PIL import Image

from detector import detect
from severity import rate

RANK = {"High": 3, "Medium": 2, "Low": 1, None: 0}


@st.cache_data(show_spinner="Checking video...")
def worst_frame(data, suffix, min_conf):
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
        f.write(data)

    cap = cv2.VideoCapture(f.name)
    step = max(1, round(cap.get(cv2.CAP_PROP_FPS) or 30))  # about 1 frame per second
    best, best_key, i = None, None, 0

    while i < step * 30 and cap.grab():  # first 30 seconds only
        if i % step == 0:
            ok, frame = cap.retrieve()
            if ok:
                image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                found = detect(image, min_conf)
                key = (RANK[rate(found, *image.size)], len(found),
                       max((d["confidence"] for d in found), default=0))
                if best_key is None or key > best_key:
                    best, best_key = (image, found), key
        i += 1

    cap.release()
    os.remove(f.name)
    return best


from pathlib import Path

import streamlit as st
from PIL import ImageDraw

MODEL_PATH = Path(__file__).with_name("best.pt")
NAMES = ["Longitudinal crack", "Transverse crack", "Alligator crack", "Pothole"]


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None
    from ultralytics import YOLO
    return YOLO(str(MODEL_PATH))


def detect(image, min_conf):
    model = load_model()
    if model is None:  # demo mode: a made-up box, not a real detection
        w, h = image.size
        return [{"label": "Pothole", "confidence": 0.99,
                 "box": [w * 0.3, h * 0.4, w * 0.7, h * 0.8]}]

    result = model.predict(image, conf=min_conf, verbose=False)[0]
    return [{"label": NAMES[int(b.cls)], "confidence": float(b.conf),
             "box": b.xyxy[0].tolist()} for b in result.boxes]


def draw_boxes(image, detections):
    output = image.copy()
    draw = ImageDraw.Draw(output)
    width = max(3, image.width // 200)
    size = max(16, image.width // 35)
    for d in detections:
        x1, y1 = d["box"][:2]
        draw.rectangle(d["box"], outline="red", width=width)
        draw.text((x1, max(0, y1 - size - 5)),
                  f"{d['label']} {d['confidence']:.0%}", fill="red", font_size=size)
    return output

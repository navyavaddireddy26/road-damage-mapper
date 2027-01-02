import folium
import streamlit as st
from PIL import Image
from streamlit_folium import st_folium


def read_gps(file):
    try:
        file.seek(0)
        gps = Image.open(file).getexif().get_ifd(0x8825)

        def degrees(value, ref):
            d, m, s = (float(x) for x in value)
            result = d + m / 60 + s / 3600
            return -result if ref in ("S", "W") else result

        lat, lon = degrees(gps[2], gps[1]), degrees(gps[4], gps[3])
        if -90 <= lat <= 90 and -180 <= lon <= 180 and (lat, lon) != (0, 0):
            return lat, lon
    except (KeyError, ValueError, TypeError, ZeroDivisionError, OSError):
        pass
    return None


def pick_on_map(key):
    st.write("No GPS data found. Click the damage location on the map.")
    saved = (st.session_state.get(key) or {}).get("last_clicked")
    pin = folium.FeatureGroup()
    if saved:
        folium.Marker([saved["lat"], saved["lng"]]).add_to(pin)

    data = st_folium(folium.Map(location=[18.559, 73.787], zoom_start=13),
                     key=key, height=400, feature_group_to_add=pin,
                     returned_objects=["last_clicked"])
    click = data.get("last_clicked") if data else None
    return (click["lat"], click["lng"]) if click else None


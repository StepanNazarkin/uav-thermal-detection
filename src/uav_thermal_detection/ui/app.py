import os
from collections import Counter
from pathlib import Path

import cv2
import httpx
import numpy as np
import streamlit as st

BASE_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/") + "/uav-thermal-detector"

def to_grayscale_jpeg(raw_bytes: bytes) -> bytes:
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    gray = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return raw_bytes
    ok, buf = cv2.imencode(".jpg", gray)
    return buf.tobytes() if ok else raw_bytes

st.set_page_config(
    page_title="UAV Thermal Detector",
    page_icon="𖥂",
    layout="wide",
)

st.title("UAV Thermal Detector")
st.caption("Best results on high-altitude (60–130m) grayscale White-Hot UAV thermal imagery (HIT-UAV domain).")

st.markdown(
    "<style>.block-container { max-width: 1500px; }</style>",
    unsafe_allow_html=True,
)

with st.sidebar:
    page = st.radio("Page", ["Image", "Video"])
    conf = st.slider("Confidence", 0.05, 0.95, 0.35)
    to_grayscale = st.checkbox(
        "Convert to grayscale (White-Hot)",
        value=False,
        help="Useful for false-color thermal palettes (e.g. Ironbow/Inferno).",
    )
    try:
        health_resp = httpx.get(f"{BASE_URL}/health", timeout=3.0)
        health_resp.raise_for_status()
        health = health_resp.json()
        if health.get("status") == "ok" and health.get("model_loaded"):
            st.badge("API Online • Model Ready", icon=":material/check_circle:", color="green")
        else:
            st.badge("API Online • Model Not Loaded", icon=":material/warning:", color="orange")
    except httpx.HTTPError:
        st.badge("API Offline", icon=":material/error:", color="red")

dynamic_block = st.container(border=True)

with dynamic_block:
    if page == "Image":
        st.subheader("Detect objects on image")
        _, center_col, _ = st.columns([1, 2, 1])

        with center_col:
            uploaded_image = st.file_uploader(
                "Upload Image", type=["jpg", "jpeg", "png", "webp"]
            )
        if uploaded_image is not None:
            img_bytes = (
                to_grayscale_jpeg(uploaded_image.getvalue())
                if to_grayscale
                else uploaded_image.getvalue()
            )
            col1, col2 = st.columns(2)
            with col1:
                st.image(img_bytes, caption="Original Image", use_container_width=True)

            if st.button("Detect objects", type="primary"):
                with st.spinner("Detecting..."):
                    try:
                        files = {
                            "file": (
                                uploaded_image.name,
                                img_bytes,
                                "image/jpeg" if to_grayscale else uploaded_image.type,
                            )
                        }
                        response = httpx.post(
                            f"{BASE_URL}/predict",
                            files=files,
                            params={"conf": conf},
                            timeout=30.0,
                        )
                        response_img = httpx.post(
                            f"{BASE_URL}/predict/image",
                            files=files,
                            params={"conf": conf},
                            timeout=30.0,
                        )
                        response.raise_for_status()
                        response_img.raise_for_status()

                        st.session_state["img_result"] = {
                            "file_id": uploaded_image.file_id,
                            "data": response.json(),
                            "image_bytes": response_img.content,
                            "filename": f"detected_{Path(uploaded_image.name).stem}.jpg",
                        }
                    except httpx.HTTPError as e:
                        st.error(f"Backend error: {e}")

            img_result = st.session_state.get("img_result")
            if img_result and img_result["file_id"] == uploaded_image.file_id:
                data = img_result["data"]

                with col2:
                    st.image(
                        img_result["image_bytes"],
                        caption="Detection Result",
                        use_container_width=True,
                    )

                counts = Counter(d["class_name"] for d in data["detections"])

                m1, m2 = st.columns(2)
                m1.metric("Total Detections", data["num_detections"])
                m2.metric("Inference Time", f"{data['inference_time_ms']} ms")

                classes = ["Person", "Car", "Bicycle", "OtherVehicle"]
                for col, cls_name in zip(st.columns(len(classes)), classes):
                    col.metric(cls_name, counts.get(cls_name, 0))

                if data["detections"]:
                    st.dataframe(data["detections"], use_container_width=True, hide_index=True)
                else:
                    st.info("No objects detected at the current confidence threshold.")

                st.download_button(
                    "Download annotated image",
                    data=img_result["image_bytes"],
                    file_name=img_result["filename"],
                    mime="image/jpeg",
                )
                with st.expander("Raw JSON"):
                    st.json(data)
    else:
        st.subheader("Detect objects on video")
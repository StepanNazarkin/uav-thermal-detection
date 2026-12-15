import os
from collections import Counter
from pathlib import Path

import httpx
import streamlit as st

from uav_thermal_detection.ui.client import (
    check_health,
    predict_image,
    process_video,
    to_grayscale_jpeg,
)

BASE_URL = (
    os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/") + "/uav-thermal-detector"
)

st.set_page_config(
    page_title="UAV Thermal Detector",
    page_icon="𖥂",
    layout="wide",
)

st.title("UAV Thermal Detector")
st.caption(
    "Best results on high-altitude (60–130m) grayscale White-Hot UAV thermal imagery (HIT-UAV domain)."
)

st.markdown(
    """<style>
    .block-container { max-width: 1500px; }
    [data-testid="stVideo"] video { max-height: 550px; width: auto; margin: 0 auto; }
    </style>""",
    unsafe_allow_html=True,
)

with st.sidebar:
    page = st.radio("Page", ["Image", "Video"])
    conf = st.slider("Confidence", 0.05, 0.95, 0.35)
    frame_step = (
        st.slider("Process every N-th frame", 1, 10, 3) if page == "Video" else 1
    )
    to_grayscale = st.checkbox(
        "Convert to grayscale (White-Hot)",
        value=False,
        help="Useful for false-color thermal palettes (e.g. Ironbow/Inferno).",
    )
    api_status = check_health(BASE_URL)
    if api_status == "ok":
        st.badge(
            "API Online • Model Ready", icon=":material/check_circle:", color="green"
        )
    elif api_status == "degraded":
        st.badge(
            "API Online • Model Not Loaded", icon=":material/warning:", color="orange"
        )
    else:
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
                        data, annotated_bytes = predict_image(
                            BASE_URL,
                            uploaded_image.name,
                            img_bytes,
                            "image/jpeg" if to_grayscale else uploaded_image.type,
                            conf=conf,
                        )

                        st.session_state["img_result"] = {
                            "file_id": uploaded_image.file_id,
                            "data": data,
                            "image_bytes": annotated_bytes,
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
                    st.dataframe(
                        data["detections"], use_container_width=True, hide_index=True
                    )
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
        _, center_col, _ = st.columns([1, 2, 1])
        with center_col:
            uploaded_video = st.file_uploader(
                "Upload Video", type=["mp4", "avi", "mov"]
            )

        if uploaded_video is not None:
            col1, col2 = st.columns(2)
            with col1:
                st.video(uploaded_video)

            if st.button("Detect objects", type="primary"):
                progress_bar = st.progress(0.0)
                preview = col2.empty()

                def on_frame(progress: float, rgb) -> None:
                    progress_bar.progress(progress)
                    preview.image(
                        rgb, caption="Processing...", use_container_width=True
                    )

                try:
                    out_bytes, stats = process_video(
                        BASE_URL,
                        uploaded_video.getvalue(),
                        conf=conf,
                        frame_step=frame_step,
                        to_grayscale=to_grayscale,
                        on_frame=on_frame,
                    )
                    st.session_state["video_result"] = {
                        "file_id": uploaded_video.file_id,
                        "video_bytes": out_bytes,
                        "stats": stats,
                        "filename": f"detected_{Path(uploaded_video.name).stem}.mp4",
                    }
                except (httpx.HTTPError, ValueError) as e:
                    st.error(f"Video processing error: {e}")
                finally:
                    progress_bar.empty()
                    preview.empty()

            video_result = st.session_state.get("video_result")
            if video_result and video_result["file_id"] == uploaded_video.file_id:
                stats = video_result["stats"]
                with col2:
                    st.video(video_result["video_bytes"])

                m1, m2, m3 = st.columns(3)
                m1.metric(
                    "Processed Frames",
                    f"{stats['processed_frames']} / {stats['total_frames']}",
                )
                m2.metric("Output FPS", stats["out_fps"])
                m3.metric("Total Time", f"{stats['elapsed_s']} s")

                st.download_button(
                    "Download annotated video",
                    data=video_result["video_bytes"],
                    file_name=video_result["filename"],
                    mime="video/mp4",
                )

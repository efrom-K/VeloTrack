from io import BytesIO
import streamlit as st
from PIL import Image, UnidentifiedImageError
import torch
from engine import TRAFFIC_PROFILES, load, predict, prepare_image, render, traffic_checkpoint

st.set_page_config(page_title="VeloTrack · Car counter", page_icon="🚗")
st.title("VeloTrack")
st.caption("Count cars in a still photo. Upload → analyze → inspect the boxes.")
choices = ["coco","coco_fpn","grid"] + [k for k in TRAFFIC_PROFILES if traffic_checkpoint(k).is_file()]
kind = st.selectbox("Detector", choices, format_func=lambda k: {
    "coco":"Pretrained · COCO SSDLite","coco_fpn":"General photos · FPN640 (higher recall)","grid":"Custom · VeloTrack ResNet18",
    "traffic":"Experimental · Traffic camera (fast)",
    "traffic480":"Experimental · Traffic camera (480px)",
    "traffic_fpn":"Traffic camera · FPN640 (higher recall)"}[k])
if kind == "traffic_fpn":
    st.caption("Higher recall on the test traffic camera, slower on CPU. For ordinary photos the default stays lightweight.")
elif kind == "coco_fpn":
    st.caption("Higher recall on general photos; slower than the lightweight default. Uses official COCO weights (~74 MiB).")
elif kind in TRAFFIC_PROFILES:
    st.caption("Camera-specific confidence preset. Use COCO for general photos; check the boxes, not just the count.")
initial_confidence = TRAFFIC_PROFILES[kind][3] if kind in TRAFFIC_PROFILES else (.55 if kind == "coco_fpn" else .45)
threshold = st.slider("Minimum confidence", .05, .95, initial_confidence, .05, key=f"confidence_{kind}")
device = "cuda" if torch.cuda.is_available() else "cpu"
st.caption(f"Inference: {device.upper()}. The first pretrained run downloads model weights; photos stay on this server.")
file = st.file_uploader("Road photo", type=["jpg","jpeg","png"])
cached_load = st.cache_resource(load)
# Only this browser session's most recent inference. No photo/result in a shared cache.
key = (file.file_id, kind, device) if file is not None else None
state = st.session_state
if state.get("analysis_key") != key:
    state.pop("analysis_key", None)
    state.pop("candidates", None)
clicked = st.button("Analyze photo", type="primary", disabled=file is None)
progress = st.empty()
output = st.container(key="analysis_result")
if file is not None and (clicked or "candidates" in state):
    try:
        if file.size > 16 * 1024**2:
            raise ValueError("Maximum upload: 16 MiB.")
        with Image.open(BytesIO(file.getvalue())) as im:
            if im.width * im.height > 16_000_000:
                raise ValueError("Maximum resolution: 16 megapixels.")
            image = prepare_image(im)
        if "candidates" not in state:
            with progress.container(), st.spinner("Counting cars…"):
                state["candidates"] = predict(image, cached_load(kind,device), kind, device)
                state["analysis_key"] = key
            progress.empty()
        result, count = render(image, state["candidates"], threshold)
        output.metric("Cars detected", count)
        output.image(result, caption="Detected cars at the selected threshold",width="stretch")
        output.caption("Adjust confidence to redraw the boxes without running the detector again.")
    except (OSError,ValueError,RuntimeError,UnidentifiedImageError,Image.DecompressionBombError) as exc:
        st.error(f"Could not analyze the photo: {exc}")

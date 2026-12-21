from io import BytesIO
import streamlit as st
from PIL import Image, UnidentifiedImageError
import torch
from engine import load, detect

st.set_page_config(page_title="VeloTrack · Car counter", page_icon="🚗")
st.title("VeloTrack")
st.caption("Count cars in a still photo. Upload → analyze → inspect the boxes.")
kind = st.selectbox("Detector", ["coco","grid"], format_func=lambda k: {"coco":"Pretrained · COCO SSDLite","grid":"Custom · VeloTrack ResNet18"}[k])
threshold = st.slider("Minimum confidence", .05, .95, .45, .05)
device = "cuda" if torch.cuda.is_available() else "cpu"
st.caption(f"Inference: {device.upper()}. The first pretrained run downloads model weights; photos stay on this server.")
file = st.file_uploader("Road photo", type=["jpg","jpeg","png"])
cached_load = st.cache_resource(load)
if file and st.button("Analyze photo",type="primary"):
    try:
        if file.size > 16 * 1024**2:
            raise ValueError("Maximum upload: 16 MiB.")
        with Image.open(BytesIO(file.getvalue())) as im:
            if im.width * im.height > 16_000_000:
                raise ValueError("Maximum resolution: 16 megapixels.")
            with st.spinner("Counting cars…"):
                result,count = detect(im,cached_load(kind,device),kind,threshold,device)
        st.metric("Cars detected", count)
        st.image(result, caption="Detected cars at the selected threshold",width="stretch")
    except (OSError,ValueError,RuntimeError,UnidentifiedImageError,Image.DecompressionBombError) as exc:
        st.error(f"Could not analyze the photo: {exc}")

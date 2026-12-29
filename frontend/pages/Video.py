"""Anonymous line-crossing counts for one short clip."""
import streamlit as st
import torch

from engine import load, predict, select_boxes, traffic_checkpoint
from passages import Line
from video_analysis import analyze

st.set_page_config(page_title="VeloTrack · Video")
st.title("Video passages")
st.caption("Count cars crossing a line in a fixed-camera clip. IDs last for this clip only.")
video = st.file_uploader("Road video", type=["mp4"], help="H.264 MP4 · 30 seconds · 16 MiB · Full HD · 60 fps max.")
kinds = {"coco": "General · SSDLite", "coco_fpn": "General · FPN640"}
if traffic_checkpoint("traffic_fpn").is_file():
    kinds["traffic_fpn"] = "Traffic camera · FPN640"
kind = st.selectbox("Video detector",list(kinds),format_func=kinds.get)
confidence = st.slider("Minimum confidence", .05,.95, .45 if kind=="coco" else .55, .05,key=f"video_confidence_{kind}")
axis = st.radio("Counting line",["Vertical","Horizontal"],horizontal=True).lower()
pos = st.slider("Line position (%)",5,95,50,
                help="Measured from the left for a vertical line, from the top for a horizontal line.")
st.caption("Counts both directions separately. A car must be seen on both sides; a parked car is not a passage.")
key = (video.file_id, kind, confidence, axis, pos) if video else None
if key != st.session_state.get("video_result_key"):
    st.session_state.pop("video_report",None)
if st.button("Count passages",type="primary",disabled=not video):
    progress = st.progress(0,text="Opening clip…")
    try:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        cached_load = st.cache_resource(load)
        def detect_frame(im):
            model = cached_load(kind,device)
            candidates = predict(im,model,kind,device)
            return select_boxes(candidates,im.size,confidence)[0].tolist()
        report = analyze(video.getbuffer(),detect_frame,Line(axis,pos/100),
                         lambda i,n:progress.progress(i/n,text=f"Checking frame {i} of {n}"))
        st.session_state.video_result_key = key
        st.session_state.video_report = report
    except (ValueError,RuntimeError,OSError) as exc:
        st.session_state.pop("video_report",None)
        st.error(f"Could not analyze video: {exc}")
    finally:
        progress.empty()
if report := st.session_state.get("video_report"):
    st.subheader("Passages")
    columns = st.columns(2)
    for col,(direction,count) in zip(columns,report.counts.items()):
        col.metric(direction.replace("-"," ").capitalize(),count)
    st.video(report.video,format="video/mp4")
    st.caption(f"{report.frames} sampled frames at 5 fps. Review the yellow line and temporary IDs before relying on counts.")
    st.download_button("Download events (CSV)",report.csv,"passages.csv","text/csv")
    st.download_button("Download annotated clip",report.video,"passages.mp4","video/mp4")

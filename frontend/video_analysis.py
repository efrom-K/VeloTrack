"""Bounded local MP4 decoding, car tracking and anonymous event export."""
import csv
import io
import json
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw
from passages import PassageCounter

MAX_BYTES = 16 * 1024**2
SECONDS, FPS = 30, 5
FMT = ["-protocol_whitelist", "file", "-f", "mov", "-enable_drefs", "0"]


def run_media(args, timeout=30):
    if not shutil.which(args[0]):
        raise ValueError("Install FFmpeg (ffmpeg and ffprobe) to use video mode.")
    try:
        return subprocess.run(args, stdin=subprocess.DEVNULL, capture_output=True,
                              timeout=timeout, check=True).stdout
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        raise ValueError("The clip could not be processed. Use a short H.264 MP4.") from exc


def check_stream(path):
    data = json.loads(run_media(["ffprobe","-v","error",*FMT, "-select_streams","v:0",
        "-show_entries","stream=codec_name,width,height,avg_frame_rate:format=duration",
        "-of","json",str(path)], 10))
    streams = data.get("streams", [])
    if not streams or streams[0].get("codec_name") != "h264":
        raise ValueError("Use an MP4 with H.264 video.")
    s = streams[0]
    try:
        duration = float(data["format"]["duration"])
        w, h = int(s["width"]), int(s["height"])
        n, d = map(int,s["avg_frame_rate"].split("/"))
        fps = n / d
    except (KeyError, ValueError, ZeroDivisionError, TypeError) as exc:
        raise ValueError("Missing or unreadable clip metadata.") from exc
    if not (0 < duration <= SECONDS and 0 < fps <= 60.01 and 0 < w <= 1920
            and 0 < h <= 1920 and w*h <= 1920*1080):
        raise ValueError("Limit: 30 seconds, Full HD, 60 fps (portrait or landscape).")
    return duration


@dataclass(frozen=True)
class Report:
    video: bytes
    csv: str
    counts: dict
    frames: int


def analyze(data, detector, line, progress=None):
    if not 0 < len(data) <= MAX_BYTES:
        raise ValueError("Maximum upload: 16 MiB.")
    with tempfile.TemporaryDirectory(prefix="velotrack-video-") as tmp:
        folder = Path(tmp)
        clip = folder/"input.mp4"
        clip.write_bytes(data)
        check_stream(clip)
        # Hard count and time limits also protect against incorrect stream metadata.
        pattern = str(folder/"frame-%04d.jpg")
        run_media(["ffmpeg","-v","error","-nostdin","-xerror","-threads","2",*FMT,
            "-i",str(clip),"-map","0:v:0","-an","-sn","-dn","-vf",
            f"fps={FPS},scale=640:640:force_original_aspect_ratio=decrease:force_divisible_by=2,setsar=1",
            "-frames:v",str(SECONDS*FPS+1),"-threads","2","-q:v","3",pattern])
        frames = sorted(folder.glob("frame-*.jpg"))
        if not 0 < len(frames) <= SECONDS*FPS:
            raise ValueError("No usable frames, or the clip exceeds 30 seconds.")
        counter = PassageCounter(line)
        start = time.monotonic()
        for i,path in enumerate(frames):
            if time.monotonic()-start > 180:
                raise ValueError("Inference exceeded three minutes. Try a shorter clip.")
            with Image.open(path) as src:
                im = src.convert("RGB")
            w,h = im.size
            boxes = [tuple(v/(w if j%2==0 else h) for j,v in enumerate(box))
                     for box in detector(im)]
            tracks = counter.update(i/FPS, boxes)
            draw = ImageDraw.Draw(im)
            p = round(line.position * (w if line.axis=="vertical" else h))
            draw.line((p,0,p,h) if line.axis=="vertical" else (0,p,w,p),
                      width=3,fill="#ffd352")
            for tr in tracks:
                b = tuple(round(v*(w-1 if j%2==0 else h-1)) for j,v in enumerate(tr.box))
                draw.rectangle(b, outline="#22dca3",width=2)
                draw.text((b[0]+2,b[1]+1),f"#{tr.id}",fill="white",stroke_width=1,stroke_fill="black")
            draw.text((6,6),f"{i/FPS:.1f}s  |  passes: {len(counter.events)}",
                      fill="white",stroke_width=2,stroke_fill="black")
            im.save(path,quality=86)
            if progress:
                progress(i+1, len(frames))
        result = folder/"annotated.mp4"
        run_media(["ffmpeg","-v","error","-nostdin","-framerate",str(FPS),"-i",pattern,
                   "-an","-c:v","libx264","-threads","2","-pix_fmt","yuv420p",
                   "-crf","25","-movflags","+faststart",str(result)])
        counts = {line.direction(1):0, line.direction(-1):0}
        stream = io.StringIO()
        out = csv.writer(stream)
        out.writerow(["time_s", "clip_track_id", "direction"])
        for event in counter.events:
            counts[event.direction] += 1
            out.writerow([event.seconds,event.track_id,event.direction])
        return Report(result.read_bytes(), stream.getvalue(), counts, len(frames))

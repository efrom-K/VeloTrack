import csv
import io
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from PIL import Image, ImageDraw
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"frontend"))
from passages import Line
from video_analysis import analyze, MAX_BYTES


def synthetic(path, duration=2, fps=5):
    frames=[]
    for i in range(duration*fps):
        im=Image.new("RGB",(200,100),"black")
        draw=ImageDraw.Draw(im)
        left=55+i*8
        draw.rectangle((left,30,left+20,50),fill="white")
        frames.append(im.tobytes())
    subprocess.run(["ffmpeg","-v","error","-f","rawvideo","-pix_fmt","rgb24","-s","200x100",
        "-r",str(fps),"-i","pipe:0","-c:v","libx264","-pix_fmt","yuv420p",str(path)],
        input=b"".join(frames),check=True)


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"),"FFmpeg unavailable")
class VideoTests(unittest.TestCase):
    def test_encode_decode_render_csv(self):
        # A deterministic detector isolates video/tracker logic from model quality.
        with tempfile.TemporaryDirectory() as d:
            clip=Path(d)/"synthetic.mp4"
            synthetic(clip)
            def detector(im):
                return [im.convert("L").point(lambda x:255 if x>150 else 0).getbbox()]
            result=analyze(clip.read_bytes(),detector,Line())
            self.assertEqual(result.frames,10)
            self.assertEqual(result.counts,{"left-to-right":1,"right-to-left":0})
            self.assertIn(b"ftyp",result.video[:32])
            self.assertEqual(list(csv.DictReader(io.StringIO(result.csv)))[0]["clip_track_id"],"1")

    def test_refuse_long_clip_before_inference(self):
        with tempfile.TemporaryDirectory() as d:
            clip=Path(d)/"long.mp4"
            subprocess.run(["ffmpeg","-v","error","-f","lavfi","-i","color=size=64x64:rate=1",
                "-t","31","-c:v","libx264","-pix_fmt","yuv420p",str(clip)],check=True)
            with self.assertRaisesRegex(ValueError,"30 seconds"):
                analyze(clip.read_bytes(),lambda im:self.fail("unexpected inference"),Line())

    def test_limits_and_corrupt_file(self):
        for data in (b"",b"1234",bytearray(MAX_BYTES+1)):
            with self.assertRaises(ValueError): analyze(data,None,Line())

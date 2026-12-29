"""Upload a generated clip through the real app. Use a permitted car crop for positive E2E."""
import argparse
import csv
import tempfile
import subprocess
from pathlib import Path
from PIL import Image,ImageDraw
from playwright.sync_api import sync_playwright,expect


def build_clip(folder, photo, rect):
    if photo:
        with Image.open(photo) as im:
            x,y,w,h = rect
            tile=im.convert("RGB").crop(tuple(round(v*s) for v,s in zip(
                (x-w*.54,y-h*.54,x+w*.54,y+h*.54),im.size*2)))
        tile.thumbnail((150,90))
    else:
        tile=Image.new("RGB",(75,40),"lightgray")
        ImageDraw.Draw(tile).rectangle((5,8,66,34),fill="crimson")
    frames=[]
    for i in range(21):
        im=Image.new("RGB",(480,240),(107,106,108))
        im.paste(tile,(round(240-tile.width/2+(i-10)*12),120-tile.height//2))
        frames.append(im.tobytes())
    p=folder/"sample.mp4"
    subprocess.run(["ffmpeg","-v","error","-f","rawvideo","-pix_fmt","rgb24","-s","480x240",
        "-r","5","-i","pipe:0","-c:v","libx264","-pix_fmt","yuv420p",str(p)],
        input=b"".join(frames),check=True)
    return p


def check(url, photo, rect, expect_count):
    with tempfile.TemporaryDirectory() as d,sync_playwright() as pw:
        folder=Path(d)
        clip=build_clip(folder,photo,rect)
        browser=pw.chromium.launch(channel="chrome",headless=True)
        page=browser.new_page(viewport={"width":1280,"height":800})
        page.goto(url)
        expect(page.get_by_role("heading",name="VeloTrack",exact=True)).to_be_visible(timeout=60000)
        page.get_by_role("link",name="Video",exact=True).click()
        expect(page.get_by_role("heading",name="Video passages")).to_be_visible()
        combo=page.get_by_role("combobox")
        combo.click()
        page.get_by_role("option",name="General · FPN640").click()
        upload=page.locator("input[type=file]")
        upload.set_input_files(str(clip))
        page.get_by_role("button",name="Count passages").click()
        heading=page.get_by_role("heading",name="Passages",exact=True)
        expect(heading).to_be_visible(timeout=120000)
        metrics=page.locator('[data-testid="stMetricValue"]')
        values=[int(v) for v in metrics.all_text_contents()]
        if expect_count is not None:
            assert values==[expect_count,0],values
        assert page.locator("video").count()==1
        with page.expect_download() as downloaded:
            page.get_by_text("Download events (CSV)",exact=True).click()
        with downloaded.value.path().open() as f:
            events=list(csv.DictReader(f))
        assert len(events)==sum(values)
        with page.expect_download() as downloaded:
            page.get_by_text("Download annotated clip",exact=True).click()
        assert b"ftyp" in downloaded.value.path().read_bytes()[:32]
        page.get_by_text("Horizontal",exact=True).click()
        expect(heading).to_have_count(0)
        page.get_by_role("button",name="Count passages").click()
        expect(heading).to_be_visible(timeout=120000)
        if expect_count is not None:
            assert [int(v) for v in metrics.all_text_contents()]==[0,0]
        print(f"Upload + model + 21-frame MP4 + CSV passed; vertical counts: {values}; horizontal: {metrics.all_text_contents()}")
        upload.set_input_files({"name":"bad.mp4","mimeType":"video/mp4","buffer":b"invalid"})
        page.get_by_role("button",name="Count passages").click()
        expect(page.get_by_text("Could not analyze video:",exact=False)).to_be_visible(timeout=30000)
        expect(heading).to_have_count(0)
        page.set_viewport_size({"width":390,"height":844})
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
        browser.close()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url",required=True)
    p.add_argument("--photo",type=Path)
    p.add_argument("--crop",type=float,nargs=4,metavar=("CX","CY","W","H"))
    p.add_argument("--expect-count",type=int)
    args=p.parse_args()
    if args.photo and not args.crop: p.error("--photo needs normalized --crop CX CY W H")
    check(args.url,args.photo,args.crop,args.expect_count)

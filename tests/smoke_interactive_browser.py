"""Check actual Streamlit upload, threshold reruns and invalidation on a live loopback app."""
import argparse
import io
import sys
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright, expect

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"frontend"))
from engine import load,predict,prepare_image,select_boxes

p=argparse.ArgumentParser(description=__doc__)
p.add_argument("--url",required=True)
p.add_argument("--image",required=True,type=Path)
a=p.parse_args()
with Image.open(a.image) as f:
    im=prepare_image(f)
m=load("coco_fpn")
c=predict(im,m,"coco_fpn")
expected={t:str(len(select_boxes(c,im.size,t)[0])) for t in (.05,.55,.95)}
assert expected[.05]!=expected[.95], "Use a real fixture whose count changes across the slider."
buffer=io.BytesIO()
Image.new("RGB",(128,96),"gray").save(buffer,"JPEG")
with sync_playwright() as pw:
    chrome=pw.chromium.launch(channel="chrome",headless=True)
    for width in (1280,390):
        page=chrome.new_page(viewport={"width":width,"height":850})
        page.goto(a.url)
        expect(page.get_by_role("heading",name="VeloTrack")).to_be_visible(timeout=60000)
        combo=page.get_by_role("combobox")
        expect(page.get_by_text("Pretrained · COCO SSDLite",exact=True)).to_be_visible()
        combo.click()
        page.get_by_role("option",name="General photos · FPN640 (higher recall)").click()
        upload=page.locator("input[type=file]")
        upload.set_input_files(str(a.image.resolve()))
        button=page.get_by_role("button",name="Analyze photo")
        button.click()
        result=page.locator('[data-testid="stMetricValue"]')
        expect(result).to_have_text([expected[.55]],timeout=60000)
        slider=page.get_by_role("slider")
        for key,t in (("ArrowRight",.95),("ArrowLeft",.05)):
            slider.focus()
            for _ in range(20):
                current=float(slider.get_attribute("aria-valuenow"))
                if abs(current-t)<1e-6:
                    break
                slider.press(key)
            assert abs(float(slider.get_attribute("aria-valuenow"))-t)<1e-6, slider.get_attribute("aria-valuenow")
            expect(result).to_have_text([expected[t]],timeout=60000)
            expect(page.locator('[data-testid="stImage"] img')).to_be_visible()
            page.wait_for_function(
                """() => { const i = document.querySelector('[data-testid="stImage"] img');
                    return i && i.complete && i.naturalWidth > 0; }"""
            )
        upload.set_input_files({"name":a.image.name,"mimeType":"image/jpeg","buffer":buffer.getvalue()})
        expect(result).to_have_count(0,timeout=30000)
        button.click()
        expect(result).to_be_visible(timeout=60000)
        combo.click()
        page.get_by_role("option",name="Pretrained · COCO SSDLite").click()
        expect(result).to_have_count(0,timeout=30000)
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
        page.close()
        print(f"{width}px: default unchanged, FPN real upload {expected}, live redraw, no stale result after replacement or model switch")
    chrome.close()

"""Optional actual-browser upload+inference test (needs Chrome, playwright, weights)."""

import argparse
import sys
from pathlib import Path

from PIL import Image
from playwright.sync_api import expect, sync_playwright

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "frontend"))
from engine import TRAFFIC_PROFILES, detect, load

p = argparse.ArgumentParser()
p.add_argument("--url", required=True)
p.add_argument("--image", required=True, type=Path)
a = p.parse_args()
with Image.open(a.image) as image:
    expected = {
        kind: str(
            detect(
                image,
                load(kind),
                kind,
                TRAFFIC_PROFILES[kind][3] if kind in TRAFFIC_PROFILES else 0.45,
            )[1]
        )
        for kind in ("coco", "traffic", "traffic480")
    }
with sync_playwright() as pw:
    browser = pw.chromium.launch(channel="chrome", headless=True)
    for width in (1280, 390):
        page = browser.new_page(viewport={"width": width, "height": 850})
        page.goto(a.url)
        expect(page.get_by_role("heading", name="VeloTrack")).to_be_visible(
            timeout=45000
        )
        page.locator("input[type=file]").set_input_files(str(a.image.resolve()))
        for kind, name in (
            ("coco", "Pretrained · COCO SSDLite"),
            ("traffic", "Experimental · Traffic camera (fast)"),
            ("traffic480", "Experimental · Traffic camera (480px)"),
        ):
            if kind != "coco":
                page.get_by_role("combobox").click()
                page.get_by_role("option", name=name).click()
            page.get_by_role("button", name="Analyze photo").click()
            expect(page.locator('[data-testid="stMetricValue"]')).to_have_text(
                expected[kind], timeout=60000
            )
            expect(page.locator('[data-testid="stImage"] img')).to_be_visible()
            assert page.evaluate(
                "document.documentElement.scrollWidth <= window.innerWidth"
            )
        page.close()
        print(
            f"{width}px: uploaded road image, all three detectors, counts {expected}, annotated picture and no overflow"
        )
    browser.close()

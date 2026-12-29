"""Offline camera profile guardrails; no network, weights, or images required."""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "frontend"))
from engine import TRAFFIC_PROFILES, detect, load
from traffic_fpn import input_for


class CameraFpnTests(unittest.TestCase):
    def test_preset_and_no_missing_or_corrupt_fallback(self):
        self.assertEqual(TRAFFIC_PROFILES["traffic_fpn"][3], 0.55)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "candidate.pth"
            with patch.dict(os.environ, VELOTRACK_FPN_WEIGHTS=str(p)):
                with self.assertRaises(FileNotFoundError):
                    load("traffic_fpn")
                p.write_bytes(b"not a checkpoint")
                with patch(
                    "torch.load", side_effect=AssertionError("must check digest first")
                ):
                    with self.assertRaisesRegex(ValueError, "SHA-256"):
                        load("traffic_fpn")

    def test_full_size_coordinates_after_thumbnail(self):
        im = Image.new("RGB", (2400, 1200))
        x, scale = input_for(im)
        self.assertEqual(tuple(x.shape), (3, 600, 1200))
        self.assertEqual(scale, (2.0, 2.0, 2.0, 2.0))

        class Fixture(torch.nn.Module):
            def forward(self, _):
                return [
                    dict(
                        labels=torch.tensor([3]),
                        scores=torch.tensor([0.75]),
                        boxes=torch.tensor([[10.0, 20.0, 100.0, 90.0]]),
                    )
                ]

        canvas, count = detect(im, Fixture(), "traffic_fpn", 0.55)
        self.assertEqual((canvas.size, count), (im.size, 1))
        self.assertEqual(canvas.getpixel((20, 40)), (0, 180, 120))
        self.assertEqual(canvas.getpixel((10, 20)), (0, 0, 0))

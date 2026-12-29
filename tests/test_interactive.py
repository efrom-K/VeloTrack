"""Threshold redraws reuse model output and preserve car selection and grid NMS."""
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import torch
from PIL import Image, ImageChops

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "frontend"))
import engine


class TestInteractive(unittest.TestCase):
    def test_quality_uses_official_general_weights(self):
        with patch.object(engine, "fasterrcnn_mobilenet_v3_large_fpn") as make:
            engine.load("coco_fpn")
            make.assert_called_once_with(weights=engine.FasterRCNN_MobileNet_V3_Large_FPN_Weights.COCO_V1,
                                         min_size=640,max_size=960)

    def test_road_and_general_fpn_share_coordinate_reprojection(self):
        im = Image.new("RGB",(2400,1200))
        pred = dict(labels=torch.tensor([3,8,3]), scores=torch.tensor([.75,.95,.25]),
                    boxes=torch.tensor([[10.,20.,100.,90.],[3.,5.,8.,12.],[200.,210.,300.,250.]]))
        for kind in ("coco_fpn","traffic_fpn"):
            m = Mock(return_value=[pred])
            out = engine.predict(im,m,kind)
            for threshold,count in ((.05,2),(.75,1),(.95,0),(.25,2)):
                picture,n = engine.render(im,out,threshold)
                self.assertEqual(n,count)
                if n:
                    self.assertEqual(picture.getpixel((20,40)),(0,180,120))
            m.assert_called_once()
            self.assertEqual(im.getpixel((20,40)),(0,0,0))
            self.assertEqual(tuple(out.boxes.shape),(2,4))

    def test_grid_refilter_matches_direct_per_threshold(self):
        im = Image.new("RGB",(64,64))
        grid = torch.zeros(7,7,5)
        grid[0,0]=torch.tensor([.8,.99,.3,.7,.7])
        grid[0,1]=torch.tensor([.7,0.,.3,.7,.7])
        m=Mock(return_value=grid[None])
        out=engine.predict(im,m,"grid")
        for t in (.05,.7,.75,.9):
            b,s=engine.grid_boxes(grid,im.size,t)
            cb,cs=engine.select_boxes(out,im.size,t)
            torch.testing.assert_close(b,cb)
            torch.testing.assert_close(s,cs)
        m.assert_called_once()

    def test_same_pixels_and_count_for_convenience_api(self):
        im=Image.new("RGB",(20,20))
        m=Mock(return_value=[dict(labels=torch.tensor([3]),scores=torch.tensor([.45]),
                                   boxes=torch.tensor([[1.,2.,9.,10.]]))])
        original,n1=engine.detect(im,m,"coco",.45)
        cached,n2=engine.render(im,engine.predict(im,m,"coco"),.45)
        self.assertEqual((n1,n2),(1,1))
        self.assertIsNone(ImageChops.difference(original,cached).getbbox())

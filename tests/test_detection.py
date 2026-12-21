import os, sys, unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"frontend"))
import torch
from PIL import Image
from engine import grid_boxes, detect, load

class Fixtures(unittest.TestCase):
    def test_empty(self):
        b,_=grid_boxes(torch.zeros(7,7,5),(100,80),.45)
        self.assertEqual(len(b),0)
    def test_clipping_and_suppression(self):
        g=torch.zeros(7,7,5)
        g[0,0]=torch.tensor([.9,.99,.1,.7,.7])
        g[0,1]=torch.tensor([.8,0,.1,.7,.7])
        b,s=grid_boxes(g,(100,80),.45)
        self.assertEqual(b.shape,(1,4))
        self.assertEqual(b[0,:2].tolist(),[0,0])
    def test_cars_only(self):
        class Mock:
            def __call__(self,_):
                return [dict(labels=torch.tensor([1,3,3]), scores=torch.tensor([.9,.8,.2]), boxes=torch.tensor([[1.,2.,4.,5.]]*3))]
        result,n=detect(Image.new("L",(10,10)),Mock(),"coco")
        self.assertEqual(n,1)
        self.assertEqual(result.mode,"RGB")
    def test_missing_is_not_random(self):
        with patch.dict(os.environ,VELOTRACK_WEIGHTS="/not/a/checkpoint"), self.assertRaises(FileNotFoundError):
            load("grid")
    def test_bad_threshold(self):
        with self.assertRaises(ValueError):
            detect(Image.new("RGB",(10,10)),None,"grid",-1)

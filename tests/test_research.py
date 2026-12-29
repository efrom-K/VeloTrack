import sys
import unittest
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'research'))
from evaluate import supplemental,match,metrics

class ResearchControls(unittest.TestCase):
    def test_baseline_preserved(self):
        baseline=torch.tensor([[0.,0.,4.,4.]])
        bs=torch.tensor([.55]); boxes=torch.tensor([[0.,0.,4.,4.],[6.,6.,9.,9.],[6.,6.,9.,9.]])
        b,s=supplemental(baseline,bs,boxes,torch.tensor([.99,.9,.8]),torch.tensor([0,0,1]),.75,False)
        self.assertTrue(torch.equal(b[0],baseline[0]));self.assertEqual(len(b),2)
    def test_only_distinct_tiles_confirm(self):
        e=torch.empty((0,4));s=torch.empty(0);boxes=torch.tensor([[0.,0.,4.,4.],[0.,0.,4.,4.]])
        score=torch.tensor([.9,.8])
        self.assertEqual(len(supplemental(e,s,boxes,score,torch.tensor([0,0]),.45,True)[0]),0)
        self.assertEqual(len(supplemental(e,s,boxes,score,torch.tensor([0,1]),.45,True)[0]),1)
    def test_one_to_one(self):
        gt=torch.tensor([[0.,0.,4.,4.]])
        r=match('a',torch.cat((gt,gt)),torch.tensor([.9,.8]),gt,['small'])
        self.assertEqual((metrics([r])['tp'],metrics([r])['fp'],metrics([r])['fn']),(1,1,0))

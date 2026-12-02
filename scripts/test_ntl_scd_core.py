import unittest
import numpy as np
import torch
from ntl_scd_core import collapse_logits, DensityHead, cyclic_context, score_sources
class TestSCD(unittest.TestCase):
    def test_exact_partition(self):
        z=torch.tensor([[1.,2.,3.,4.]])
        p=collapse_logits(z,torch.tensor([0,2])).exp()
        full=z.softmax(-1)
        self.assertTrue(torch.allclose(p,torch.stack([full[:,0],full[:,2],full[:,1]+full[:,3]],1)))
    def test_true_source_condition_and_normalization(self):
        torch.manual_seed(0)
        h=DensityHead(4,3,2,2)
        x=torch.randn(5,4); base=torch.randn(5,3).log_softmax(-1);y=torch.tensor([0,1,0,1,0]);t=torch.tensor([0,1,2,1,0])
        scores=h(x,base,y)
        self.assertTrue(torch.allclose(scores,base,atol=1e-6))
        loss=-scores.gather(1,t[:,None]).mean();loss.backward()
        self.assertGreater(float(h.bias.grad.abs().sum()),0)
        with torch.no_grad():h.bias[1,1]=3
        all_scores=score_sources(h,x,base,t,2)
        self.assertTrue(torch.allclose(all_scores[:,0],h(x,base,torch.zeros(5,dtype=torch.long)).gather(1,t[:,None]).squeeze(1)))
        self.assertTrue(torch.allclose(h(x,base,y).exp().sum(1),torch.ones(5)))
        self.assertGreater(float(all_scores[1,1].detach()),float(all_scores[1,0].detach()))
    def test_context_never_crosses_document(self):
        p=cyclic_context(np.array([0,3,7,8]))
        self.assertEqual(p.tolist(),[1,2,0,5,6,3,4,7])
        self.assertEqual(sorted(p.tolist()),list(range(8)))
if __name__=='__main__':unittest.main()

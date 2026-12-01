import unittest,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'scripts'))
import numpy as np
import torch
from ntl_rci_core import plan_epoch,reference_loss,bank_scores,shuffle_by_prompt
class RCI(unittest.TestCase):
    def test_episode_coverage_and_pairs(self):
        labels=np.tile(np.arange(18),4);prompts=np.repeat(np.arange(4),18)
        labels=np.delete(labels,5);prompts=np.delete(prompts,5)
        batches=plan_epoch(prompts,labels,[list(range(5)),list(range(5,10)),list(range(10,14)),list(range(14,18))],np.random.default_rng(4))
        self.assertEqual(sorted(np.concatenate([a for a,k in batches]).tolist()),list(range(71)))
        self.assertEqual(sum(k==0 for a,k in batches),1)
        for a,k in batches:
            if k:
                self.assertTrue(np.array_equal(labels[a[:k]],labels[a[k:]]));self.assertNotEqual(prompts[a[0]],prompts[a[-1]])
    def test_reference_discrimination_and_grad(self):
        good=torch.cat([torch.eye(3),torch.eye(3)]).requires_grad_();bad=torch.cat([torch.eye(3),torch.eye(3).roll(1,0)])
        g=reference_loss(good,3);b=reference_loss(bad,3)
        self.assertLess(float(g.detach()),0.001);self.assertGreater(float(b),9);g.backward();self.assertTrue(torch.isfinite(good.grad).all())
    def test_bank_scoring_and_label_shuffle(self):
        q=torch.eye(3);bank=torch.eye(3).repeat(2,1);y=np.tile(np.arange(3),2);p=np.repeat(np.arange(2),3)
        a=bank_scores(q,bank,y,3);self.assertEqual(a.argmax(1).tolist(),[0,1,2]);self.assertTrue(torch.allclose(a.diag(),torch.full((3,),10.)))
        sh=shuffle_by_prompt(p,y,np.random.default_rng(4));self.assertEqual(sorted(sh.tolist()),sorted(y.tolist()));self.assertFalse(np.array_equal(sh,y))
if __name__=='__main__':unittest.main()

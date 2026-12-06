import unittest
import numpy as np
from scripts.ntl_standalone_experts import LABELS, Evidence, assemble, atlas_evidence, ReliabilityFusion

class TestStandalone(unittest.TestCase):
    def setUp(self):
        self.ids=('a','b','c')
        self.z=np.zeros((3,18));self.z[:,4]=3
    def test_alignment_by_identity_not_position(self):
        a=Evidence('encoder','text',self.ids,LABELS,self.z)
        b=Evidence('atlas','density',self.ids[::-1],LABELS[::-1],self.z[::-1,::-1])
        x,groups=assemble([a,b],self.ids)
        np.testing.assert_allclose(x[:,0],x[:,1]);self.assertEqual(groups,('text','density'))
    def test_reject_missing_row_or_wrong_label(self):
        for b in [Evidence('bad','text',('a','b','x'),LABELS,self.z),Evidence('bad','text',self.ids,(*LABELS[:-1],LABELS[0]),self.z)]:
            with self.assertRaises(ValueError):assemble([b],self.ids)
    def test_atlas_product_uses_all_sources(self):
        z=np.full((18,7),-3.0);z[9]=-1.0
        p=atlas_evidence(z)
        self.assertEqual(p.shape,(18,));self.assertEqual(int(p.argmax()),9)
        self.assertAlmostEqual(float(np.exp(p).sum()),1)
    def test_duplicate_family_not_extra_weight(self):
        z=np.stack([self.z,np.roll(self.z,1,axis=-1)],axis=1)
        p=ReliabilityFusion(('a','b')).predict(z)
        z2=np.stack([self.z,self.z,np.roll(self.z,1,axis=-1)],axis=1)
        np.testing.assert_allclose(p,ReliabilityFusion(('a','a','b')).predict(z2),atol=1e-12)
    def test_calibration_rejects_seen_evaluation_rows(self):
        z=np.stack([self.z,self.z],axis=1)
        with self.assertRaises(ValueError):ReliabilityFusion(('a','b')).fit(z,[LABELS[4]]*3,calibration_groups=('p1','p2','p3'),evaluation_groups=('p2',),admitted_calibration=False)
    def test_trainable_reliability_learns_from_independent_fixture(self):
        rng=np.random.default_rng(6);n=180;truth=np.arange(n)%18
        x=rng.normal(0,.1,(n,2,18));x[np.arange(n),0,truth]+=3;x[np.arange(n),1,(truth+1)%18]+=5
        f=ReliabilityFusion(('encoder','likelihood'))
        base=f.predict(x)
        f.fit(x[:90],[LABELS[i] for i in truth[:90]],calibration_groups=tuple(f'c{i}' for i in range(90)),evaluation_groups=tuple(f'e{i}' for i in range(90)),admitted_calibration=True)
        before=-np.log(base[90:, :][np.arange(90),truth[90:]]).mean();after=-np.log(f.predict(x[90:])[np.arange(90),truth[90:]]).mean()
        self.assertLess(after,before);self.assertGreater(np.mean(f.predict(x[90:]).argmax(-1)==truth[90:]),.95)
    def test_reject_nonfinite(self):
        z=self.z.copy();z[0,0]=np.nan
        with self.assertRaises(ValueError):assemble([Evidence('bad','text',self.ids,LABELS,z)],self.ids)
if __name__=='__main__':unittest.main()

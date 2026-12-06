import tempfile
import unittest
from pathlib import Path
import numpy as np
from scripts.ntl_standalone_experts import LABELS,Evidence
from scripts.ntl_joint_decoder_20261206 import JointDecoder,FAMILIES,predict_full

class TestJoint(unittest.TestCase):
    def setUp(self):
        self.y=np.tile(np.arange(18),20)
        rng=np.random.default_rng(23)
        self.z=rng.normal(0,.25,(len(self.y),2,18))
        self.z[np.arange(len(self.y)),0,self.y]+=3
        self.z[np.arange(len(self.y)),1,(self.y+1)%18]+=3
        self.s={0:rng.normal(0,.25,(len(self.y),5))}
        # reliable Claude specialist, random on out-of-family rows
        mask=self.y<5
        self.s[0][np.flatnonzero(mask),self.y[mask]]+=5
        self.cut=180
    def fit(self):
        d=JointDecoder(("discriminative","generative"),(0,))
        return d.fit(self.z[:180],{0:self.s[0][:180]},
                     [LABELS[y] for y in self.y[:180]],
                     calibration_groups=[f"c{i//18}" for i in range(180)],
                     evaluation_groups=[f"v{i}" for i in range(10)],admitted=True)
    def test_fit_predict_save_load(self):
        d=self.fit();p=d.predict(self.z[180:],{0:self.s[0][180:]})
        np.testing.assert_allclose(p.sum(-1),1,atol=1e-12)
        self.assertGreater((p.argmax(-1)==self.y[180:]).mean(),.95)
        with tempfile.TemporaryDirectory() as td:
            f=Path(td)/"joint.json";d.save(f)
            np.testing.assert_allclose(JointDecoder.load(f).predict(
                self.z[180:],{0:self.s[0][180:]}),p)
    def test_reject_unadmitted_or_overlapping(self):
        d=JointDecoder(("discriminative","generative"),(0,))
        truth=[LABELS[y] for y in self.y]
        for admit,eval_groups in [(False,["v"]),(True,["c"])]:
            with self.assertRaises(ValueError):
                d.fit(self.z,self.s,truth,calibration_groups=["c"]*len(truth),
                      evaluation_groups=eval_groups,admitted=admit)
        with self.assertRaises(RuntimeError):d.predict(self.z,self.s)
    def test_family_mass_preserved_by_specialist(self):
        d=self.fit()
        a=d.predict(self.z[180:],{0:self.s[0][180:]})
        b=d.predict(self.z[180:],{0:self.s[0][180:,::-1]})
        for g in FAMILIES:
            np.testing.assert_allclose(a[:,g].sum(1),b[:,g].sum(1),atol=1e-12)
    def test_id_and_label_alignment(self):
        d=self.fit();ids=tuple(str(i) for i in range(180))
        z=self.z[180:];s=self.s[0][180:]
        a=Evidence("disc","discriminative",ids,LABELS,z[:,0])
        b=Evidence("gen","generative",ids[::-1],LABELS[::-1],z[::-1,1,::-1])
        c=Evidence("claude","specialist",ids[::-1],LABELS[:5][::-1],s[::-1,::-1])
        np.testing.assert_allclose(predict_full(d,[a,b],{0:c},ids),
                                   d.predict(z,{0:s}),atol=1e-12)
if __name__=="__main__":unittest.main()

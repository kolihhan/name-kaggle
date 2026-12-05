"""Independent full-18 joint decoder. Fit only on admitted calibration predictions.
No champion predictions, class quotas, test-time fitting, or borrowed fusion code.
Input is private, row-aligned logits with provenance checked by the caller.
"""
import json
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
from scipy.optimize import minimize
from scripts.ntl_standalone_experts import LABELS, assemble

FAMILIES=(tuple(range(5)),tuple(range(5,9)),tuple(range(9,11)),
          tuple(range(11,16)),(16,),(17,))
FAMILY_OF=np.array([next(i for i,g in enumerate(FAMILIES) if k in g)
                    for k in range(18)])
VERSION=1

def normalize(z):
    z=np.asarray(z,dtype=np.float64)
    if not np.isfinite(z).all(): raise ValueError("nonfinite scores")
    return z-logsumexp(z,axis=-1,keepdims=True)

def specialist_scores(experts,ids):
    """Map optional within-family experts; each has exact named labels and ids."""
    out={}
    ids=tuple(ids)
    for family,e in experts.items():
        if not isinstance(family,int) or family not in range(4):
            raise ValueError("invalid specialist family")
        expected=tuple(LABELS[i] for i in FAMILIES[family])
        if (len(e.labels)!=len(expected) or set(e.labels)!=set(expected)
                or len(e.ids)!=len(ids) or set(e.ids)!=set(ids)
                or np.asarray(e.scores).shape!=(len(ids),len(expected))):
            raise ValueError("specialist axes mismatch")
        rows={v:i for i,v in enumerate(e.ids)}
        cols={v:i for i,v in enumerate(e.labels)}
        out[family]=normalize(np.asarray(e.scores)[np.ix_(
            [rows[i] for i in ids],[cols[v] for v in expected])])
    return out

class JointDecoder:
    """A hierarchical log-linear classifier, trained jointly on full-18 truth.

    Each representation family contributes once (mean of its probability
    vectors). Learn separate nonnegative expert weights at provider level
    and within provider. A specialist contributes only conditional evidence,
    never fabricates scores for other labels. Class-balanced log loss, fixed
    L2 regularization, no class-specific posthoc overrides.
    """
    def __init__(self,expert_groups,specialist_families=()):
        self.groups=tuple(expert_groups)
        self.families=tuple(dict.fromkeys(self.groups))
        self.specialists=tuple(sorted(specialist_families))
        if (len(self.families)<2 or not all(self.groups)
                or len(set(self.specialists))!=len(self.specialists)
                or any(i not in range(4) for i in self.specialists)):
            raise ValueError("at least two evidence families required")
        self.width=len(self.families)
        # provider coefficients, within-provider coefficients and specialist
        # coefficients; zero specialist means neutral, not missing evidence.
        self.theta=np.r_[np.ones(self.width)*1/self.width,
                         np.ones((4,self.width)).ravel()/self.width,
                         np.zeros(len(self.specialists))]
        self.fitted=False

    def _inputs(self,z,s):
        z=np.asarray(z,dtype=np.float64)
        if (z.ndim!=3 or z.shape[1:]!=(len(self.groups),18)
                or not len(z) or set(s)!=set(self.specialists)):
            raise ValueError("invalid full-system evidence")
        z=normalize(z)
        p=np.stack([logsumexp(z[:,[j for j,g in enumerate(self.groups) if g==f]],
                             axis=1)-np.log(self.groups.count(f))
                    for f in self.families],axis=1)
        provider=np.stack([logsumexp(p[:,:,list(g)],axis=-1)
                           for g in FAMILIES],axis=-1)
        conditional=[normalize(p[:,:,list(g)]) for g in FAMILIES]
        specialists={}
        for k,v in s.items():
            v=np.asarray(v)
            if v.shape!=(len(p),len(FAMILIES[k])):
                raise ValueError("specialist size mismatch")
            specialists[k]=normalize(v)
        return provider,conditional,specialists

    def _logp(self,prepared,theta):
        provider,conditional,specialists=prepared
        m=self.width
        family=normalize(np.einsum("nmk,m->nk",provider,theta[:m]))
        within=theta[m:5*m].reshape(4,m)
        out=np.empty((len(provider),18))
        for k,labels in enumerate(FAMILIES):
            if len(labels)==1:
                out[:,labels[0]]=family[:,k]
                continue
            z=np.einsum("nmk,m->nk",conditional[k],within[k])
            if k in specialists:
                z=z+theta[5*m+self.specialists.index(k)]*specialists[k]
            out[:,list(labels)]=family[:,k,None]+normalize(z)
        return out

    def fit(self,z,s,truth,*,calibration_groups,evaluation_groups,admitted=False):
        truth=tuple(truth);calibration_groups=tuple(calibration_groups)
        evaluation_groups=tuple(evaluation_groups)
        if (not admitted or not evaluation_groups
                or len(truth)!=len(calibration_groups)
                or set(calibration_groups)&set(evaluation_groups)
                or set(truth)!=set(LABELS)):
            raise ValueError("admitted disjoint full-18 calibration required")
        prepared=self._inputs(z,s)
        if len(prepared[0])!=len(truth):raise ValueError("truth rows mismatch")
        y=np.array([LABELS.index(x) for x in truth])
        w=1/np.bincount(y,minlength=18)[y];w/=w.sum()
        initial=self.theta.copy()
        def loss(t):
            p=self._logp(prepared,t)
            return -np.dot(w,p[np.arange(len(y)),y])+0.01*np.sum((t-initial)**2)
        result=minimize(loss,initial,method="L-BFGS-B",
                        bounds=[(0.,4.)]*len(initial),
                        options={"maxiter":500,"ftol":1e-11})
        if not result.success or not np.isfinite(result.x).all():
            raise RuntimeError("joint optimization failed")
        self.theta=result.x;self.fitted=True
        return self

    def predict(self,z,s):
        if not self.fitted:raise RuntimeError("joint decoder has not been fitted")
        return np.exp(self._logp(self._inputs(z,s),self.theta))

    def save(self,path):
        if not self.fitted:raise RuntimeError("cannot save an unfitted decoder")
        path=Path(path)
        payload={"version":VERSION,"labels":LABELS,"groups":self.groups,
                 "specialists":self.specialists,"theta":self.theta.tolist()}
        tmp=path.with_suffix(path.suffix+".tmp")
        tmp.write_text(json.dumps(payload,sort_keys=True));tmp.replace(path)

    @classmethod
    def load(cls,path):
        payload=json.loads(Path(path).read_text())
        if payload["version"]!=VERSION or tuple(payload["labels"])!=LABELS:
            raise ValueError("decoder schema or label drift")
        obj=cls(payload["groups"],payload["specialists"])
        t=np.asarray(payload["theta"],dtype=np.float64)
        if t.shape!=obj.theta.shape or not np.isfinite(t).all() or (t<0).any() or (t>4).any():
            raise ValueError("invalid checkpoint")
        obj.theta=t;obj.fitted=True
        return obj

def predict_full(decoder,full_experts,specialists,ids):
    z,groups=assemble(full_experts,ids)
    if groups!=decoder.groups:raise ValueError("expert order/group mismatch")
    return decoder.predict(z,specialist_scores(specialists,ids))

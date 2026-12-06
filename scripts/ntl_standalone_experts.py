"""Independent full-18 expert interfaces and conditional reliability mixture.
No champion predictions, code, or decision rules. Public weights must be
individually admitted before inference. Never fit on checkpoint-exposed data.
"""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import numpy as np
from scipy.special import logsumexp, softmax
from scipy.optimize import minimize

LABELS=tuple('claude-fable-5 claude-opus-4-6 claude-opus-4-8 claude-opus-5 claude-sonnet-5 gemini-3.1-pro-preview gemini-3.6-flash gemini-3.7-flash gemini-3.8-flash glm-5.3 glm-5.3-flash gpt-5.5 gpt-5.6-luna gpt-5.6-sol gpt-5.6-terra gpt-6-astra kimi-k3 qwen3.8-max'.split())

@dataclass(frozen=True)
class Evidence:
    name: str
    group: str
    ids: tuple
    labels: tuple
    scores: np.ndarray


def assemble(experts, ids):
    """Align rows and columns by actual identifiers; no silent fallback."""
    ids=tuple(ids); experts=tuple(experts)
    if not ids or len(set(ids))!=len(ids) or not experts:
        raise ValueError('nonempty unique row IDs and experts required')
    if len({e.name for e in experts})!=len(experts):
        raise ValueError('duplicate expert name')
    out=[];groups=[]
    for e in experts:
        z=np.asarray(e.scores,dtype=np.float64)
        if (not e.name or not e.group or len(e.ids)!=len(ids) or set(e.ids)!=set(ids)
            or len(e.labels)!=18 or set(e.labels)!=set(LABELS) or z.shape!=(len(ids),18)
            or not np.isfinite(z).all()):
            raise ValueError('invalid/incomplete expert evidence')
        rows={v:i for i,v in enumerate(e.ids)};cols={v:i for i,v in enumerate(e.labels)}
        z=z[np.ix_([rows[i] for i in ids],[cols[l] for l in LABELS])]
        out.append(z-logsumexp(z,axis=-1,keepdims=True));groups.append(e.group)
    return np.stack(out,axis=1),tuple(groups)


def atlas_evidence(token_logp):
    """ATLAS published raw product readout, all 18 sources and all observed targets.
    Credit: Joseph Adamski, kaggle.com/datasets/josephadamski91/ntl-atlas-qwen3-8b-v1;
    underlying method: arxiv.org/abs/2610.19583. This is not a new ATLAS head.
    """
    x=np.asarray(token_logp,dtype=np.float64)
    if x.ndim!=2 or x.shape[0]!=18 or x.shape[1]<1 or not np.isfinite(x).all() or (x>1e-6).any():
        raise ValueError('invalid observed-token log likelihoods')
    gap=np.maximum(x[None,:,:]-x[:,None,:],0).sum(axis=1)
    # Stable log-domain version of average across tokens and four temperatures.
    z=logsumexp(np.stack([-gap/t for t in (1.,2.,4.,8.)]),axis=(0,2))-np.log(4*x.shape[1])
    return z-logsumexp(z)


class ReliabilityFusion:
    """Input-conditioned mixture of representation families, not a champion patch.
    Within each group, arithmetic-average probabilities. Between groups, learn
    reliability from entropy, top-two margin and deviation from other groups.
    Zero parameters exactly recover uniform family weighting. No label-specific
    overrides, test-set adaptation, or arbitrary confidence threshold.
    """
    def __init__(self,groups):
        self.groups=tuple(groups);self.families=tuple(dict.fromkeys(groups))
        if not self.families or any(not g for g in self.groups):raise ValueError('groups required')
        self.theta=np.zeros(len(self.families)+3)
    def _features(self,z):
        z=np.asarray(z,dtype=np.float64)
        if z.ndim!=3 or z.shape[1:]!=(len(self.groups),18) or not np.isfinite(z).all():
            raise ValueError('invalid expert matrix')
        p=softmax(z,axis=-1)
        p=np.stack([p[:,[i for i,g in enumerate(self.groups) if g==f]].mean(1) for f in self.families],axis=1)
        ent=-np.sum(p*np.log(np.maximum(p,1e-300)),axis=-1)/np.log(18)
        top=np.sort(p,axis=-1)[...,-2:]
        margin=top[...,1]-top[...,0]
        disagreement=np.abs(p-p.mean(1,keepdims=True)).sum(-1)/2
        return p,np.stack((1-ent,margin,disagreement),axis=-1)
    def _predict(self,p,features,theta):
        reliability=theta[:len(self.families)][None,:]+features@theta[len(self.families):]
        return np.sum(softmax(reliability,axis=1)[...,None]*p,axis=1)
    def predict(self,z):
        return self._predict(*self._features(z),self.theta)
    def fit(self,z,truth,*,calibration_groups,evaluation_groups,admitted_calibration=False):
        """Admission is an explicit caller responsibility, never inferred from split IDs.
        Caller must prove calibration groups were not used by ANY expert; no current
        official-train/spent panel is authorized. Evaluate only separate groups.
        """
        truth=tuple(truth);calibration_groups=tuple(calibration_groups);evaluation_groups=tuple(evaluation_groups)
        if (not admitted_calibration or not evaluation_groups or len(calibration_groups)!=len(truth)
            or set(calibration_groups)&set(evaluation_groups) or set(truth)!=set(LABELS)):
            raise ValueError('admitted disjoint full-18 calibration required')
        p,f=self._features(z)
        if len(p)!=len(truth):raise ValueError('truth rows mismatch')
        y=np.array([LABELS.index(v) for v in truth]);counts=np.bincount(y,minlength=18)
        w=1/counts[y];w=w/w.sum()
        def loss(theta):
            q=self._predict(p,f,theta)
            return -float(np.sum(w*np.log(np.maximum(q[np.arange(len(y)),y],1e-300))))+.01*np.sum(theta**2)
        res=minimize(loss,np.zeros_like(self.theta),method='L-BFGS-B',options={'maxiter':200})
        if not res.success or not np.isfinite(res.x).all():raise RuntimeError('reliability optimization failed')
        self.theta=res.x
        return self


def check_files(root, expected_sha256):
    """Require caller's approved exact local checkpoint manifest, including all files.
    No remote execution, pickle artifacts, or unpinned model revision.
    """
    root=Path(root)
    if not root.is_dir() or not expected_sha256:raise ValueError('approved local asset manifest required')
    files={str(p.relative_to(root)):p for p in root.rglob('*') if p.is_file()}
    if set(files)!=set(expected_sha256) or any(p.is_symlink() for p in root.rglob('*')):
        raise ValueError('asset file set or symlink mismatch')
    for n,p in files.items():
        if p.suffix in ('.bin','.pt','.pth','.pkl','.pickle','.joblib','.py','.so'):
            raise ValueError('unapproved executable or pickle asset')
        with p.open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=expected_sha256[n]:raise ValueError('asset checksum mismatch')


def encoder_evidence(root,manifest,name,group,ids,texts,*,device='cpu',batch_size=16,max_length=512):
    """Actual HF sequence-classifier inference. Requires separately admitted assets.
    Supports the audited ModernBERT/DeBERTa full-18 config interface.
    No borrowed fusion.json or third-party inference code is used.
    """
    import torch
    from transformers import AutoTokenizer,AutoModelForSequenceClassification
    check_files(root,manifest)
    if not ids or len(ids)!=len(texts) or len(set(ids))!=len(ids):raise ValueError('invalid request rows')
    tok=AutoTokenizer.from_pretrained(root,local_files_only=True,trust_remote_code=False)
    model,info=AutoModelForSequenceClassification.from_pretrained(root,local_files_only=True,trust_remote_code=False,use_safetensors=True,output_loading_info=True)
    if any(info.get(k) for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs')):
        raise ValueError('checkpoint loading not exact')
    labels=tuple(model.config.id2label[i] for i in range(model.config.num_labels))
    if len(labels)!=18 or set(labels)!=set(LABELS):raise ValueError('not exact full-18 classifier')
    model=model.to(device).eval();scores=[]
    with torch.inference_mode():
        for i in range(0,len(texts),batch_size):
            inputs=tok(list(texts[i:i+batch_size]),return_tensors='pt',truncation=True,padding=True,max_length=max_length)
            z=model(**{k:v.to(device) for k,v in inputs.items()}).logits
            if z.shape!=(len(texts[i:i+batch_size]),18) or not bool(torch.isfinite(z).all()):raise ValueError('invalid classifier logits')
            scores.append(z.float().cpu().numpy())
    return Evidence(name,group,tuple(ids),labels,np.concatenate(scores))


def atlas_cpu_evidence(asset_root,base_dir,ids,texts):
    """Connect existing independently implemented, verified CPU ATLAS backend.
    Engineering/reference path only; CPU runtime is not competitive at full scale.
    The adapter and base shard bytes must match the previously pinned manifests.
    """
    from scripts.ntl_msf_atlas_cpu_smoke_20261128 import (BASE,REV,ADAPTER_SHA,BUNDLE_SHA,sha,unique,load_base,install,AutoTokenizer)
    from scripts.ntl_msf_streamed_head import score_streamed
    root=Path(asset_root);adapter=unique(root,'adapters.safetensors');bundle=unique(root,'atlas_bundle.json')
    if sha(adapter)!=ADAPTER_SHA or sha(bundle)!=BUNDLE_SHA:raise ValueError('ATLAS checkpoint drift')
    meta=json.loads(unique(root,'base-fingerprint.json').read_text())
    if meta['model']!=BASE or meta['revision']!=REV or sha(unique(root,'base-fingerprint.json'))!='ace9c464f8e7da47b4f7a6e63011326b31e6055d77c4196a88e50114afd132fd':raise ValueError('ATLAS base fingerprint drift')
    labels=tuple(json.loads(bundle.read_text())['labels'])
    if len(labels)!=18 or set(labels)!=set(LABELS) or not ids or len(ids)!=len(texts):raise ValueError('invalid ATLAS axis')
    model=load_base(Path(base_dir),meta);tok=AutoTokenizer.from_pretrained(base_dir,local_files_only=True,trust_remote_code=False)
    route,control,handles=install(model,adapter);out=[]
    try:
        for i,text in enumerate(texts):
            tokens=tok(text,return_tensors='pt',add_special_tokens=False,truncation=True,max_length=512).input_ids
            if tokens.shape[1]<2:raise ValueError('ATLAS requires at least two tokens')
            x,_=score_streamed(model,control,route,tokens,list(range(18)),check_reference=(i==0))
            out.append(atlas_evidence(x))
    finally:
        for h in handles:h.remove()
    return Evidence('atlas8b','generative_likelihood',tuple(ids),labels,np.stack(out))

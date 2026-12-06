"""Frozen external human-authorship encoder; same-weight pooling falsifier.
No new training, competition test access, remote code, unsafe pickle or publication.
"""
import argparse, hashlib, json, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel, AutoTokenizer
from huggingface_hub import HfApi, hf_hub_download
from safetensors.torch import save_file, load_file

MODEL="Madjakul/deep-stylometry-modernbert-pli-ngram4"
BASE="answerdotai/ModernBERT-base"
BASE_REV="8949b909ec900327062f0ebf497f51aef5e6f0c8"

def fetch(out):
    # No data, credentials, or publisher code. Pin observed revision before
    # fetching; only the restricted torch weights loader is permitted.
    info=HfApi().model_info(MODEL,files_metadata=True)
    rev=info.sha
    assert rev and len(rev)==40 and not info.private and not info.gated
    assert info.card_data.license=="apache-2.0"
    ck=[x for x in info.siblings if x.rfilename.endswith(".ckpt")]
    assert len(ck)==1 and ck[0].size and ck[0].size<5_000_000_000
    p=hf_hub_download(MODEL,ck[0].rfilename,revision=rev)
    print("CHECKPOINT_METADATA="+json.dumps({"revision":rev,"file":ck[0].rfilename,"bytes":Path(p).stat().st_size}),flush=True)
    obj=torch.load(p,map_location="cpu",weights_only=True,mmap=True)
    st=obj["state_dict"]
    assert isinstance(st,dict) and all(isinstance(k,str) for k in st)
    subset={k:v.contiguous().clone() for k,v in st.items() if k.startswith(("lm.model.","head."))}
    assert subset and all(isinstance(v,torch.Tensor) and torch.isfinite(v).all() for v in subset.values())
    out.mkdir(parents=True,exist_ok=True)
    save_file(subset,str(out/"model.safetensors"))
    (out/"revision.json").write_text(json.dumps({"repo":MODEL,"rev":rev,"checkpoint":ck[0].rfilename,"bytes":Path(p).stat().st_size}))
    print("SAFE_TENSORS="+str(len(subset)),flush=True)

def normalize(x):
    return F.normalize(x.float(),dim=-1)

def load_model(root):
    st=load_file(str(root/"model.safetensors"))
    base=AutoModel.from_config(AutoConfig.from_pretrained(BASE,revision=BASE_REV,trust_remote_code=False),trust_remote_code=False,attn_implementation="sdpa")
    enc={k.removeprefix("lm.model."):v for k,v in st.items() if k.startswith("lm.model.")}
    base.load_state_dict(enc,strict=True)
    h={k.removeprefix("head."):v for k,v in st.items() if k.startswith("head.")}
    assert set(h)=={"1.weight","1.bias","3.weight","3.bias"}
    assert h["1.weight"].shape[1]==768 and h["3.weight"].shape==(768,h["1.weight"].shape[0])
    head=torch.nn.Sequential(torch.nn.Identity(),torch.nn.Linear(768,h["1.weight"].shape[0]),torch.nn.ReLU(),torch.nn.Linear(h["1.weight"].shape[0],768))
    head.load_state_dict(h,strict=True)
    return base.eval(),head.eval(),AutoTokenizer.from_pretrained(BASE,revision=BASE_REV,trust_remote_code=False)

def patch(z):
    return normalize(torch.stack([v.mean(0) for v in z.split(4)]))

def evaluate(root,official,panel):
    from ntl_rank_transition_fingerprint_20261201 import load,OFFICIAL_SHA,PANEL_SHA
    ref,test,labels=load(official,panel)
    net,head,tok=load_model(root)
    torch.set_num_threads(4)
    start=time.monotonic(); docs=ref.text.tolist()+test.text.tolist(); means=[]; patches=[]; clipped=0
    with torch.inference_mode():
        for i in range(0,len(docs),8):
            b=docs[i:i+8]
            clipped+=sum(len(tok.encode(t,add_special_tokens=True,verbose=False))>512 for t in b)
            x=tok(b,return_tensors="pt",padding=True,truncation=True,max_length=512)
            z=head(net(**x).last_hidden_state)
            for j in range(len(b)):
                v=z[j,x.attention_mask[j].bool()]
                assert len(v)>0 and torch.isfinite(v).all()
                means.append(normalize(v.mean(0)))
                patches.append(patch(v))
        m=torch.stack(means); r=len(ref); a=(m[r:]@m[:r].T).numpy()
        # Exact query-normalized MaxSim over 4-token patches (ranking is
        # unchanged by division by query length); mask key padding.
        maxp=max(len(x) for x in patches[:r])
        bank=torch.zeros(r,maxp,768); valid=torch.zeros(r,maxp,dtype=torch.bool)
        for j,v in enumerate(patches[:r]):
            bank[j,:len(v)]=v;valid[j,:len(v)]=True
        b=[]
        for q in patches[r:]:
            sim=(q@bank.reshape(-1,768).T).reshape(len(q),r,maxp)
            sim.masked_fill_(~valid.unsqueeze(0),-10000.)
            b.append(sim.max(-1).values.mean(0).numpy())
        b=np.stack(b)
    labs=np.asarray(labels); y=test.model.to_numpy(str); truth=ref.model.to_numpy(str)
    g=(test.version.astype(str)+"|"+test.topic_id.astype(str)).to_numpy()
    _,g=np.unique(g,return_inverse=True); assert np.all(np.bincount(g)==18)
    def classify(s,author):
        return labs[np.column_stack([s[:,author==k].mean(1) for k in labs]).argmax(1)]
    c0=classify(a,truth)==y;c1=classify(b,truth)==y
    rng=np.random.default_rng(20261205); shuffle=[float((classify(b,rng.permutation(truth))==y).mean()) for _ in range(32)]
    d=np.bincount(g,weights=c1.astype(float)-c0.astype(float))/18
    ci=np.quantile(d[rng.integers(0,14,(4000,14))].mean(1),[.025,.975])
    result={"checkpoint":json.loads((root/"revision.json").read_text()),"base_rev":BASE_REV,"reference_sha":OFFICIAL_SHA,"panel_sha":PANEL_SHA,"rows":len(test),"reference_rows":r,"clipped":clipped,"mean_BA":float(c0.mean()),"patch_BA":float(c1.mean()),"delta":float(c1.mean()-c0.mean()),"CI95":ci.tolist(),"shuffle_BA":float(np.mean(shuffle)),"rescues":int((c1&~c0).sum()),"regressions":int((~c1&c0).sum()),"gate":bool(c1.mean()>=.58 and c1.mean()-c0.mean()>=.08 and ci[0]>0),"seconds":time.monotonic()-start,"spent_panel":True,"training":False,"gpu":False,"submission":False}
    print("PATCH_RESULT="+json.dumps(result),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("mode",choices=["prepare","evaluate"]);p.add_argument("root",type=Path);p.add_argument("official",nargs="?");p.add_argument("panel",nargs="?");a=p.parse_args()
    if a.mode=="prepare":fetch(a.root)
    else:evaluate(a.root,a.official,a.panel)

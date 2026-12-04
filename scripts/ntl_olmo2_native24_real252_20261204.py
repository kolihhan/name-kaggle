"""Independent OLMo2 reader, fixed released weights; no donor executable code or fitting.
Attribution: lightningv08/ntl-olmo2-native24-final-inference-assets (Apache-2.0 original component).
Published synthetic replay is an engineering gate, not a model score.
"""
import hashlib,json,sys,time,os,re
from pathlib import Path
import numpy as np
BASE="allenai/OLMo-2-1124-7B"
REV="7df9a82518afdecae4e8c026b27adccc8c1f0032"
LAYERS=[4,8,12,16,20,24]
EXPECTED={"adapter_model.safetensors":"bef14e8a797ba264b6b6553a78febfaf300653eb4dd02ee7477fe42cbcb9fc8d","heads.safetensors":"559d1de3378697843d47c7128ddf3944ee8dcdca94709fa9c7eab358f99de78a","readouts.npz":"15861951c49add7bab6b53ab6fdcb4209314fbdacabd3ca3216a41a61fff485f","synthetic_anchors.npz":"cd851c75842a27040c5609795b708ff783425f9dcc57722298c00d17536e676d"}
def log(k,v):print("NTL_OLMO_REAL_"+k+"="+json.dumps(v,sort_keys=True),flush=True)
def load(root):
    for n,h in EXPECTED.items():
        with (root/n).open("rb") as f:assert hashlib.file_digest(f,"sha256").hexdigest()==h,"CHECKSUM"
    with np.load(root/"readouts.npz",allow_pickle=False) as z:r={k:z[k] for k in z.files}
    with np.load(root/"synthetic_anchors.npz",allow_pickle=False) as z:a={k:z[k] for k in z.files}
    assert r["pool_layers"].tolist()==LAYERS
    assert a["classes"].tolist()==r["classes"].tolist() and len(set(r["classes"]))==18
    assert a["features"].shape==(3,24576)
    assert r["plain_coef"].shape==(18,24576)
    return r,a
def logp(x):
    x=x.astype(np.float64);x-=x.max(axis=1,keepdims=True)
    return x-np.log(np.exp(x).sum(axis=1,keepdims=True))
def preflight(root):
    r,a=load(root)
    p=logp(a["features"].astype(np.float64)@r["plain_coef"].astype(np.float64).T+r["plain_intercept"])
    err=float(np.max(np.abs(p-a["plain_logp"])))
    log("READOUT_PARITY",{"max_logp_abs":err,"argmax_matches":int((p.argmax(1)==a["plain_logp"].argmax(1)).sum())})
    assert err<=.001,"READOUT_LOGP_PARITY_FAILED"
    return r,a
def run(root):
    r,a=preflight(root)
    import torch
    import torch.nn.functional as F
    import pandas as pd
    from safetensors.torch import load_file
    from transformers import AutoConfig,AutoTokenizer,AutoModel
    assert torch.cuda.is_available() and "T4" in torch.cuda.get_device_name(0)
    start=time.monotonic()
    cfg=AutoConfig.from_pretrained(BASE,revision=REV,trust_remote_code=False)
    assert cfg.hidden_size==4096 and cfg.num_hidden_layers==32
    cfg.num_hidden_layers=24
    tok=AutoTokenizer.from_pretrained(BASE,revision=REV,trust_remote_code=False)
    # Native 24 blocks, keep final RMSNorm. No quantization to avoid changing anchor numerics.
    net=AutoModel.from_pretrained(BASE,revision=REV,config=cfg,torch_dtype=torch.float16,device_map={"":0},low_cpu_mem_usage=True,use_safetensors=True,trust_remote_code=False,attn_implementation="eager").eval()
    assert len(net.layers)==24
    w=load_file(str(root/"adapter_model.safetensors"),device="cpu")
    assert len(w)==336
    modules=dict(net.named_modules())
    n=0
    with torch.no_grad():
        for name,A in w.items():
            if not name.endswith(".lora_A.weight"):continue
            k=name.removeprefix("base_model.model.").removesuffix(".lora_A.weight")
            B=w[name.replace(".lora_A.weight",".lora_B.weight")]
            assert k in modules and A.shape[0]==B.shape[1]==8
            target=modules[k].weight
            assert target.shape==(B.shape[0],A.shape[1])
            # Keep native fp16 base + separately evaluated rank8 update. No lossy merge.
            def hook(module,args,output,A=A.to("cuda",dtype=torch.float16),B=B.to("cuda",dtype=torch.float16)):
                return output+2*F.linear(F.linear(args[0],A),B)
            modules[k].register_forward_hook(hook);n+=1
    assert n==168
    del w
    h=load_file(str(root/"heads.safetensors"),device="cpu")
    assert len(h)==16
    assert np.allclose(h["plain.weight"].numpy(),r["plain_coef"],atol=1e-6) and np.allclose(h["plain.bias"].numpy(),r["plain_intercept"],atol=1e-6)
    norms=[(h[f"norms.{j}.weight"].to("cuda").float(),h[f"norms.{j}.bias"].to("cuda").float()) for j in range(6)]
    # Synthetic engineering variants only: special token policy, mask first token, native vs raw last layer.
    # No real texts or labels read until a variant has been locked by published synthetic features.
    def token_ids(text,mode):
        ids=tok.encode(str(text),add_special_tokens=(mode=="auto"))
        if mode in ("eos","bos_eos"):
            assert tok.eos_token_id is not None
            ids=ids[:447]+[tok.eos_token_id]
        if mode=="bos_eos":
            assert tok.bos_token_id is not None
            ids=[tok.bos_token_id]+ids
        return ids[:448]
    def hidden(texts,mode):
        ids=[token_ids(t,mode) for t in texts]
        lengths=[len(t) for t in ids]
        assert min(lengths)>1
        mx=max(lengths);pad=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        x=torch.full((len(ids),mx),pad,dtype=torch.long,device="cuda");mask=torch.zeros_like(x)
        for j,v in enumerate(ids):x[j,:len(v)]=torch.tensor(v,device="cuda");mask[j,:len(v)]=1
        raw=[]
        hk=net.layers[-1].register_forward_hook(lambda m,a,o:raw.append(o[0] if isinstance(o,tuple) else o))
        try:
            with torch.inference_mode():out=net(input_ids=x,attention_mask=mask,output_hidden_states=True,use_cache=False)
        finally:hk.remove()
        assert len(out.hidden_states)==25 and len(raw)==1
        return [out.hidden_states[l] for l in LAYERS],raw[0],mask
    def feature(states,raw,mask,skip,native,eps):
        mm=mask.float().clone()
        if skip:mm[:,0]=0
        zz=[]
        for j,z in enumerate(states):
            if j==5 and not native:z=raw
            w,b=norms[j]
            v=(z.float()*mm[:,:,None]).sum(1)/mm.sum(1,keepdim=True)
            zz.append(F.layer_norm(v,(4096,),w,b,eps=eps))
        return torch.cat(zz,dim=1).detach().cpu().numpy()
    candidates=[]
    for mode in ("none","auto","eos","bos_eos"):
        if mode=="bos_eos" and tok.bos_token_id is None:continue
        hs,raw,mask=hidden(a["texts"].tolist(),mode)
        for skip in (False,True):
            for native in (True,False):
                for eps in (1e-5,1e-6):
                    z=feature(hs,raw,mask,skip,native,eps)
                    p=logp(z.astype(np.float64)@r["plain_coef"].astype(np.float64).T+r["plain_intercept"])
                    cos=np.sum(z*a["features"],1)/(np.linalg.norm(z,axis=1)*np.linalg.norm(a["features"],axis=1))
                    cand={"mode":mode,"skip_first":skip,"native_last_norm":native,"eps":eps,"min_cosine":float(cos.min()),"logp_max_abs":float(np.abs(p-a["plain_logp"]).max()),"argmax_matches":int((p.argmax(1)==a["plain_logp"].argmax(1)).sum())}
                    candidates.append(cand)
        del hs,raw,mask
    candidates.sort(key=lambda v:(v["logp_max_abs"],-v["min_cosine"]))
    best=candidates[0];log("ANCHOR_PARITY",{"best":best,"variants":len(candidates),"top3":candidates[:3]})
    # Fail closed: neither anchor rank nor weak numeric resemblance alone is parity.
    assert best["logp_max_abs"]<=.10 and best["min_cosine"]>=.999 and best["argmax_matches"]==3,"BACKBONE_SYNTHETIC_PARITY_FAILED"
    q=pd.read_csv(root/"queries.csv",dtype=str)
    assert len(q)==252 and q.columns.tolist()==["id","text"] and q.id.is_unique
    out=[];t0=time.monotonic()
    for j in range(0,len(q),4):
        states,raw,mask=hidden(q.text.iloc[j:j+4].tolist(),best["mode"])
        z=feature(states,raw,mask,best["skip_first"],best["native_last_norm"],best["eps"])
        out.append(logp(z.astype(np.float64)@r["plain_coef"].astype(np.float64).T+r["plain_intercept"]))
        del states,raw,mask
        if j%64==0:log("PROGRESS",{"rows":min(j+4,len(q)),"seconds":time.monotonic()-t0})
        assert time.monotonic()-start<=2700,"RUNTIME_CAP"
    scores=np.concatenate(out);assert scores.shape==(252,18) and np.isfinite(scores).all()
    np.savez_compressed(root/"private_scores.npz",ids=q.id.to_numpy(str),classes=r["classes"],scores=scores)
    receipt={"rows":252,"anchor":best,"base":BASE,"revision":REV,"adapter_pairs":n,"elapsed_seconds":time.monotonic()-start,"inference_seconds":time.monotonic()-t0,"peak_vram":torch.cuda.max_memory_allocated(),"fit":False,"submission":False}
    (root/"receipt.json").write_text(json.dumps(receipt,sort_keys=True));log("INFERENCE_COMPLETE",receipt)
if __name__=="__main__":
    p=Path(sys.argv[1])
    if "--preflight" in sys.argv:preflight(p)
    else:run(p)

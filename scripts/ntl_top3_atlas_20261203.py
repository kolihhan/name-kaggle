"""Real full18 three-expert diagnostic; no fit, no submission, no raw public outputs."""
import gc, hashlib, json, os, sys, time, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import softmax
from scripts.ntl_standalone_experts import LABELS,Evidence,assemble,atlas_evidence,ReliabilityFusion

TRAIN_SHA='40a22ce8d88c5f46feb4637a099db815bef5f713ffe53e89dbe1b7b21de77707'
PANEL_SHA='bce34670f4d1170375e7baf85eec5577af4282d5f0ca6cf1573ce46e81c5a45c'
ADAPTER_SHA='29e9b32e09679ae4e3b2cdf0729c7011ecee730fdb0f20982593af0b40806106'
BUNDLE_SHA='48f8d7e82bf0b12f9414a314f695216e31b5f4854b5091248d1015b98d9743de'
FINGERPRINT_SHA='ace9c464f8e7da47b4f7a6e63011326b31e6055d77c4196a88e50114afd132fd'
BASE='Qwen/Qwen3-8B-Base'
REV='49e3418fbbbca6ecbdf9608b4d22e5a407081db4'
TOPICS={'short':(98,25,65,83,16,61,68),'median':(77,54,99,37),'long':(72,63,87)}
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def log(k,v):print(k+'='+json.dumps(v,sort_keys=True),flush=True)
def unique(root,name):
    x=list(Path(root).rglob(name));assert len(x)==1,name;return x[0]
def norm(s):return hashlib.sha256(' '.join(str(s).split()).casefold().encode()).hexdigest()
def gpu(root):
    import torch
    import torch.nn.functional as F
    from safetensors import safe_open
    from transformers import AutoModelForCausalLM,AutoTokenizer,BitsAndBytesConfig
    from huggingface_hub import snapshot_download
    assert torch.cuda.is_available() and 'T4' in torch.cuda.get_device_name(0)
    start=time.monotonic()
    for n,h in [('adapters.safetensors',ADAPTER_SHA),('atlas_bundle.json',BUNDLE_SHA),('base-fingerprint.json',FINGERPRINT_SHA)]:
        assert sha(root/n)==h,n
    labels=tuple(json.loads((root/'atlas_bundle.json').read_text())['labels'])
    assert len(labels)==18 and set(labels)==set(LABELS)
    meta=json.loads((root/'base-fingerprint.json').read_text())
    assert meta['model']==BASE and meta['revision']==REV
    path=Path(snapshot_download(BASE,revision=REV,allow_patterns=['*.json','*.safetensors','*.txt','*.model','*.tiktoken'],max_workers=2))
    for n,info in meta['files'].items():
        p=path/n;assert p.stat().st_size==info['bytes'] and sha(p)==info['sha256'],n
    q=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_compute_dtype=torch.float16,bnb_4bit_use_double_quant=True)
    model=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,trust_remote_code=False,quantization_config=q,device_map={'':'cuda:0'},torch_dtype=torch.float16,attn_implementation='sdpa').eval()
    assert model.config.model_type=='qwen3' and model.config.hidden_size==4096
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True,trust_remote_code=False)
    route={'labels':None};handles=[]
    with safe_open(root/'adapters.safetensors',framework='pt',device='cpu') as f:
        control=f.get_tensor('control').cuda();assert control.shape==(18,1,4096) and torch.isfinite(control).all()
        keys=set(f.keys());akeys=sorted(k for k in keys if k.endswith('.a'))
        assert len(akeys)==144 and keys=={'control'}|set(akeys)|{k[:-2]+'.b' for k in akeys}
        for k in akeys:
            assert k.startswith('base.')
            mod=model.get_submodule(k[len('base.'):-2])
            a=f.get_tensor(k);b=f.get_tensor(k[:-2]+'.b')
            assert a.shape==(16,mod.in_features) and b.shape==(18,mod.out_features,16)
            assert torch.isfinite(a).all() and torch.isfinite(b).all()
            a=a.cuda().float();b=b.cuda().float()
            def hook(mod,args,out,a=a,b=b):
                y=route['labels'];assert len(y)==args[0].shape[0]
                delta=torch.bmm(F.linear(args[0].float(),a),b.index_select(0,y).transpose(1,2))
                return out+(delta*2.).to(out.dtype)
            handles.append(mod.register_forward_hook(hook))
    @torch.inference_mode()
    def score(ids,source_ids):
        result=[]
        for lo in range(0,len(source_ids),3):
            s=torch.as_tensor(source_ids[lo:lo+3],device='cuda',dtype=torch.long)
            route['labels']=s;x=ids.cuda().repeat(len(s),1)
            tokemb=model.get_input_embeddings()(x)
            emb=torch.cat([control.index_select(0,s).to(tokemb.dtype),tokemb],1)
            h=model.model(inputs_embeds=emb,attention_mask=torch.ones(emb.shape[:2],device='cuda',dtype=torch.long),use_cache=False).last_hidden_state[:,1:-1]
            target=x[:,1:];assert h.shape[:2]==target.shape
            vals=[]
            for i in range(0,target.shape[1],16):
                logits=model.lm_head(h[:,i:i+16]).float()
                y=target[:,i:i+16]
                vals.append(-F.cross_entropy(logits.reshape(-1,logits.shape[-1]),y.reshape(-1),reduction='none').reshape(y.shape).cpu())
            result.append(torch.cat(vals,1))
        return torch.cat(result,0).numpy()
    p=pd.read_csv(root/'candidates.csv',dtype=str)
    ids=tuple(p.id)
    assert len(ids)==252 and len(set(ids))==252
    c=p[['c0','c1','c2']].to_numpy()
    assert all(len(set(row))==3 and set(row)<=set(labels) for row in c)
    pred=[];lengths=[];elapsed=[];err=None
    torch.cuda.reset_peak_memory_stats()
    try:
        for i,text in enumerate(p.text):
            if time.monotonic()-start>3000:raise TimeoutError('fixed runtime cap')
            t=time.monotonic()
            tokens=tok(text,add_special_tokens=False,return_tensors='pt',truncation=True,max_length=512).input_ids
            src=[labels.index(v) for v in c[i]]
            x=score(tokens,src)
            assert x.shape==(3,tokens.shape[1]-1) and np.isfinite(x).all() and np.all(x<=1e-6)
            if i==0:
                err=float(np.max(np.abs(x[0]-score(tokens,src[:1])[0])))
                assert err<=.35
            # Fixed raw pairwise product evidence, computed only among predicted candidates.
            gap=np.maximum(x[None,:,:]-x[:,None,:],0).sum(axis=1)
            from scipy.special import logsumexp
            z=logsumexp(np.stack([-gap/t for t in (1.,2.,4.,8.)]),axis=(0,2))-np.log(4*x.shape[1])
            pred.append(str(c[i,int(z.argmax())]));lengths.append(x.shape[1])
            torch.cuda.synchronize();elapsed.append(time.monotonic()-t)
            if (i+1)%42==0:log('NTL_TOP3_PROGRESS',{'rows':i+1,'total':252,'seconds':round(sum(elapsed),2)})
    finally:
        for h in handles:h.remove()
    assert len(pred)==252
    r={'rows':252,'labels':18,'target_tokens':int(sum(lengths)),'atlas_seconds':sum(elapsed),'gpu_peak_GiB':torch.cuda.max_memory_allocated()/2**30,'batch_single_max_abs':err,'seconds':time.monotonic()-start,'fit':False,'official_submission':False,'promotion':False}
    pd.DataFrame({'id':ids,'prediction':pred}).to_csv(root/'pred_private.csv',index=False)
    (root/'runtime.json').write_text(json.dumps(r,sort_keys=True))
    log('NTL_TOP3_RUNTIME',r)
if __name__=='__main__':
    gpu(Path(sys.argv[1]))

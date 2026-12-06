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
def prepare(root):
    train=unique(root/'train','train.csv') if list((root/'train').rglob('train.csv')) else None
    if train is None:
        z=unique(root/'train','*.zip')
        train=root/'train'/'train.csv'
        with zipfile.ZipFile(z) as f:
            names=[n for n in f.namelist() if Path(n).name=='train.csv'];assert len(names)==1
            train.write_bytes(f.read(names[0]))
    source=unique(root/'panel','generations.csv')
    assert sha(train)==TRAIN_SHA and sha(source)==PANEL_SHA
    seen=set(pd.read_csv(train,usecols=['text']).text.dropna().map(norm))
    raw=pd.read_csv(source)
    blocks=[]
    for version,topics in TOPICS.items():
        for topic in topics:
            b=raw.loc[(raw.version==version)&(raw.topic_id==topic),['text','model']].sort_values('model').copy()
            assert len(b)==18 and set(b.model)==set(LABELS)
            b['group']=version+'-'+str(topic);blocks.append(b)
    p=pd.concat(blocks,ignore_index=True)
    assert len(p)==252 and p.model.value_counts().eq(14).all() and p.text.notna().all()
    assert p.text.map(norm).is_unique and not set(p.text.map(norm))&seen
    p=p.sample(frac=1,random_state=20261202).reset_index(drop=True)
    ids=[f'row-{i:03d}' for i in range(252)]
    p.insert(0,'id',ids)
    p[['id','text']].to_csv(root/'inputs.csv',index=False)
    p[['id','model','group']].to_csv(root/'truth.csv',index=False)
    log('NTL_THREE_PANEL',{'rows':252,'classes':18,'topics':14,'exact_overlap':0,'spent':True,'independence_verified':False})
def cpu(root):
    import torch
    from scripts.ntl_standalone_experts import encoder_evidence
    torch.set_num_threads(4);torch.set_num_interop_threads(1)
    prepare(root)
    q=pd.read_csv(root/'inputs.csv',dtype=str);ids=tuple(q.id);texts=q.text.tolist()
    outputs=[];reports={}
    for name in ('modernbert','desklib'):
        dirs=[p for p in (root/'encoders').rglob(name) if p.is_dir() and (p/'model.safetensors').is_file()]
        assert len(dirs)==1,name
        path=dirs[0]
        manifest={str(p.relative_to(path)):sha(p) for p in path.rglob('*') if p.is_file()}
        log('NTL_THREE_ENCODER_SNAPSHOT',{'name':name,'files':manifest,'historical_scored_bytes_verified':False})
        t=time.monotonic()
        e=encoder_evidence(path,manifest,name,'discriminative',ids,texts,device='cpu',batch_size=8,max_length=512)
        outputs.append(e)
        reports[name]={'rows':len(ids),'seconds':time.monotonic()-t,'files':manifest}
        log('NTL_THREE_ENCODER_COMPLETE',{'name':name,'rows':len(ids),'seconds':reports[name]['seconds']})
        gc.collect()
    z,groups=assemble(outputs,ids)
    assert z.shape==(252,2,18) and groups==('discriminative','discriminative')
    np.savez(root/'encoders_private.npz',ids=np.array(ids),scores=z,labels=np.array(LABELS))
    (root/'encoder_receipt.json').write_text(json.dumps(reports,sort_keys=True))
    # Validate pinned ATLAS files before transfer.
    for name,expected in [('adapters.safetensors',ADAPTER_SHA),('atlas_bundle.json',BUNDLE_SHA),('base-fingerprint.json',FINGERPRINT_SHA)]:
        p=unique(root/'atlas',name);assert sha(p)==expected,name
        import shutil
        shutil.copyfile(p,root/name)
    log('NTL_THREE_CPU_COMPLETE',{'encoders':2,'rows':252,'atlas_pin_verified':True,'fit':False})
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
    p=pd.read_csv(root/'inputs.csv',dtype=str);ids=tuple(p.id)
    assert len(ids)==252 and len(set(ids))==252
    with np.load(root/'encoders_private.npz',allow_pickle=False) as z:
        assert tuple(z['ids'])==ids and tuple(z['labels'])==LABELS
        enc=z['scores'].copy()
    assert enc.shape==(252,2,18) and np.isfinite(enc).all()
    out=[];lengths=[];elapsed=[];err=None
    torch.cuda.reset_peak_memory_stats()
    try:
        for i,text in enumerate(p.text):
            if time.monotonic()-start>4800:raise TimeoutError('full cohort budget exceeded')
            t=time.monotonic()
            tokens=tok(text,add_special_tokens=False,return_tensors='pt',truncation=True,max_length=512).input_ids
            assert 2<=tokens.shape[1]<=512
            x=score(tokens,list(range(18)))
            assert x.shape==(18,tokens.shape[1]-1) and np.isfinite(x).all() and np.all(x<=1e-6)
            if i==0:
                err=float(np.max(np.abs(x[0]-score(tokens,[0])[0])))
                log('NTL_THREE_ATLAS_PARITY',{'batch_single_max_abs':err,'precision':'NF4 base / FP32 delta'})
                assert err<=.35,'batch/single deviation'
            out.append(atlas_evidence(x));lengths.append(x.shape[1])
            torch.cuda.synchronize();elapsed.append(time.monotonic()-t)
            if (i+1)%36==0:log('NTL_THREE_ATLAS_PROGRESS',{'rows':i+1,'total':252,'seconds':round(sum(elapsed),2)})
    finally:
        for h in handles:h.remove()
    assert len(out)==252
    experts=[Evidence('modernbert','discriminative',ids,LABELS,enc[:,0]),Evidence('desklib','discriminative',ids,LABELS,enc[:,1]),Evidence('atlas','generative',ids,labels,np.stack(out))]
    z,groups=assemble(experts,ids)
    methods=['modernbert','desklib','atlas','encoder_mean','three_expert']
    probs=softmax(z,axis=-1)
    control_p=probs[:,:2].mean(1);candidate=ReliabilityFusion(groups).predict(z)
    assert np.allclose(candidate,(control_p+probs[:,2])/2)
    pred=np.column_stack([probs[:,i].argmax(1) for i in range(3)]+[control_p.argmax(1),candidate.argmax(1)])
    # Truth read only after every expert and final prediction completed.
    truth=pd.read_csv(root/'truth.csv',dtype=str);assert tuple(truth.id)==ids
    y=np.array([LABELS.index(v) for v in truth.model])
    assert np.all(np.bincount(y,minlength=18)==14)
    correct=pred==y[:,None];delta=correct[:,4].astype(float)-correct[:,3].astype(float)
    groups14=sorted(set(truth.group));assert len(groups14)==14
    diffs=np.array([delta[truth.group==g].mean() for g in groups14])
    assert all(sum(truth.group==g)==18 for g in groups14)
    rng=np.random.default_rng(20261202);boot=diffs[rng.integers(0,14,size=(10000,14))].mean(1);ci=np.quantile(boot,[.025,.975])
    r={'scope':'spent publisher full18 diagnostic, not clean OOF or official score','rows':252,'labels':18,'groups':14,'methods':methods,'BA':dict(zip(methods,correct.mean(0).tolist())),'correct':dict(zip(methods,correct.sum(0).tolist())),'delta':float(delta.mean()),'CI95_cluster':ci.tolist(),'rescues':int((delta>0).sum()),'regressions':int((delta<0).sum()),'oracle_union':float(correct[:,:3].any(1).mean()),'per_class_recall':{l:dict(zip(methods,correct[y==i].mean(0).tolist())) for i,l in enumerate(LABELS)},'atlas_target_tokens':int(sum(lengths)),'atlas_seconds':sum(elapsed),'atlas_4000_extrapolated_seconds':sum(elapsed)/252*4000,'gpu_peak_GiB':torch.cuda.max_memory_allocated()/2**30,'batch_single_max_abs':err,'seconds':time.monotonic()-start,'advance_diagnostic':bool(delta.mean()>=.03 and ci[0]>0),'fit':False,'official_submission':False,'promotion':False,'upstream_encoder_training_rights_verified':False,'encoder_receipts':json.loads((root/'encoder_receipt.json').read_text())}
    (root/'three_expert_aggregate.json').write_text(json.dumps(r,sort_keys=True))
    log('NTL_THREE_EXPERT_RESULT',r)
if __name__=='__main__':
    {'cpu':cpu,'gpu':gpu}[sys.argv[1]](Path(sys.argv[2]))

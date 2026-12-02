"""Independent multi-family causal probability fingerprints; matched order ablation."""
import os,sys,re,json,time,gc,math,shutil,random
from pathlib import Path
import numpy as np
from ntl_identity_ce_20261201 import split,metrics,lexical,EXPECTED_TRAIN_SHA256,EXPECTED_FOLD_FINGERPRINT
SEED=20261202
BINS=32
MAXLEN=256
EPOCHS=30
MODELS=[('Qwen/Qwen3-14B-Base','0b0bd3732e2c374d483664439ea334928b65f304',8),('mistralai/Mistral-Nemo-Base-2407','a4477a2',5)]
PROV=Path('/content/gpf-provenance.json')

def provenance():
    from huggingface_hub import HfApi
    api=HfApi();out=[]
    for name,pin,count in MODELS:
        info=api.model_info(name,revision=pin,files_metadata=True)
        assert len(info.sha)==40 and info.sha.startswith(pin),'PIN_MISMATCH'
        shards={s.rfilename:s.lfs.sha256 for s in info.siblings if re.fullmatch(r'model-\d+-of-\d+\.safetensors',s.rfilename) and s.lfs is not None}
        assert len(shards)==count and all(re.fullmatch('[0-9a-f]{64}',v) for v in shards.values()),'SHARD_PROVENANCE'
        if getattr(info.card_data,'license',None)!='apache-2.0':
            head=api.model_info(name,files_metadata=True)
            current={s.rfilename:s.lfs.sha256 for s in head.siblings if s.rfilename in shards and s.lfs is not None}
            assert getattr(head.card_data,'license',None)=='apache-2.0' and current==shards,'LICENSE_UNVERIFIED'
        out.append({'model':name,'revision':info.sha,'license':'apache-2.0','weight_sha256':shards})
    print('IDENTITY_GPF_PROVENANCE='+json.dumps(out,sort_keys=True),flush=True)
    return out

def align(a,b):
    # tuple of integer character intervals and corresponding observed token features.
    start=max(float(a[0][:,0].min()),float(b[0][:,0].min()))
    end=min(float(a[0][:,1].max()),float(b[0][:,1].max()))
    assert end>start,'NO_COMMON_SCORED_CHARACTER_EXTENT'
    edges=np.linspace(start,end,BINS+1)
    def bin_one(item):
        off,feat=item
        w=np.maximum(0.,np.minimum(edges[1:,None],off[None,:,1])-np.maximum(edges[:-1,None],off[None,:,0]))
        denom=w.sum(axis=1)
        observed=denom>0
        means=np.divide(w@feat,denom[:,None],out=np.zeros((BINS,5)),where=observed[:,None])
        return np.concatenate([means,observed[:,None].astype(float)],axis=1)
    z=np.concatenate([bin_one(a),bin_one(b)],axis=1).astype(np.float32)
    assert z.shape==(BINS,12) and np.isfinite(z).all()
    return z

def alignment_unit():
    off=np.array([[0,16],[16,32]])
    a=np.array([[1.,2.,3.,4.,5.],[7.,8.,9.,10.,11.]])
    b=np.array([[5.,4.,3.,2.,1.],[0.,1.,2.,3.,4.]])
    z=align((off,a),(off,b))
    assert np.allclose(z[:16,:5],a[0]) and np.allclose(z[16:,:5],a[1])
    assert np.allclose(z[:16,6:11],b[0]) and np.allclose(z[16:,6:11],b[1])
    g=align((np.array([[0,1],[31,32]]),a),(off,b))
    assert np.all(g[1:31,:6]==0) and np.all(g[:,11]==1) and g[0,5]==g[-1,5]==1
    print('IDENTITY_GPF_ALIGNMENT_UNIT=PASS',flush=True)

def token_features(logits,ids,width):
    import torch
    # Each row of logits is the preceding-position causal distribution.
    z=logits.float();ids=ids.long()
    obs=z.gather(1,ids[:,None]).squeeze(1)
    lse=torch.logsumexp(z,dim=1)
    nll=lse-obs
    rank=1+(z>obs[:,None]).sum(1).float()
    entropy=lse-(torch.softmax(z,dim=1)*z).sum(1)
    gap=z.max(1).values-obs
    out=torch.stack([nll,rank.log()/math.log(z.shape[1]),entropy/math.log(z.shape[1]),gap,torch.log1p(width.float())],dim=1)
    assert torch.isfinite(out).all()
    return out

def causal_unit():
    import torch
    z=torch.tensor([[0.,1.,2.],[3.,1.,0.]])
    out=token_features(z,torch.tensor([2,1]),torch.tensor([1,3]))
    assert torch.allclose(out[:,0],torch.tensor([.40760596,2.169846]),atol=1e-5)
    assert abs(float(out[0,1]))<1e-6 and abs(float(out[1,1])-math.log(2)/math.log(3))<1e-6
    assert torch.allclose(out[:,3],torch.tensor([0.,2.]))
    assert torch.allclose(out[:,4],torch.tensor([math.log(2),math.log(4)]))
    print('IDENTITY_GPF_CAUSAL_UNIT=PASS',flush=True)

def extract(texts,info,index):
    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM,BitsAndBytesConfig
    assert torch.cuda.is_available() and 'T4' in torch.cuda.get_device_name(0)
    assert shutil.disk_usage('/content').free>=40*2**30,'DISK_BUDGET'
    cache=f'/content/gpf-model-cache-{index}'
    name,rev=info['model'],info['revision'];start=time.monotonic()
    tok=AutoTokenizer.from_pretrained(name,revision=rev,use_fast=True,trust_remote_code=False,cache_dir=cache)
    assert tok.is_fast,'FAST_OFFSETS_REQUIRED'
    tok.padding_side='right'
    if tok.pad_token_id is None:tok.pad_token=tok.eos_token
    assert tok.pad_token_id is not None
    q=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_compute_dtype=torch.float16,bnb_4bit_use_double_quant=True)
    model=AutoModelForCausalLM.from_pretrained(name,revision=rev,trust_remote_code=False,cache_dir=cache,quantization_config=q,device_map={'':'cuda:0'},torch_dtype=torch.float16,attn_implementation='sdpa')
    assert all(p.device.type=='cuda' for p in model.parameters()),'CPU_OFFLOAD'
    for p in model.parameters():p.requires_grad_(False)
    model.eval();model.config.use_cache=False
    torch.cuda.reset_peak_memory_stats()
    rows=[];scored=0
    with torch.inference_mode():
        for i in range(0,len(texts),2):
            x=tok(texts[i:i+2],truncation=True,max_length=MAXLEN,padding=True,add_special_tokens=False,return_offsets_mapping=True,return_tensors='pt')
            off=x.pop('offset_mapping').numpy()
            l=x['attention_mask'].sum(1).numpy()
            assert np.all(l>=2),'SHORT_UNSCORABLE_TEXT'
            inp={k:v.cuda() for k,v in x.items()}
            pred=model(**inp,use_cache=False,return_dict=True).logits
            for j,n in enumerate(l):
                # Target token t gets exactly logits at t-1. Exclude zero-width offsets.
                idx=np.arange(1,n)
                offsets=off[j,idx];keep=offsets[:,1]>offsets[:,0]
                idx=idx[keep];offsets=offsets[keep]
                assert len(idx)>0 and np.all(offsets[:,0]>=0) and np.all(offsets[:,1]<=len(texts[i+j])),'BAD_TOKEN_OFFSETS'
                parts=[]
                for k in range(0,len(idx),64):
                    sel=idx[k:k+64]
                    ii=torch.as_tensor(sel,device='cuda')
                    width=torch.as_tensor(offsets[k:k+len(sel),1]-offsets[k:k+len(sel),0],device='cuda')
                    parts.append(token_features(pred[j,ii-1],inp['input_ids'][j,ii],width).cpu().numpy())
                f=np.concatenate(parts,axis=0)
                rows.append((offsets.astype(np.int32),f.astype(np.float32)));scored+=len(idx)
            del pred,inp,x
            if i%256==0:print('IDENTITY_GPF_EXTRACT_PROGRESS='+json.dumps({'proxy':name,'rows':len(rows),'total':len(texts),'seconds':round(time.monotonic()-start,1)}),flush=True)
    report={'proxy':name,'rows':len(rows),'scored_tokens':scored,'seconds':time.monotonic()-start,'peak_GiB':torch.cuda.max_memory_allocated()/2**30,'backbone_trainable_parameters':0}
    assert len(rows)==len(texts)
    print('IDENTITY_GPF_EXTRACT_DONE='+json.dumps(report),flush=True)
    del model,tok;gc.collect();torch.cuda.empty_cache();shutil.rmtree(cache,ignore_errors=True)
    return rows,report

def permute(x,rng):
    ix=np.argsort(rng.random((len(x),x.shape[1])),axis=1)
    return np.take_along_axis(x,ix[:,:,None],axis=1)

def head_unit():
    x=np.arange(2*BINS*12).reshape(2,BINS,12)
    z=permute(x,np.random.default_rng(SEED))
    assert not np.array_equal(z,x) and np.array_equal(np.sort(x,axis=1),np.sort(z,axis=1))
    assert np.array_equal(z[:,:,1]-z[:,:,0],np.ones((2,BINS)))
    print('IDENTITY_GPF_ORDER_UNIT=PASS',flush=True)

def build_head():
    import torch
    from torch import nn
    class Head(nn.Module):
        def __init__(self):
            super().__init__()
            self.first=nn.Conv1d(12,64,3,padding=1)
            self.mid=nn.Conv1d(64,64,3,padding=1)
            self.last=nn.Conv1d(64,64,3,padding=1)
            self.act=nn.GELU();self.cls=nn.Linear(192,18)
        def forward(self,x):
            h=self.act(self.first(x.transpose(1,2)))
            z=self.act(self.last(self.act(self.mid(h)))+h)
            return self.cls(torch.cat([z.mean(2),z.amax(2),(z.var(2,unbiased=False)+1e-6).sqrt()],1))
    return Head()

def fit(x,y,xt,ordered):
    import torch
    from torch.nn import functional as F
    random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED);torch.set_num_threads(4)
    head=build_head().cpu();opt=torch.optim.AdamW(head.parameters(),lr=1e-3,weight_decay=.01)
    rng=np.random.default_rng(SEED);perm_rng=np.random.default_rng(SEED+1)
    start=time.monotonic();losses=[];updates=0;exposures=0
    arm='C1' if ordered else 'C0';head.train()
    for ep in range(EPOCHS):
        p=rng.permutation(len(x))
        for i in range(0,len(p),32):
            ix=p[i:i+32];b=x[ix] if ordered else permute(x[ix],perm_rng)
            opt.zero_grad(set_to_none=True)
            loss=F.cross_entropy(head(torch.from_numpy(b)),torch.from_numpy(y[ix]))
            assert torch.isfinite(loss)
            loss.backward();torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True);opt.step()
            updates+=1;exposures+=len(ix);losses.append(float(loss.detach()))
        if (ep+1)%5==0:print('IDENTITY_GPF_TRAIN_PROGRESS='+json.dumps({'arm':arm,'epoch':ep+1,'updates':updates,'exposures':exposures,'epoch_loss':float(np.mean(losses[-68:]))}),flush=True)
    assert updates==2040 and exposures==64770
    head.eval()
    def predict(z):
        with torch.no_grad():return torch.cat([head(torch.from_numpy(z[i:i+64])) for i in range(0,len(z),64)]).numpy()
    def shuffled():
        rng=np.random.default_rng(SEED+2)
        return np.mean([predict(permute(xt,rng)) for _ in range(8)],axis=0)
    scores=predict(xt) if ordered else shuffled()
    ablated=shuffled() if ordered else scores
    assert np.isfinite(scores).all() and np.isfinite(ablated).all()
    report={'arm':arm,'epochs':EPOCHS,'updates':updates,'exposures':exposures,'parameters':sum(p.numel() for p in head.parameters()),'first_epoch_loss':float(np.mean(losses[:68])),'last_epoch_loss':float(np.mean(losses[-68:])),'seconds':time.monotonic()-start}
    print('IDENTITY_GPF_ARM_DONE='+json.dumps(report),flush=True)
    return scores.argmax(1),ablated.argmax(1),report

def offset_preflight(texts,info):
    from transformers import AutoTokenizer
    all_offsets=[]
    for spec in info:
        tok=AutoTokenizer.from_pretrained(spec['model'],revision=spec['revision'],use_fast=True,trust_remote_code=False)
        assert tok.is_fast
        offsets=[]
        for i in range(0,len(texts),64):
            batch=tok(texts[i:i+64],truncation=True,max_length=MAXLEN,add_special_tokens=False,return_offsets_mapping=True)
            for off in batch['offset_mapping']:
                o=np.asarray(off[1:],dtype=np.int32).reshape(-1,2)
                o=o[o[:,1]>o[:,0]]
                assert len(o)>0,'SHORT_UNSCORABLE_TEXT'
                offsets.append(o)
        assert len(offsets)==len(texts)
        all_offsets.append(offsets)
    missing=[0,0]
    for a,b in zip(*all_offsets):
        z=align((a,np.ones((len(a),5))),(b,np.ones((len(b),5))))
        missing[0]+=int((z[:,5]==0).sum());missing[1]+=int((z[:,11]==0).sum())
    print('IDENTITY_GPF_OFFSET_PREFLIGHT='+json.dumps({'rows':len(texts),'missing_bins_per_proxy':missing,'total_bins_per_proxy':len(texts)*BINS}),flush=True)

def main():
    tr,va,labels=split(Path(sys.argv[1]));alignment_unit();head_unit()
    info=provenance()
    if len(sys.argv)>2 and sys.argv[2]=='--preflight':
        offset_preflight(tr.text.astype(str).tolist()+va.text.astype(str).tolist(),info)
        Path(sys.argv[3]).write_text(json.dumps(info,sort_keys=True))
        print('IDENTITY_GPF_DATA_OK='+json.dumps({'train_rows':len(tr),'valid_rows':len(va),'classes':len(labels)}),flush=True)
        return
    assert info==json.loads(PROV.read_text()),'REMOTE_PROVENANCE_DIFFERS'
    causal_unit()
    texts=tr.text.astype(str).tolist()+va.text.astype(str).tolist()
    base=lexical(tr,va)
    a,ar=extract(texts,info[0],0);b,br=extract(texts,info[1],1)
    z=np.stack([align(u,v) for u,v in zip(a,b)])
    assert z.shape==(2699,BINS,12)
    del a,b,texts;gc.collect()
    print('IDENTITY_GPF_ALIGNED='+json.dumps({'rows':len(z),'bins':BINS,'channels':12}),flush=True)
    x=z[:len(tr)];xt=z[len(tr):]
    x=x.copy();xt=xt.copy()
    for start in (0,6):
        sl=slice(start,start+5);m=x[:,:,start+5]>0;mt=xt[:,:,start+5]>0
        assert m.any() and mt.any()
        mu=x[:,:,sl][m].mean(0);sd=x[:,:,sl][m].std(0).clip(min=1e-6)
        x[:,:,sl]=np.where(m[:,:,None],np.clip((x[:,:,sl]-mu)/sd,-8,8),0)
        xt[:,:,sl]=np.where(mt[:,:,None],np.clip((xt[:,:,sl]-mu)/sd,-8,8),0)
    y=np.array([labels.index(k) for k in tr.model],dtype=np.int64)
    a,_,a_info=fit(x,y,xt,False);b,sh,b_info=fit(x,y,xt,True)
    assert a_info['parameters']==b_info['parameters']
    names=np.array(labels)
    def compare(old,new):
        r=metrics(va,labels,old,new);r['control_BA18']=r.pop('lexical_BA18');r['candidate_BA18']=r.pop('qlora_BA18');r.pop('advance_to_full_fold')
        return r
    p=compare(names[a],names[b]);ab=compare(names[sh],names[b]);lex=compare(base,names[b])
    gate=p['candidate_BA18']>=.45 and p['delta']>=.10 and p['CI95'][0]>1e-9 and ab['delta']>=.05
    report={'scope':'official_train_fold0_gpf_26b_spent_DEV','provenance':info,'extraction':[ar,br],'alignment':{'rows':2699,'bins':BINS,'channels':12},'arms':[a_info,b_info],'result':p,'order_ablation':ab,'vs_lexical':lex,'source_sha':EXPECTED_TRAIN_SHA256,'fold_fingerprint':EXPECTED_FOLD_FINGERPRINT,'train_rows':len(tr),'valid_rows':len(va),'advance_to_full_fold':bool(gate),'independent':False,'fivefold_complete':False,'promotion':False,'official_submission':False}
    Path('/content/identity-gpf-26b-aggregate.json').write_text(json.dumps(report,sort_keys=True))
    print('IDENTITY_GPF_RESULT='+json.dumps(report,sort_keys=True),flush=True)
if __name__=='__main__':main()

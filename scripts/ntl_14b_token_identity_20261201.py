"""Paired supervised token distribution readout over frozen Qwen3-14B states."""
import sys,json,time,gc,shutil,os
from pathlib import Path
import numpy as np
from ntl_identity_ce_20261201 import split,metrics,lexical,SEED,EXPECTED_TRAIN_SHA256,EXPECTED_FOLD_FINGERPRINT
BASE="Qwen/Qwen3-14B-Base"
REV="0b0bd3732e2c374d483664439ea334928b65f304"
MAXLEN=192
BATCH=16
EPOCHS=8

def provenance():
    from huggingface_hub import HfApi
    api=HfApi()
    old=api.model_info(BASE,revision=REV,files_metadata=True)
    head=api.model_info(BASE,files_metadata=True)
    def blobs(v):
        return {s.rfilename:s.lfs.sha256 for s in v.siblings if s.rfilename.endswith('.safetensors') and s.lfs is not None}
    license_old=getattr(old.card_data,'license',None)
    weights=blobs(old)
    assert old.sha==REV and len(weights)>0 and all(len(x)==64 for x in weights.values())
    assert license_old=='apache-2.0' or (getattr(head.card_data,'license',None)=='apache-2.0' and weights==blobs(head)), 'BACKBONE_LICENSE_OR_WEIGHT_EQUIVALENCE'
    result={'revision':REV,'license':'apache-2.0','weight_sha256':weights}
    print('IDENTITY_14B_PROVENANCE='+json.dumps(result,sort_keys=True),flush=True)
    return result

def extract(tr,va):
    import torch
    from transformers import AutoModel,AutoTokenizer,BitsAndBytesConfig
    assert torch.cuda.is_available() and 'T4' in torch.cuda.get_device_name(0)
    assert shutil.disk_usage('/content').free>=40*2**30,'INSUFFICIENT_FREE_DISK'
    tok=AutoTokenizer.from_pretrained(BASE,revision=REV,trust_remote_code=False)
    tok.padding_side='right'
    if tok.pad_token_id is None:tok.pad_token=tok.eos_token
    assert tok.pad_token_id is not None
    quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_compute_dtype=torch.float16,bnb_4bit_use_double_quant=True)
    model=AutoModel.from_pretrained(BASE,revision=REV,trust_remote_code=False,quantization_config=quant,device_map={'':'cuda:0'},torch_dtype=torch.float16,attn_implementation='sdpa')
    model.eval()
    for p in model.parameters():p.requires_grad_(False)
    assert model.config.model_type=='qwen3'
    dim=int(model.config.hidden_size)
    assert dim==5120 and model.config.num_hidden_layers==40,'BACKBONE_DIMENSION_MISMATCH'
    assert all(p.device.type=='cuda' for p in model.parameters()),'UNEXPECTED_CPU_OFFLOAD'
    texts=tr.text.astype(str).tolist()+va.text.astype(str).tolist()
    cache=np.memmap('/content/identity-14b-private-states.f16',mode='w+',shape=(len(texts),MAXLEN,dim),dtype=np.float16)
    lengths=torch.empty(len(texts),dtype=torch.long)
    start=time.monotonic()
    with torch.inference_mode():
        for i in range(0,len(texts),4):
            batch=tok(texts[i:i+4],padding='max_length',truncation=True,max_length=MAXLEN,return_tensors='pt')
            mask=batch['attention_mask']
            l=mask.sum(1)
            assert (l>0).all()
            assert torch.equal(mask.bool(),torch.arange(MAXLEN)[None,:]<l[:,None])
            out=model(**{k:v.to('cuda') for k,v in batch.items()},use_cache=False,return_dict=True).last_hidden_state
            assert out.shape==(len(l),MAXLEN,dim) and torch.isfinite(out).all()
            cache[i:i+len(l)]=out.to('cpu',dtype=torch.float16).numpy()
            lengths[i:i+len(l)]=l
            del out,batch
            if i%512==0: print('IDENTITY_14B_EXTRACT_PROGRESS='+json.dumps({'completed':i+len(l),'total':len(texts),'seconds':time.monotonic()-start}),flush=True)
    cache.flush()
    result={'rows':len(texts),'hidden_size':dim,'tokens':int(lengths.sum()),'seconds':time.monotonic()-start,'peak_GiB':torch.cuda.max_memory_allocated()/2**30,'backbone_trainable_parameters':0}
    print('IDENTITY_14B_EXTRACT_DONE='+json.dumps(result),flush=True)
    del model,tok
    gc.collect();torch.cuda.empty_cache()
    return cache,lengths,result

def build_head(dim):
    import torch
    from torch import nn
    class Head(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj=nn.Sequential(nn.Linear(dim,128),nn.GELU(),nn.LayerNorm(128))
            self.cls=nn.Sequential(nn.Dropout(.15),nn.Linear(384,18))
        def features(self,x,length,full):
            z=self.proj(x).float()
            row=torch.arange(len(z),device=z.device)
            last=z[row,length-1]
            pos=torch.arange(z.shape[1],device=z.device)[None,:]
            mask=(pos<length[:,None]) if full else (pos==length[:,None]-1)
            weights=mask.float().unsqueeze(-1)
            denom=weights.sum(1).clamp_min(1)
            mean=(z*weights).sum(1)/denom
            var=((z-mean[:,None,:]).square()*weights).sum(1)/denom
            return torch.cat([last,mean,(var+1e-6).sqrt()],dim=-1)
        def forward(self,x,length,full):
            return self.cls(self.features(x,length,full))
    return Head()

def unit_test():
    import torch
    torch.manual_seed(SEED)
    head=build_head(5).eval()
    x=torch.randn(3,7,5)
    lengths=torch.tensor([1,3,5])
    # Exact last-only duplication, masked padded perturbations and real differentiability.
    a=head.features(x,lengths,False)
    z=head.proj(x).float()[torch.arange(3),lengths-1]
    assert torch.allclose(a[:,:128],z) and torch.allclose(a[:,128:256],z,atol=1e-6)
    assert torch.allclose(a[:,256:],torch.full_like(z,.001),atol=1e-6)
    changed=x.clone()
    changed[torch.arange(7)[None,:]>=lengths[:,None]]=17.
    for full in (False,True):
        assert torch.allclose(head(x,lengths,full),head(changed,lengths,full),atol=1e-5,rtol=1e-5)
        loss=torch.nn.functional.cross_entropy(head(x,lengths,full),torch.arange(3))
        head.zero_grad();loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters())
    print('IDENTITY_14B_HEAD_UNIT=PASS',flush=True)

def fit(cache,lengths,tr,va,labels,full):
    import torch
    from torch.nn import functional as F
    torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED)
    head=build_head(cache.shape[-1]).cuda()
    optim=torch.optim.AdamW(head.parameters(),lr=1e-3,weight_decay=.01)
    rng=np.random.default_rng(SEED)
    yi=torch.tensor([labels.index(x) for x in tr.model],dtype=torch.long)
    arm='C1' if full else 'C0'
    updates=0;exposures=0;losses=[];start=time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    head.train()
    for epoch in range(EPOCHS):
        perm=rng.permutation(len(tr))
        for offset in range(0,len(perm),BATCH):
            ix=torch.from_numpy(perm[offset:offset+BATCH])
            x=torch.from_numpy(np.array(cache[ix.numpy()],copy=True)).cuda().float();l=lengths[ix].cuda();y=yi[ix].cuda()
            optim.zero_grad(set_to_none=True)
            out=head(x,l,full);loss=F.cross_entropy(out,y)
            assert torch.isfinite(loss),'NONFINITE_FP32_HEAD_LOSS'
            loss.backward()
            if not all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters()):
                raise RuntimeError('NONFINITE_FP32_HEAD_GRADIENT')
            torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
            optim.step()
            updates+=1;exposures+=len(ix);losses.append(float(loss.detach()))
            del x,l,y,out,loss
        print('IDENTITY_14B_HEAD_PROGRESS='+json.dumps({'arm':arm,'epoch':epoch+1,'updates':updates,'exposures':exposures,'epoch_loss':float(np.mean(losses[-135:]))}),flush=True)
    assert updates==1080 and exposures==17272
    pred=[];head.eval()
    with torch.inference_mode():
        for i in range(len(tr),len(cache),BATCH):
            x=torch.from_numpy(np.array(cache[i:i+BATCH],copy=True)).cuda().float();l=lengths[i:i+BATCH].cuda()
            out=head(x,l,full)
            assert torch.isfinite(out).all()
            pred.extend(out.argmax(-1).cpu().tolist())
    assert len(pred)==len(va)
    report={'arm':arm,'updates':updates,'exposures':exposures,'trainable_parameters':sum(p.numel() for p in head.parameters()),'first_epoch_loss':float(np.mean(losses[:135])),'last_epoch_loss':float(np.mean(losses[-68:])),'peak_GiB':torch.cuda.max_memory_allocated()/2**30,'seconds':time.monotonic()-start}
    del head,optim
    gc.collect();torch.cuda.empty_cache()
    return np.array(labels)[pred],report

def main():
    tr,va,labels=split(Path(sys.argv[1]))
    info=provenance()
    if len(sys.argv)>2 and sys.argv[2]=='--preflight':
        print('IDENTITY_14B_DATA_OK='+json.dumps({'train_rows':len(tr),'valid_rows':len(va),'classes':18}),flush=True)
        return
    unit_test()
    base=lexical(tr,va)
    cache,lengths,extract_info=extract(tr,va)
    a,ar=fit(cache,lengths,tr,va,labels,False)
    b,br=fit(cache,lengths,tr,va,labels,True)
    assert ar['trainable_parameters']==br['trainable_parameters']
    del cache
    os.unlink('/content/identity-14b-private-states.f16')
    primary=metrics(va,labels,a,b)
    primary['advance_to_full_fold']=bool(primary['qlora_BA18']>=.45 and primary['delta']>=.10 and primary['CI95'][0]>1e-9)
    # Existing paired metric helper field names are legacy; rename for clarity.
    def rename(d):
        d['control_BA18']=d.pop('lexical_BA18');d['candidate_BA18']=d.pop('qlora_BA18');return d
    report={'scope':'official_train_fold0_14b_token_distribution_spent_DEV','arms':[ar,br],'result':rename(primary),'C0_vs_lexical':rename(metrics(va,labels,base,a)),'C1_vs_lexical':rename(metrics(va,labels,base,b)),
            'backbone':BASE,'provenance':info,'extraction':extract_info,'source_sha':EXPECTED_TRAIN_SHA256,'fold_fingerprint':EXPECTED_FOLD_FINGERPRINT,
            'train_rows':len(tr),'valid_rows':len(va),'independent':False,'fivefold_complete':False,'promotion':False,'official_submission':False,'backbone_frozen':True}
    Path('/content/identity-14b-token-aggregate.json').write_text(json.dumps(report,sort_keys=True))
    print('IDENTITY_14B_RESULT='+json.dumps(report,sort_keys=True),flush=True)
if __name__=='__main__':main()

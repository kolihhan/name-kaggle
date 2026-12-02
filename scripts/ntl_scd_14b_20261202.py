"""Standalone source-conditioned next-token density adaptation on fixed grouped DEV."""
import sys,os,json,time,gc,shutil,hashlib,random
from pathlib import Path
import numpy as np
from ntl_identity_ce_20261201 import split,metrics,lexical,EXPECTED_TRAIN_SHA256,EXPECTED_FOLD_FINGERPRINT
from ntl_14b_token_identity_20261201 import BASE,REV,provenance
SEED=20261202
MAXLEN=256
K=4096
DIM=5120
EPOCHS=5
BATCH=512
ROOT=Path('/content/ntl-scd-private')
MANIFEST=Path('/content/scd-preflight.json')
OUTPUT=Path('/content/identity-scd-14b-aggregate.json')

def prepare(tr,va):
    from transformers import AutoTokenizer
    info=provenance()
    assert info['revision']==REV and len(info['weight_sha256'])==8
    assert info['weight_sha256']['model-00001-of-00008.safetensors']=='fd1c6d2cf56f0a67d4d1491e8fee36cc6e5bfd6a114ab4e61667a63763662b3a'
    tok=AutoTokenizer.from_pretrained(BASE,revision=REV,use_fast=True,trust_remote_code=False)
    assert tok.pad_token_id is not None or tok.eos_token_id is not None
    if tok.pad_token_id is None:tok.pad_token=tok.eos_token
    tok.padding_side='right'
    texts=tr.text.astype(str).tolist()+va.text.astype(str).tolist()
    seq=[]
    for i in range(0,len(texts),64):
        seq.extend(tok(texts[i:i+64],add_special_tokens=False,truncation=True,max_length=MAXLEN)['input_ids'])
    assert len(seq)==2699 and all(2<=len(s)<=MAXLEN for s in seq)
    lens=np.array([len(s)-1 for s in seq],dtype=np.int64)
    assert lens[:len(tr)].max()==MAXLEN-1 and lens[len(tr):].max()<=lens[:len(tr)].max()
    offsets=np.r_[0,np.cumsum(lens)]
    nt=int(offsets[len(tr)])
    targets=np.concatenate([np.array(s[1:],dtype=np.int64) for s in seq])
    uniq,cnt=np.unique(targets[:nt],return_counts=True)
    assert len(uniq)>K,'INSUFFICIENT_TRAIN_VOCAB'
    order=np.lexsort((uniq,-cnt))
    keep=uniq[order[:K]]
    assert len(np.unique(keep))==K
    mp={int(t):i for i,t in enumerate(keep)}
    buckets=np.fromiter((mp.get(int(t),K) for t in targets),dtype=np.int64,count=len(targets))
    report={'provenance':info,'train_rows':len(tr),'valid_rows':len(va),'train_target_tokens':nt,'valid_target_tokens':int(offsets[-1]-nt),'buckets':K+1,'partition_sha256':hashlib.sha256(keep.astype('<i8').tobytes()).hexdigest(),'train_covered_fraction':float(np.mean(buckets[:nt]<K)),'valid_covered_fraction':float(np.mean(buckets[nt:]<K))}
    print('IDENTITY_SCD_DATA='+json.dumps(report,sort_keys=True),flush=True)
    return tok,seq,offsets,keep,buckets,report

def extract(tok,seq,offsets,keep):
    import torch
    from transformers import AutoModelForCausalLM,BitsAndBytesConfig
    from ntl_scd_core import collapse_logits
    assert torch.cuda.is_available() and 'T4' in torch.cuda.get_device_name(0)
    assert shutil.disk_usage(ROOT).free>=45*2**30,'DISK_BUDGET'
    start=time.monotonic()
    q=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_compute_dtype=torch.float16,bnb_4bit_use_double_quant=True)
    model=AutoModelForCausalLM.from_pretrained(BASE,revision=REV,trust_remote_code=False,cache_dir=str(ROOT/'hf'),quantization_config=q,device_map={'':'cuda:0'},torch_dtype=torch.float16,attn_implementation='sdpa')
    assert model.config.hidden_size==DIM and model.config.num_hidden_layers==40 and model.config.vocab_size>int(keep.max())
    assert all(p.device.type=='cuda' for p in model.parameters())
    for p in model.parameters():p.requires_grad_(False)
    model.eval()
    keep_gpu=torch.as_tensor(keep,device='cuda',dtype=torch.long)
    total=int(offsets[-1])
    hcache=np.memmap(ROOT/'hidden.f16',mode='w+',dtype=np.float16,shape=(total,DIM))
    pcache=np.memmap(ROOT/'bucket_logp.f16',mode='w+',dtype=np.float16,shape=(total,K+1))
    torch.cuda.reset_peak_memory_stats()
    norm_error=0.
    with torch.inference_mode():
        # Real checkpoint causal LM parity, checked before extracting every row.
        z=torch.as_tensor(seq[0][:64],device='cuda',dtype=torch.long)[None]
        a=model(input_ids=z,use_cache=False,return_dict=True).logits
        b=model.lm_head(model.model(input_ids=z,use_cache=False,return_dict=True).last_hidden_state)
        parity=float((a.float()-b.float()).abs().max())
        assert parity<=.01,'LM_HEAD_PARITY'
        del a,b,z
        for i in range(0,len(seq),2):
            chunk=seq[i:i+2]
            width=max(map(len,chunk))
            ids=np.full((len(chunk),width),tok.pad_token_id,dtype=np.int64)
            mask=np.zeros_like(ids)
            for j,s in enumerate(chunk):
                ids[j,:len(s)]=s
                mask[j,:len(s)]=1
            inp=torch.as_tensor(ids,device='cuda');att=torch.as_tensor(mask,device='cuda')
            h=model.model(input_ids=inp,attention_mask=att,use_cache=False,return_dict=True).last_hidden_state
            assert h.shape==(len(chunk),width,DIM)
            for j,s in enumerate(chunk):
                n=len(s)-1
                startrow=int(offsets[i+j])
                for p in range(0,n,64):
                    count=min(64,n-p);a=startrow+p;b=a+count
                    v=h[j,p:p+count]
                    lp=collapse_logits(model.lm_head(v),keep_gpu)
                    assert torch.isfinite(v).all() and torch.isfinite(lp).all(),'NONFINITE_CACHE'
                    half=lp.to(torch.float16)
                    err=float((half.float().exp().sum(1)-1.).abs().max())
                    norm_error=max(norm_error,err)
                    hcache[a:b]=v.to('cpu',dtype=torch.float16).numpy()
                    pcache[a:b]=half.cpu().numpy()
                    del v,lp,half
            del h,inp,att
            if i%256==0:print('IDENTITY_SCD_EXTRACT_PROGRESS='+json.dumps({'rows':min(i+2,len(seq)),'total':len(seq),'seconds':round(time.monotonic()-start,1)}),flush=True)
    hcache.flush();pcache.flush()
    assert norm_error<=.005,'CACHE_NORMALIZATION_ERROR'
    report={'rows':len(seq),'target_tokens':total,'hidden_dim':DIM,'buckets':K+1,'head_parity_max_abs':parity,'cache_probability_mass_max_error':norm_error,'seconds':time.monotonic()-start,'peak_GiB':torch.cuda.max_memory_allocated()/2**30}
    print('IDENTITY_SCD_EXTRACT_DONE='+json.dumps(report),flush=True)
    del model;gc.collect();torch.cuda.empty_cache();shutil.rmtree(ROOT/'hf',ignore_errors=True)
    return hcache,pcache,report

def fit(hcache,pcache,offsets,buckets,train_y,ordered,ref,positions,doc):
    import torch
    from torch.nn import functional as F
    from ntl_scd_core import DensityHead,score_sources
    random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.benchmark=False
    ntrain_docs=len(train_y);ntrain=int(offsets[ntrain_docs]);total=int(offsets[-1])
    lens=np.diff(offsets)
    weights=(ntrain/ntrain_docs)/lens[:ntrain_docs]
    model=DensityHead(DIM,K+1,18,32).cuda()
    init=hashlib.sha256(b''.join(p.detach().cpu().numpy().tobytes() for p in model.parameters())).hexdigest()
    params=list(model.parameters())
    opt=torch.optim.AdamW(params,lr=1e-3,weight_decay=.01)
    rng=np.random.default_rng(SEED)
    arm='C1' if ordered else 'C0'
    start=time.monotonic();steps=0;tokens=0;losses=[];changed=False;context_changed=False
    before=model.bias.detach().clone();before_down=model.down.weight.detach().clone()
    torch.cuda.reset_peak_memory_stats()
    def get(ix,context):
        v=np.array(hcache[ix],copy=True) if context else ref[positions[ix]]
        x=torch.from_numpy(v).cuda().float()
        base=torch.from_numpy(np.array(pcache[ix],copy=True)).cuda().float()
        target=torch.from_numpy(buckets[ix]).cuda()
        return x,base,target
    model.train()
    for ep in range(EPOCHS):
        perm=rng.permutation(ntrain)
        sumloss=0.
        for i in range(0,ntrain,BATCH):
            ix=np.sort(perm[i:i+BATCH])
            x,base,tgt=get(ix,ordered)
            d=doc[ix]
            y=torch.as_tensor(train_y[d],device='cuda',dtype=torch.long)
            w=torch.as_tensor(weights[d],device='cuda',dtype=torch.float32)
            opt.zero_grad(set_to_none=True)
            logp=model(x,base,y)
            loss=-(logp.gather(1,tgt[:,None]).squeeze(1)*w).mean()
            assert torch.isfinite(loss),'NONFINITE_DENSITY_LOSS'
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            if steps==0:assert model.bias.grad is not None and model.bias.grad.abs().sum()>0
            opt.step()
            steps+=1;tokens+=len(ix);sumloss+=float(loss.detach())*len(ix)
            del x,base,tgt,logp,loss,w,y
        assert tokens==(ep+1)*ntrain
        losses.append(sumloss/ntrain)
        print('IDENTITY_SCD_TRAIN_PROGRESS='+json.dumps({'arm':arm,'epoch':ep+1,'updates':steps,'token_exposures':tokens,'weighted_bucket_nll':losses[-1],'seconds':round(time.monotonic()-start,1)}),flush=True)
    changed=bool((model.bias.detach()!=before).any().item())
    context_changed=bool((model.down.weight.detach()!=before_down).any().item())
    assert changed and context_changed and tokens==ntrain*EPOCHS and steps==((ntrain+BATCH-1)//BATCH)*EPOCHS
    train_seconds=time.monotonic()-start
    model.eval()
    def eval_context(context):
        sums=np.zeros((len(lens)-ntrain_docs,18),dtype=np.float64)
        with torch.no_grad():
            for i in range(ntrain,total,128):
                ix=np.arange(i,min(i+128,total))
                x,base,tgt=get(ix,context)
                scores=score_sources(model,x,base,tgt,18)
                assert torch.isfinite(scores).all()
                np.add.at(sums,doc[ix]-ntrain_docs,scores.cpu().numpy())
                del x,base,tgt,scores
        return (sums/lens[ntrain_docs:,None]).argmax(1)
    prediction=eval_context(ordered)
    ablation=eval_context(False) if ordered else prediction
    report={'arm':arm,'epochs':EPOCHS,'updates':steps,'token_exposures':tokens,'document_exposures':EPOCHS*ntrain_docs,'parameters':sum(p.numel() for p in params),'init_sha256':init,'bias_updated':changed,'context_weights_updated':context_changed,'epoch_weighted_bucket_nll':losses,'train_seconds':train_seconds,'train_eval_seconds':time.monotonic()-start,'peak_GiB':torch.cuda.max_memory_allocated()/2**30}
    print('IDENTITY_SCD_ARM_DONE='+json.dumps(report),flush=True)
    del model,opt,params;gc.collect();torch.cuda.empty_cache()
    return prediction,ablation,report

def main():
    tr,va,labels=split(Path(sys.argv[1]))
    tok,seq,offsets,keep,buckets,data=prepare(tr,va)
    if len(sys.argv)>2 and sys.argv[2]=='--preflight':
        Path(sys.argv[3]).write_text(json.dumps(data,sort_keys=True))
        return
    assert data==json.loads(MANIFEST.read_text()),'PREFLIGHT_DATA_MISMATCH'
    from ntl_scd_core import position_reference,token_positions
    ROOT.mkdir(parents=True,exist_ok=False)
    try:
        lex=lexical(tr,va)
        h,p,ex=extract(tok,seq,offsets,keep)
        del tok,seq;gc.collect()
        pos=token_positions(offsets)
        doc=np.repeat(np.arange(len(offsets)-1,dtype=np.int32),np.diff(offsets))
        ref=position_reference(h,offsets,len(tr))
        assert ref.shape==(MAXLEN-1,DIM) and len(doc)==len(pos)==len(buckets)
        y=np.array([labels.index(s) for s in tr.model],dtype=np.int64)
        c0,_,r0=fit(h,p,offsets,buckets,y,False,ref,pos,doc)
        c1,abl,r1=fit(h,p,offsets,buckets,y,True,ref,pos,doc)
        assert r0['parameters']==r1['parameters'] and r0['init_sha256']==r1['init_sha256']
        names=np.array(labels)
        def compare(a,b):
            r=metrics(va,labels,a,b);r['control_BA18']=r.pop('lexical_BA18');r['candidate_BA18']=r.pop('qlora_BA18');r.pop('advance_to_full_fold')
            return r
        m=compare(names[c0],names[c1]);l=compare(lex,names[c1]);a=compare(names[abl],names[c1])
        gate=all(r['candidate_BA18']>=.45 and r['delta']>=.10 and r['CI95'][0]>1e-9 for r in (m,l)) and a['delta']>=.05
        report={'scope':'official_train_fold0_scd_14b_spent_DEV','source_sha':EXPECTED_TRAIN_SHA256,'fold_fingerprint':EXPECTED_FOLD_FINGERPRINT,'data':data,'extraction':ex,'arms':[r0,r1],'result':m,'vs_lexical':l,'context_ablation':a,'advance_to_full_fold':bool(gate),'independent':False,'fivefold_complete':False,'official_submission':False,'promotion':False}
        OUTPUT.write_text(json.dumps(report,sort_keys=True))
        print('IDENTITY_SCD_RESULT='+json.dumps(report,sort_keys=True),flush=True)
        del h,p
    finally:
        shutil.rmtree(ROOT,ignore_errors=True)
if __name__=='__main__':main()

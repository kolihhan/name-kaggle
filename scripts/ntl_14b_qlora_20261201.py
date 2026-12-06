"""Actual Qwen3-14B-Base all-layer QLoRA, one fixed complete epoch, private Colab."""
import sys,json,time,random
from pathlib import Path
import numpy as np
from ntl_identity_ce_20261201 import split,metrics,lexical,SEED,EXPECTED_TRAIN_SHA256,EXPECTED_FOLD_FINGERPRINT
from ntl_14b_token_identity_20261201 import BASE,REV,provenance
MICRO=4
ACCUM=2
MAXLEN=192
EPOCHS=1

def train(tr,va,labels):
    import torch
    from torch.nn import functional as F
    from transformers import AutoTokenizer,get_linear_schedule_with_warmup
    import ntl_pccl_17b_real_qlora_colab_20261120 as prior
    assert torch.cuda.is_available() and 'T4' in torch.cuda.get_device_name(0)
    prior.BASE=BASE;prior.REVISION=REV;prior.SEED=SEED
    prior.deterministic()
    tok=AutoTokenizer.from_pretrained(BASE,revision=REV,use_fast=True,trust_remote_code=False)
    tok.padding_side='right'
    if tok.pad_token_id is None:tok.pad_token=tok.eos_token
    # Pre-tokenize only owner-private training texts for length-aware batching.
    data=tok(tr.text.astype(str).tolist(),truncation=True,max_length=MAXLEN,add_special_tokens=True)
    lengths=np.array([len(x) for x in data['input_ids']])
    assert len(lengths)==2159 and np.all(lengths>0)
    rng=np.random.default_rng(SEED)
    perm=rng.permutation(len(tr))
    perm=np.concatenate([p[np.argsort(lengths[p],kind='stable')] for p in (perm[i:i+64] for i in range(0,len(perm),64))])
    assert np.array_equal(np.sort(perm),np.arange(len(tr)))
    net,nparam=prior.make_model(18)
    assert net.config.hidden_size==5120 and net.config.num_hidden_layers==40
    net.config.pad_token_id=tok.pad_token_id;net.get_base_model().config.pad_token_id=tok.pad_token_id
    assert all(p.device.type=='cuda' for p in net.parameters()),'UNEXPECTED_CPU_OFFLOAD'
    params=[p for p in net.parameters() if p.requires_grad]
    assert all(p.dtype==torch.float32 for p in params),'UNEXPECTED_TRAINABLE_DTYPE'
    adapted=[name for name,m in net.named_modules() if hasattr(m,'lora_A') and hasattr(m,'lora_B') and 'default' in m.lora_A and 'default' in m.lora_B]
    targets=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj']
    coverage={t:sum(n.endswith('.'+t) for n in adapted) for t in targets}
    assert len(adapted)==280 and all(n==40 for n in coverage.values()),'ADAPTER_COVERAGE_MISMATCH'
    bparams=[(n,p) for n,p in net.named_parameters() if p.requires_grad and '.lora_B.' in n]
    assert len(bparams)==280
    assert all(('lora_' in n or 'score' in n) for n,p in net.named_parameters() if p.requires_grad)
    print('IDENTITY_14B_QLORA_CONFIG='+json.dumps({'trainable_parameters':nparam,'coverage':coverage,'trainable_dtype':'float32','gpu':torch.cuda.get_device_name(0),'max_tokens':MAXLEN,'steps':270,'train_rows':len(tr),'load_peak_GiB':torch.cuda.max_memory_allocated()/2**30}),flush=True)
    optim=torch.optim.AdamW(params,lr=2e-4,weight_decay=.01)
    steps=(len(tr)+MICRO*ACCUM-1)//(MICRO*ACCUM)
    assert steps==270
    sched=get_linear_schedule_with_warmup(optim,num_warmup_steps=int(.05*steps),num_training_steps=steps)
    encode=lambda texts:{k:v.to('cuda') for k,v in tok(texts,padding=True,truncation=True,max_length=MAXLEN,return_tensors='pt').items()}
    yi=np.array([labels.index(k) for k in tr.model])
    losses=[];updates=0;exposures=0;started=time.monotonic();actual_adapter_update=False
    net.train();optim.zero_grad(set_to_none=True)
    for block in range(0,len(perm),MICRO*ACCUM):
        indices=perm[block:block+MICRO*ACCUM]
        for pos in range(0,len(indices),MICRO):
            ix=indices[pos:pos+MICRO]
            inputs=encode(tr.text.iloc[ix].astype(str).tolist())
            target=torch.tensor(yi[ix],device='cuda',dtype=torch.long)
            out=net(**inputs,return_dict=True)
            ce=F.cross_entropy(out.logits.float(),target)
            if not torch.isfinite(ce):raise RuntimeError('NONFINITE_CE')
            (ce*len(ix)/len(indices)).backward()
            losses.append(float(ce.detach()));exposures+=len(ix)
            del out,inputs,ce,target
        torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        selected=None
        if updates==1:
            # Warmup starts at LR=0; verify the first nonzero-LR update.
            assert optim.param_groups[0]['lr']>0
            for n,p in bparams:
                if p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().max().item()>0:
                    selected=p
                    before=p.detach().clone()
                    break
            assert selected is not None,'NO_NONZERO_LORA_GRADIENT'
        optim.step();sched.step();optim.zero_grad(set_to_none=True)
        if selected is not None:
            actual_adapter_update=bool((selected.detach()!=before).any().item())
            assert actual_adapter_update,'NO_LORA_WEIGHT_UPDATE'
            del before
        updates+=1
        if updates==1 or updates%10==0 or updates==steps:
            print('IDENTITY_14B_QLORA_PROGRESS='+json.dumps({'updates':updates,'target_steps':steps,'exposures':exposures,'mean_recent_ce':float(np.mean(losses[-20:])),'elapsed_seconds':round(time.monotonic()-started,1),'peak_GiB':torch.cuda.max_memory_allocated()/2**30,'actual_adapter_update':actual_adapter_update}),flush=True)
    assert updates==270 and exposures==2159 and actual_adapter_update
    net.eval();pred=[]
    with torch.inference_mode():
        for i in range(0,len(va),4):
            logits=net(**encode(va.text.iloc[i:i+4].astype(str).tolist()),return_dict=True).logits
            assert torch.isfinite(logits).all()
            pred.extend(logits.argmax(1).cpu().tolist())
    assert len(pred)==len(va)
    return np.array(labels)[pred],{'updates':updates,'exposures':exposures,'epochs':EPOCHS,'trainable_parameters':nparam,'coverage':coverage,'actual_adapter_update':actual_adapter_update,'first_20_ce':float(np.mean(losses[:20])),'last_20_ce':float(np.mean(losses[-20:])),'gpu_name':torch.cuda.get_device_name(0),'peak_GiB':torch.cuda.max_memory_allocated()/2**30,'seconds':time.monotonic()-started}

def main():
    tr,va,labels=split(Path(sys.argv[1]))
    info=provenance()
    if len(sys.argv)>2 and sys.argv[2]=='--preflight':
        print('IDENTITY_14B_QLORA_DATA_OK='+json.dumps({'train_rows':len(tr),'valid_rows':len(va),'classes':18,'epochs':1,'updates':270}),flush=True)
        return
    base=lexical(tr,va)
    print('IDENTITY_LEXICAL_CONTROL='+str(float(np.mean(base==va.model.to_numpy()))),flush=True)
    pred,run=train(tr,va,labels)
    primary=metrics(va,labels,base,pred)
    primary['advance_to_full_fold']=bool(primary['qlora_BA18']>=.45 and primary['delta']>=.10 and primary['CI95'][0]>1e-9)
    report={'scope':'official_train_fold0_14b_qlora_spent_DEV','training':run,'result':primary,'source_sha':EXPECTED_TRAIN_SHA256,'fold_fingerprint':EXPECTED_FOLD_FINGERPRINT,'train_rows':len(tr),'valid_rows':len(va),'backbone':BASE,'provenance':info,'backbone_frozen':False,'independent':False,'fivefold_complete':False,'promotion':False,'official_submission':False}
    Path('/content/identity-14b-qlora-aggregate.json').write_text(json.dumps(report,sort_keys=True))
    print('IDENTITY_14B_QLORA_RESULT='+json.dumps(report,sort_keys=True),flush=True)
if __name__=='__main__':main()

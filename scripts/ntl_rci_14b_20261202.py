"""Independent 14B reference-conditioned identity model; two matched 3-epoch arms."""
import os,sys,time,json,gc,shutil,random
from pathlib import Path
import numpy as np
from ntl_identity_ce_20261201 import split,metrics,lexical,SEED,EXPECTED_TRAIN_SHA256,EXPECTED_FOLD_FINGERPRINT
from ntl_14b_token_identity_20261201 import BASE,REV,provenance
from ntl_rci_core import plan_epoch,reference_loss,bank_scores,shuffle_by_prompt
MAXLEN=192
EPOCHS=3
PREFIX=32
DIM=5120
CACHE='/content/rci-private-states.f16'

def plan(tr,labels):
    y=np.array([labels.index(k) for k in tr.model])
    blocks=[[i for i,k in enumerate(labels) if k.startswith(pre)] for pre in ('claude-','gpt-','gemini-')]
    blocks.append(sorted(set(range(18))-set(sum(blocks,[]))))
    assert list(map(len,blocks))==[5,5,4,4]
    rng=np.random.default_rng(SEED)
    p=tr.prompt_id.to_numpy()
    plans=[plan_epoch(p,y,blocks,rng) for _ in range(EPOCHS)]
    assert all(len(ep)==241 and sum(len(ix) for ix,k in ep)==2159 and sum(k==0 for ix,k in ep)==1 for ep in plans)
    for ep in plans:
        for ix,k in ep:
            if k:
                assert k>=2 and np.array_equal(y[ix[:k]],y[ix[k:]]) and len(set(p[ix[:k]]))==len(set(p[ix[k:]]))==1 and p[ix[0]]!=p[ix[-1]]
    print('IDENTITY_RCI_PLAN='+json.dumps({'epochs':EPOCHS,'updates_per_arm':723,'exposures_per_arm':6477,'prompt_pairs_per_epoch':60,'family_blocks':list(map(len,blocks))}),flush=True)
    return plans,y

def seed():
    import torch
    random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.benchmark=False

def prefix_cache(tr,va):
    import torch
    from torch import nn
    from transformers import AutoModel,AutoTokenizer,BitsAndBytesConfig
    assert torch.cuda.is_available() and 'T4' in torch.cuda.get_device_name(0)
    assert shutil.disk_usage('/content').free>=40*2**30
    seed()
    tok=AutoTokenizer.from_pretrained(BASE,revision=REV,trust_remote_code=False)
    tok.padding_side='right'
    if tok.pad_token_id is None:tok.pad_token=tok.eos_token
    quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_compute_dtype=torch.float16,bnb_4bit_use_double_quant=True)
    model=AutoModel.from_pretrained(BASE,revision=REV,trust_remote_code=False,quantization_config=quant,device_map={'':'cuda:0'},torch_dtype=torch.float16,attn_implementation='sdpa')
    assert model.config.model_type=='qwen3' and model.config.num_hidden_layers==40 and model.config.hidden_size==DIM
    assert all(p.device.type=='cuda' for p in model.parameters())
    for p in model.parameters():p.requires_grad_(False)
    model.eval();model.config.use_cache=False
    lo=nn.ModuleList(list(model.layers)[:PREFIX]);hi=nn.ModuleList(list(model.layers)[PREFIX:]);norm=model.norm
    def prefix():
        model.layers=lo;model.norm=nn.Identity()
    def suffix():
        model.layers=hi;model.norm=norm
    def encode(texts):
        return {k:v.cuda() for k,v in tok(texts,padding='max_length',truncation=True,max_length=MAXLEN,return_tensors='pt').items()}
    # Check the split against the real original quantized 40-layer model, before any weights change.
    with torch.no_grad():
        batch=encode(tr.text.iloc[:4].astype(str).tolist())
        ref=model(**batch,use_cache=False,return_dict=True).last_hidden_state
        prefix()
        mid=model(**batch,use_cache=False,return_dict=True).last_hidden_state
        suffix()
        out=model(inputs_embeds=mid,attention_mask=batch['attention_mask'],use_cache=False,return_dict=True).last_hidden_state
        valid=batch['attention_mask'].bool()
        diff=float((ref[valid].float()-out[valid].float()).abs().max())
        cos=float(torch.nn.functional.cosine_similarity(ref[valid].float(),out[valid].float(),dim=-1).min())
        assert diff<=.03 and cos>=.9999,'SPLIT_PARITY_FAILED'
        print('IDENTITY_RCI_SPLIT_PARITY='+json.dumps({'max_abs':diff,'min_cosine':cos,'prefix_layers':PREFIX,'suffix_layers':40-PREFIX}),flush=True)
        del ref,mid,out,batch,valid
    prefix()
    texts=tr.text.astype(str).tolist()+va.text.astype(str).tolist()
    cache=np.memmap(CACHE,mode='w+',shape=(len(texts),MAXLEN,DIM),dtype=np.float16)
    lengths=np.empty(len(texts),dtype=np.int64);start=time.monotonic()
    with torch.no_grad():
        for i in range(0,len(texts),4):
            batch=encode(texts[i:i+4]);mask=batch['attention_mask'];l=mask.sum(1)
            assert (l>0).all() and torch.equal(mask.bool(),torch.arange(MAXLEN,device='cuda')[None,:]<l[:,None])
            out=model(**batch,use_cache=False,return_dict=True).last_hidden_state
            assert out.shape==(len(l),MAXLEN,DIM) and torch.isfinite(out).all()
            cache[i:i+len(l)]=out.cpu().to(torch.float16).numpy();lengths[i:i+len(l)]=l.cpu().numpy()
            del batch,out,mask,l
            if i%512==0:print('IDENTITY_RCI_CACHE_PROGRESS='+json.dumps({'rows':min(i+4,len(texts)),'total':len(texts),'seconds':round(time.monotonic()-start,1)}),flush=True)
    cache.flush()
    info={'rows':len(texts),'tokens':int(lengths.sum()),'seconds':time.monotonic()-start,'peak_GiB':torch.cuda.max_memory_allocated()/2**30,'parity_max_abs':diff,'parity_min_cosine':cos}
    print('IDENTITY_RCI_CACHE_DONE='+json.dumps(info),flush=True)
    suffix();del lo,tok,texts
    gc.collect();torch.cuda.empty_cache()
    return model,cache,lengths,info

def make_trainable(model):
    import torch
    from torch import nn
    from torch.nn import functional as F
    from peft import prepare_model_for_kbit_training,get_peft_model,LoraConfig,TaskType
    model=prepare_model_for_kbit_training(model,use_gradient_checkpointing=True,gradient_checkpointing_kwargs={'use_reentrant':False})
    cfg=LoraConfig(r=8,lora_alpha=16,lora_dropout=0.,bias='none',target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'],task_type=TaskType.FEATURE_EXTRACTION)
    net=get_peft_model(model,cfg)
    net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    names=[n for n,m in net.named_modules() if hasattr(m,'lora_A') and hasattr(m,'lora_B') and 'default' in m.lora_A and 'default' in m.lora_B]
    coverage={x:sum(n.endswith('.'+x) for n in names) for x in cfg.target_modules}
    assert len(names)==56 and all(v==8 for v in coverage.values())
    assert all('lora_' in n for n,p in net.named_parameters() if p.requires_grad)
    class Head(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj=nn.Sequential(nn.Linear(DIM,256),nn.GELU(),nn.LayerNorm(256))
            self.combine=nn.Sequential(nn.Linear(768,256),nn.GELU(),nn.LayerNorm(256))
            self.weight=nn.Parameter(torch.empty(18,256));nn.init.normal_(self.weight,std=.02)
        def forward(self,h,l):
            z=self.proj(h.float());row=torch.arange(len(z),device=z.device)
            last=z[row,l-1]
            m=(torch.arange(z.shape[1],device=z.device)[None,:]<l[:,None]).float().unsqueeze(-1)
            mean=(z*m).sum(1)/l[:,None]
            std=(((z-mean[:,None,:]).square()*m).sum(1)/l[:,None]+1e-6).sqrt()
            emb=F.normalize(self.combine(torch.cat([last,mean,std],1)),dim=-1)
            return emb,10*(emb@F.normalize(self.weight,dim=-1).T)
    seed();head=Head().cuda()
    params=[p for p in net.parameters() if p.requires_grad]+list(head.parameters())
    assert all(p.dtype==torch.float32 and p.device.type=='cuda' for p in params)
    n=sum(p.numel() for p in params)
    print('IDENTITY_RCI_CONFIG='+json.dumps({'trainable_parameters':n,'coverage':coverage,'frozen_prefix_layers':PREFIX,'head_parameters':sum(p.numel() for p in head.parameters())}),flush=True)
    return net,head,params,coverage

def run_arm(arm,net,head,params,initial,cache,lengths,plans,y,tr,va):
    import torch
    from torch.nn import functional as F
    from transformers import get_linear_schedule_with_warmup
    seed()
    with torch.no_grad():
        for p,b in zip(params,initial):p.copy_(b)
    opt=torch.optim.AdamW(params,lr=2e-4,weight_decay=.01)
    steps=723
    sched=get_linear_schedule_with_warmup(opt,num_warmup_steps=int(.05*steps),num_training_steps=steps)
    bp=[p for n,p in net.named_parameters() if p.requires_grad and '.lora_B.' in n]
    assert len(bp)==56
    def forward(ix):
        l=torch.from_numpy(lengths[ix].copy()).cuda()
        width=int(l.max())
        x=torch.from_numpy(np.array(cache[ix,:width,:],copy=True)).cuda()
        mask=(torch.arange(width,device='cuda')[None,:]<l[:,None]).long()
        h=net(inputs_embeds=x,attention_mask=mask,use_cache=False,return_dict=True).last_hidden_state
        return head(h,l)
    net.train();head.train();start=time.monotonic();updates=0;exposures=0;aux=0;losses=[];ce_losses=[];ref_losses=[];changed=False
    torch.cuda.reset_peak_memory_stats()
    for ep,batches in enumerate(plans):
        for ix,k in batches:
            opt.zero_grad(set_to_none=True)
            emb,logits=forward(ix);target=torch.as_tensor(y[ix],device='cuda')
            ce=F.cross_entropy(logits,target);loss=ce
            if arm=='C1' and k:
                rl=reference_loss(emb,k);loss=.5*ce+.5*rl;aux+=len(ix);ref_losses.append(float(rl.detach()))
            assert torch.isfinite(loss),'NONFINITE_RCI_LOSS'
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            selected=None
            if updates==1:
                assert opt.param_groups[0]['lr']>0
                for p in bp:
                    if p.grad is not None and p.grad.abs().max().item()>0:
                        selected=p;before=p.detach().clone();break
                assert selected is not None,'NO_ADAPTER_GRADIENT'
            opt.step();sched.step()
            if selected is not None:
                changed=bool((selected.detach()!=before).any().item());assert changed,'NO_ADAPTER_CHANGE';del before
            updates+=1;exposures+=len(ix);losses.append(float(loss.detach()));ce_losses.append(float(ce.detach()))
            del emb,logits,ce,loss,target
            if arm=='C1' and k:del rl
            if updates==1 or updates%50==0 or updates==steps:print('IDENTITY_RCI_TRAIN_PROGRESS='+json.dumps({'arm':arm,'epoch':ep+1,'updates':updates,'exposures':exposures,'loss':float(np.mean(losses[-30:])),'seconds':round(time.monotonic()-start,1),'peak_GiB':torch.cuda.max_memory_allocated()/2**30}),flush=True)
        assert exposures==(ep+1)*2159
    assert updates==steps and exposures==6477 and changed and aux==(6474 if arm=='C1' else 0)
    net.eval();head.eval();all_emb=[];all_logits=[]
    with torch.no_grad():
        for i in range(0,len(cache),8):
            ix=np.arange(i,min(i+8,len(cache)))
            emb,logits=forward(ix)
            assert torch.isfinite(emb).all() and torch.isfinite(logits).all()
            all_emb.append(emb.cpu());all_logits.append(logits.cpu())
    z=torch.cat(all_emb);scores=torch.cat(all_logits)[len(tr):]
    bank=z[:len(tr)];query=z[len(tr):]
    ref=bank_scores(query,bank,y,18)
    shuffled=shuffle_by_prompt(tr.prompt_id.to_numpy(),y,np.random.default_rng(SEED+1))
    assert not np.array_equal(shuffled,y) and np.array_equal(np.bincount(shuffled),np.bincount(y))
    sh=bank_scores(query,bank,shuffled,18)
    joint=lambda a,b:.5*F.log_softmax(a,dim=1)+.5*F.log_softmax(b,dim=1)
    preds={'ce':scores.argmax(1).numpy(),'reference':ref.argmax(1).numpy(),'joint':joint(scores,ref).argmax(1).numpy(),'reference_shuffled':sh.argmax(1).numpy(),'joint_shuffled':joint(scores,sh).argmax(1).numpy()}
    report={'arm':arm,'epochs':EPOCHS,'updates':updates,'exposures':exposures,'aux_rows':aux,'actual_adapter_update':changed,'first30_loss':float(np.mean(losses[:30])),'last30_loss':float(np.mean(losses[-30:])),'last30_ce':float(np.mean(ce_losses[-30:])),'last30_reference':float(np.mean(ref_losses[-30:])) if ref_losses else None,'seconds':time.monotonic()-start,'peak_GiB':torch.cuda.max_memory_allocated()/2**30}
    print('IDENTITY_RCI_ARM_DONE='+json.dumps(report),flush=True)
    del opt,sched,all_emb,all_logits,z,scores,bank,query,ref,sh
    gc.collect();torch.cuda.empty_cache()
    return preds,report

def main():
    tr,va,labels=split(Path(sys.argv[1]));plans,y=plan(tr,labels);info=provenance()
    if len(sys.argv)>2 and sys.argv[2]=='--preflight':return
    base=lexical(tr,va)
    model,cache,lengths,extract=prefix_cache(tr,va)
    net,head,params,coverage=make_trainable(model)
    initial=[p.detach().cpu().clone() for p in params]
    a,ar=run_arm('C0',net,head,params,initial,cache,lengths,plans,y,tr,va)
    b,br=run_arm('C1',net,head,params,initial,cache,lengths,plans,y,tr,va)
    yv=np.array([labels.index(k) for k in va.model])
    def compare(old,new):
        r=metrics(va,labels,np.array(labels)[old],np.array(labels)[new])
        r['control_BA18']=r.pop('lexical_BA18');r['candidate_BA18']=r.pop('qlora_BA18');r.pop('advance_to_full_fold')
        return r
    p0=compare(a['ce'],b['joint']);p1=compare(a['joint'],b['joint']);sh=compare(b['reference_shuffled'],b['reference'])
    gate=all(r['candidate_BA18']>=.45 and r['delta']>=.10 and r['CI95'][0]>1e-9 for r in (p0,p1)) and sh['delta']>=.05
    report={'scope':'official_train_fold0_rci_14b_spent_DEV','provenance':info,'source_sha':EXPECTED_TRAIN_SHA256,'fold_fingerprint':EXPECTED_FOLD_FINGERPRINT,'extraction':extract,'coverage':coverage,'trainable_parameters':sum(p.numel() for p in params),'arms':[ar,br],'BA18':{arm:{k:float(np.mean(v==yv)) for k,v in pred.items()} for arm,pred in [('C0',a),('C1',b)]},'candidate_vs_C0_CE':p0,'candidate_vs_C0_joint':p1,'C1_CE_vs_C0_CE':compare(a['ce'],b['ce']),'reference_label_shuffle_falsifier':sh,'lexical_BA18':float(np.mean(base==va.model.to_numpy())),'advance_to_full_fold':bool(gate),'independent':False,'fivefold_complete':False,'promotion':False,'official_submission':False,'train_rows':len(tr),'valid_rows':len(va)}
    del cache;os.unlink(CACHE)
    Path('/content/identity-rci-14b-aggregate.json').write_text(json.dumps(report,sort_keys=True))
    print('IDENTITY_RCI_RESULT='+json.dumps(report,sort_keys=True),flush=True)
if __name__=='__main__':main()

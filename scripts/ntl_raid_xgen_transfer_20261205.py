"""RAID wiki-only generator identity transfer: full 18-class spent DEV.
Source: Dugan et al. ACL 2024 RAID, released dataset MIT; generated outputs only
from four MIT/Apache base models. No human Wiki prose, recipe rows, prompts,
or proprietary generator outputs used as training input. Preserve attribution.
No public raw data, embeddings, checkpoints, predictions, or Kaggle submission.
"""
import csv,collections,gc,hashlib,json,math,os,random,re,sys,time
from pathlib import Path
import numpy as np
import pandas as pd
BASE="answerdotai/ModernBERT-large"
SEED=20261205
MODELS=("gpt2","mistral","mistral-chat","mpt")
BATCH=8
MAXLEN=256
EXT_EPOCHS=1
HOST_EPOCHS=2
CAP=8400
PINS={"train.csv":"40a22ce8d88c5f46feb4637a099db815bef5f713ffe53e89dbe1b7b21de77707","train_none.csv":"c5467bca6fc7f5c728c676450c7f84ce401df6c6ccc6d82c47e3b5f3c6d6fce4"}
FP="bf6f47bfaeebdf817a1f7972b54deabbe5e54fb087c77753b6361970d0c9ee0d"
def log(k,v):print("NTL_XGEN_"+k+"="+json.dumps(v,sort_keys=True),flush=True)
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def norm(s):return " ".join(str(s).split()).casefold()
def prepare(root):
    for n,h in PINS.items():assert sha(root/n)==h,n
    from train_modernbert_cv import build_folds,fold_fingerprint
    t=build_folds(pd.read_csv(root/"train.csv"))
    assert fold_fingerprint(t)==FP and len(t)==2699 and t.prompt_id.nunique()==150 and t.model.nunique()==18
    seen=set(t.text.map(norm));groups=collections.defaultdict(dict);dups=set()
    csv.field_size_limit(10000000)
    with (root/"train_none.csv").open(encoding="utf-8-sig",newline="") as f:
        rd=csv.DictReader(f)
        assert {"source_id","model","domain","decoding","repetition_penalty","attack","generation"}<=set(rd.fieldnames or [])
        for row in rd:
            m=row["model"];d=row["decoding"];p=row["repetition_penalty"];s=row["source_id"]
            if row["domain"]!="wiki" or m not in MODELS or row["attack"]!="none" or d not in ("greedy","sampling") or p not in ("yes","no") or not s:continue
            txt=row["generation"];matches=list(re.finditer(r"\S+",txt))
            if len(matches)<40:continue
            text=txt[:matches[min(249,len(matches)-1)].end()]
            key=(s,d,p)
            if m in groups[key]:dups.add(key);continue
            groups[key][m]=text
    blocks={k:v for k,v in groups.items() if k not in dups and set(v)==set(MODELS) and len({norm(x) for x in v.values()})==4}
    assert len(blocks)==6765
    assert not any(norm(x) in seen for v in blocks.values() for x in v.values()),"OFFICIAL_EXACT_OVERLAP"
    def held(s):return int(hashlib.sha256(("ntl-raid-xgen-20261204|"+s).encode()).hexdigest()[:8],16)%5==0
    fit=sorted(k for k in blocks if not held(k[0]));val=sorted(k for k in blocks if held(k[0]))
    assert len(fit)==5409 and len(val)==1356
    assert not {k[0] for k in fit}&{k[0] for k in val}
    # Pair blocks from distinct documents AND distinct decode/penalty cells.
    rng=random.Random(SEED);queues=collections.defaultdict(list)
    for k in fit:queues[k[1:]].append(k)
    for v in queues.values():rng.shuffle(v)
    pairs=[];paired=0
    while any(queues.values()):
        active=sorted((k for k in queues if queues[k]),key=lambda k:(-len(queues[k]),k))
        a=queues[active[0]].pop();b=None
        for cell in active[1:]:
            q=queues[cell]
            j=next((i for i in range(len(q)-1,-1,-1) if q[i][0]!=a[0]),None)
            if j is not None:b=q.pop(j);break
        if b is None:
            # Retain full exposure, including a possible final unmatched block.
            for cell in active:
                if queues[cell]:b=queues[cell].pop();break
        batch=[a] if b is None else [a,b]
        paired+=int(b is not None and a[0]!=b[0] and a[1:]!=b[1:])*len(batch)
        pairs.append(batch)
    rng.shuffle(pairs)
    assert sorted(k for batch in pairs for k in batch)==fit
    assert paired/len(fit)>=.95,"PAIR_COVERAGE"
    folds=[(np.flatnonzero(t.fold_id.to_numpy()!=f),np.flatnonzero(t.fold_id.to_numpy()==f)) for f in range(5)]
    assert all(not set(t.prompt_id.iloc[a])&set(t.prompt_id.iloc[b]) for a,b in folds)
    assert sum(len(b) for _,b in folds)==2699
    log("DATA",{"fit_rows":4*len(fit),"validation_rows":4*len(val),"fit_documents":len({k[0] for k in fit}),"held_documents":len({k[0] for k in val}),"paired_block_fraction":paired/len(fit),"fit_batches":len(pairs),"host_rows":len(t),"fold_fingerprint":FP,"generated_wiki_only":True})
    return t,folds,blocks,pairs,val
def main(root):
    t,folds,blocks,pairs,val=prepare(root)
    if "--preflight" in sys.argv:return
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader
    from transformers import AutoModelForSequenceClassification,AutoTokenizer,DataCollatorWithPadding,get_linear_schedule_with_warmup
    from huggingface_hub import HfApi
    assert torch.cuda.is_available() and "T4" in torch.cuda.get_device_name(0)
    torch.set_num_threads(2);start=time.monotonic()
    info=HfApi().model_info(BASE)
    assert not info.private and not info.gated and getattr(info.card_data,"license",None)=="apache-2.0"
    revision=info.sha
    tok=AutoTokenizer.from_pretrained(BASE,revision=revision,trust_remote_code=False)
    pad=DataCollatorWithPadding(tok,pad_to_multiple_of=8)
    labels=sorted(t.model.unique());mapping={l:i for i,l in enumerate(labels)}
    def encode(texts,ys):
        x=tok(texts,truncation=True,max_length=MAXLEN)
        return [{"input_ids":a,"attention_mask":b,"labels":int(c)} for a,b,c in zip(x["input_ids"],x["attention_mask"],ys)]
    all_keys=sorted(blocks)
    ext=encode([blocks[k][m] for k in all_keys for m in MODELS],list(range(4))*len(all_keys))
    lookup={k:ext[4*i:4*i+4] for i,k in enumerate(all_keys)}
    ext_batches=[]
    for b in pairs:
        good=len(b)==2 and b[0][0]!=b[1][0] and b[0][1:]!=b[1][1:]
        ext_batches.append(([x for k in b for x in lookup[k]],good))
    ext_val=[x for k in val for x in lookup[k]]
    host=encode(t.text.tolist(),[mapping[v] for v in t.model])
    del ext,lookup,blocks;gc.collect()
    def seed(s):
        random.seed(s);np.random.seed(s);torch.manual_seed(s);torch.cuda.manual_seed_all(s)
    def fresh(n):
        seed(SEED)
        return AutoModelForSequenceClassification.from_pretrained(BASE,revision=revision,num_labels=n,trust_remote_code=False,attn_implementation="sdpa",use_safetensors=True).cuda()
    def collate(rows):return {k:v.cuda(non_blocking=True) for k,v in pad(rows).items()}
    def host_batches(rows,s):
        a=np.random.default_rng(s).permutation(len(rows))
        return [([rows[i] for i in a[j:j+BATCH]],False) for j in range(0,len(a),BATCH)]
    def clean():gc.collect();torch.cuda.empty_cache()
    def supcon(z,y):
        z=F.normalize(z.float(),dim=-1)
        sim=z@z.T/.1
        diag=torch.eye(len(y),device=z.device,dtype=torch.bool)
        pos=(y[:,None]==y[None,:])&~diag
        assert pos.sum(1).eq(1).all()
        lp=sim-torch.logsumexp(sim.masked_fill(diag,float("-inf")),dim=1,keepdim=True)
        return -(lp.masked_fill(~pos,0).sum(1)/pos.sum(1)).mean()
    # Exact fixed total steps (same batches in C1 and C2; all 15 host fits).
    total=2*len(ext_batches)*EXT_EPOCHS+3*sum(math.ceil(len(tr)/BATCH)*HOST_EPOCHS for tr,_ in folds)
    log("PLAN",{"revision":revision,"base":BASE,"total_steps":total,"total_exposures":108048,"maxlen":MAXLEN,"cap":CAP,"pretrain_epochs":EXT_EPOCHS,"host_epochs":HOST_EPOCHS,"batch":BATCH,"C2_lambda":.2})
    done=0
    def train(m,epoch_batches,tag,aux=False):
        nonlocal done
        m.train();optim=torch.optim.AdamW(m.parameters(),lr=2e-5,weight_decay=.01)
        steps=sum(map(len,epoch_batches));sched=get_linear_schedule_with_warmup(optim,max(1,int(.06*steps)),steps)
        scaler=torch.amp.GradScaler("cuda")
        exposures=updates=skips=positives=0;t0=time.monotonic()
        for ep,batches in enumerate(epoch_batches):
            for rows,good in batches:
                b=collate(rows);optim.zero_grad(set_to_none=True)
                with torch.autocast("cuda",dtype=torch.float16):
                    o=m(**b,output_hidden_states=tag.startswith("pretrain"))
                    loss=o.loss
                if aux and good:
                    loss=loss+.2*supcon(o.hidden_states[-1][:,0],b["labels"])
                    positives+=len(rows)
                assert torch.isfinite(loss).item()
                scaler.scale(loss).backward();scaler.unscale_(optim)
                torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
                old=scaler.get_scale();scaler.step(optim);scaler.update()
                if scaler.get_scale()<old:skips+=1
                else:updates+=1;sched.step()
                exposures+=len(rows);done+=1
                if done==40:
                    elapsed=time.monotonic()-t0
                    projected=elapsed/40*(total-40)
                    log("BUDGET",{"40_steps_seconds":elapsed,"projected_remaining":projected,"elapsed":time.monotonic()-start})
                    assert projected*1.20+(time.monotonic()-start)<CAP,"FULL_EXPOSURE_BUDGET_INFEASIBLE"
                assert time.monotonic()-start<CAP,"FULL_EXPOSURE_TIME_CAP"
            log("EPOCH",{"arm":tag,"epoch":ep+1,"exposures":exposures,"updates":updates,"skips":skips})
        assert updates+skips==steps and skips<=max(3,int(.02*steps))
        return {"exposures":exposures,"updates":updates,"skips":skips,"contrastive_rows":positives,"seconds":time.monotonic()-t0}
    def predict(m,rows):
        m.eval();out=[]
        with torch.inference_mode():
            for j in range(0,len(rows),BATCH):
                b=collate(rows[j:j+BATCH]);b.pop("labels")
                with torch.autocast("cuda",dtype=torch.float16):z=m(**b).logits
                assert torch.isfinite(z).all()
                out.extend(z.argmax(-1).cpu().tolist())
        return np.asarray(out)
    stage={};weights={}
    for arm in ("C1","C2"):
        m=fresh(4);seed(SEED)
        v=train(m,[ext_batches]*EXT_EPOCHS,"pretrain_"+arm,aux=arm=="C2")
        assert v["exposures"]==21636
        pp=predict(m,ext_val);v["raid_validation_BA"]=float((pp==np.tile(np.arange(4),len(val))).mean())
        stage[arm]=v;log("STAGE1",{"arm":arm,**v})
        weights[arm]={k:v.detach().cpu().clone() for k,v in m.base_model.state_dict().items()}
        del m;clean()
    pred={a:np.full(len(t),-1,dtype=int) for a in ("C0","C1","C2")};stats=[]
    for f,(tr,va) in enumerate(folds):
        rows=[host[i] for i in tr]
        schedule=[host_batches(rows,SEED+f*10+ep) for ep in range(HOST_EPOCHS)]
        for arm in pred:
            m=fresh(18)
            if arm!="C0":m.base_model.load_state_dict(weights[arm],strict=True)
            seed(SEED+f)
            v=train(m,schedule,arm+"_fold"+str(f))
            assert v["exposures"]==HOST_EPOCHS*len(tr)
            pred[arm][va]=predict(m,[host[i] for i in va])
            stats.append({"arm":arm,"fold":f,**v})
            del m;clean()
        log("FOLD",{"fold":f,"validation":len(va)})
    assert done==total and all((a>=0).all() for a in pred.values())
    assert sum(v["exposures"] for v in stage.values())+sum(v["exposures"] for v in stats)==108048
    y=np.array([mapping[v] for v in t.model]);ok={a:p==y for a,p in pred.items()}
    recall={a:[float(v[y==i].mean()) for i in range(18)] for a,v in ok.items()}
    ba={a:float(np.mean(v)) for a,v in recall.items()}
    gs=sorted(t.prompt_id.unique());g=t.prompt_id.to_numpy()
    N=np.array([[((g==v)&(y==i)).sum() for i in range(18)] for v in gs])
    ix=np.random.default_rng(SEED).integers(0,len(gs),(10000,len(gs)));ns=N[ix].sum(1);assert (ns>0).all()
    def delta(a,b):
        d=ok[a].astype(int)-ok[b].astype(int)
        D=np.array([[d[(g==v)&(y==i)].sum() for i in range(18)] for v in gs])
        ci=np.quantile((D[ix].sum(1)/ns).mean(1),[.025,.975])
        return {"delta":ba[a]-ba[b],"CI95":ci.tolist(),"rescues":int((d>0).sum()),"regressions":int((d<0).sum())}
    ds={"C1-C0":delta("C1","C0"),"C2-C0":delta("C2","C0"),"C2-C1":delta("C2","C1")}
    passes={a:ba[a]>=.50 and ds[a+"-C0"]["delta"]>=.08 and ds[a+"-C0"]["CI95"][0]>0 for a in ("C1","C2")}
    out={"status":"COMPLETE","BA":ba,"recall":recall,"labels":labels,"contrasts":ds,"stage1":stage,"stage2":stats,"competitive_transfer_gate":passes,"identity_objective_gate":bool(passes["C2"] and ds["C2-C1"]["delta"]>=.03 and ds["C2-C1"]["CI95"][0]>0),"revision":revision,"fold_fingerprint":FP,"exposures":108048,"runtime":time.monotonic()-start,"peak_vram_bytes":torch.cuda.max_memory_allocated(),"scope":"spent official DEV; RAID wiki-only generated texts, old models and template confounding; C0 vs transfer extra updates confounded; matched C1/C2","submission":False,"promotion":False}
    (root/"xgen_aggregate.json").write_text(json.dumps(out,sort_keys=True));log("RESULT",out)
if __name__=="__main__":main(Path(sys.argv[1]))

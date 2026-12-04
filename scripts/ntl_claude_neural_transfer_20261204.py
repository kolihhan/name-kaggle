"""Prospective five-class neural source transfer DEV. No predictions or data exported."""
import gc, hashlib, json, math, os, random, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

BASE = "answerdotai/ModernBERT-base"
LABELS = sorted(["claude-fable-5","claude-opus-4-6","claude-opus-4-8","claude-opus-5","claude-sonnet-5"])
PINS = {"train.csv":"40a22ce8d88c5f46feb4637a099db815bef5f713ffe53e89dbe1b7b21de77707","claude_paragraphs.csv":"9a68dc362a2fdcbe9bf331b4873be07f75a53a62669d62d2c3ad898163b5d1ad","prompts.csv":"241b424c88aa6a6413eccb0c1935bb441363b18588119822cc2129e640224445"}
SEED=20261204
BATCH=16
MAXLEN=384
EXT_EPOCHS=2
HOST_EPOCHS=3
CAP_SECONDS=7200

def log(k,v):
    print("NTL_NEURAL_"+k+"="+json.dumps(v,sort_keys=True),flush=True)

def digest(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def prepare(root):
    for k,v in PINS.items():assert digest(root/k)==v,k
    t=pd.read_csv(root/"train.csv",dtype=str,keep_default_na=False)
    e=pd.read_csv(root/"claude_paragraphs.csv",dtype=str,keep_default_na=False)
    p=pd.read_csv(root/"prompts.csv",dtype=str,keep_default_na=False)
    assert len(t)==2699 and len(e)==16452 and len(p)==2991
    norm=lambda s:" ".join(str(s).split()).casefold()
    old=p.prompt_id.str.fullmatch(r"train-p[0-9]+",case=False)
    assert old.sum()==150 and p.prompt_id.is_unique
    new=set(p.loc[~old,"prompt_id"]);assert len(new)==2841
    assert set(e.prompt_id)<=set(p.prompt_id)
    seen=set(t.text.map(norm))
    e=e[e.model.isin(LABELS)&e.competition_style.str.casefold().isin(["true","1","yes"])&e.prompt_id.isin(new)].copy()
    e["norm"]=e.text.map(norm)
    e=e[e.norm.ne("")&~e.norm.isin(seen)]
    c=e.groupby("norm").model.nunique()
    e=e[~e.norm.isin(set(c[c>1].index))].drop_duplicates("norm").reset_index(drop=True)
    assert len(e)==14060 and e.prompt_id.nunique()==2841
    t=t[t.model.isin(LABELS)].reset_index(drop=True)
    assert len(t)==749 and t.prompt_id.nunique()==150
    folds=list(GroupKFold(5).split(t,t.model,t.prompt_id))
    assert [len(v) for _,v in folds]==[150,150,150,150,149]
    assert all(not set(t.prompt_id.iloc[tr])&set(t.prompt_id.iloc[va]) for tr,va in folds)
    log("DATA",{"external_rows":len(e),"official_rows":len(t),"fold_sizes":[len(v) for _,v in folds],"served_identity_verified":False})
    return e,t,folds

def main(root):
    e,t,folds=prepare(root)
    if "--preflight" in sys.argv:return
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer,AutoModelForSequenceClassification,DataCollatorWithPadding,get_linear_schedule_with_warmup
    from huggingface_hub import HfApi
    assert torch.cuda.is_available() and "T4" in torch.cuda.get_device_name(0)
    torch.set_num_threads(2)
    start=time.monotonic()
    revision=HfApi().model_info(BASE).sha
    tok=AutoTokenizer.from_pretrained(BASE,revision=revision,trust_remote_code=False)
    pad=DataCollatorWithPadding(tok,pad_to_multiple_of=8)
    idx={l:i for i,l in enumerate(LABELS)}
    def tokenize(f):
        x=tok(f.text.tolist(),truncation=True,max_length=MAXLEN)
        return [{"input_ids":i,"attention_mask":a,"labels":idx[y]} for i,a,y in zip(x["input_ids"],x["attention_mask"],f.model)]
    ext,host=tokenize(e),tokenize(t)
    def seed(s):
        random.seed(s);np.random.seed(s);torch.manual_seed(s);torch.cuda.manual_seed_all(s)
    def new_model():
        seed(SEED)
        return AutoModelForSequenceClassification.from_pretrained(BASE,revision=revision,num_labels=5,trust_remote_code=False,attn_implementation="sdpa").cuda()
    def collate(batch):return {k:v.cuda(non_blocking=True) for k,v in pad(batch).items()}
    def loader(data,shuffle,s):
        return DataLoader(data,batch_size=BATCH,shuffle=shuffle,collate_fn=collate,generator=torch.Generator().manual_seed(s))
    def clean():
        gc.collect();torch.cuda.empty_cache()
    total_steps=math.ceil(len(ext)/BATCH)*EXT_EPOCHS+sum(math.ceil(len(tr)/BATCH)*HOST_EPOCHS*2 for tr,_ in folds)
    progress=0
    log("PLAN",{"base":BASE,"revision":revision,"gpu":torch.cuda.get_device_name(0),"epochs":[EXT_EPOCHS,HOST_EPOCHS],"total_updates":total_steps,"batch":BATCH,"maxlen":MAXLEN,"cap_seconds":CAP_SECONDS})
    def train(model,data,epochs,lr,tag,s):
        nonlocal progress
        seed(s)
        model.train()
        optim=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.01)
        gen=loader(data,True,s)
        steps=len(gen)*epochs
        sched=get_linear_schedule_with_warmup(optim,max(1,int(.06*steps)),steps)
        scaler=torch.amp.GradScaler("cuda")
        n=0;updates=0;skips=0
        t0=time.monotonic()
        for epoch in range(epochs):
            for b in gen:
                optim.zero_grad(set_to_none=True)
                with torch.autocast("cuda",dtype=torch.float16):
                    loss=model(**b).loss
                assert torch.isfinite(loss).item(),"NONFINITE_LOSS"
                scaler.scale(loss).backward()
                scaler.unscale_(optim)
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                before=scaler.get_scale()
                scaler.step(optim);scaler.update()
                if scaler.get_scale()<before:skips+=1
                else:updates+=1;sched.step()
                n+=len(b["labels"]);progress+=1
                if tag=="external_stage1" and progress==40:
                    elapsed=time.monotonic()-t0
                    projected=elapsed/40*(total_steps-40)
                    log("BUDGET",{"measured_40_steps_seconds":elapsed,"projected_remaining_seconds":projected,"elapsed_total":time.monotonic()-start})
                    assert projected*1.20+(time.monotonic()-start)<CAP_SECONDS,"FULL_EXPOSURE_BUDGET_INFEASIBLE"
                assert time.monotonic()-start<CAP_SECONDS,"FULL_EXPOSURE_TIME_CAP"
            log("EPOCH",{"arm":tag,"epoch":epoch+1,"seen":n,"updates":updates,"skipped":skips})
        assert n==len(data)*epochs and updates+skips==steps and skips<=max(3,int(.02*steps))
        return {"exposures":n,"updates":updates,"skipped":skips,"seconds":time.monotonic()-t0}
    def predict(model,rows):
        model.eval();out=[]
        with torch.inference_mode():
            for b in loader(rows,False,SEED):
                b.pop("labels")
                with torch.autocast("cuda",dtype=torch.float16):logits=model(**b).logits
                assert torch.isfinite(logits).all()
                out.extend(logits.argmax(-1).cpu().tolist())
        return out
    stage=new_model()
    stage_info=train(stage,ext,EXT_EPOCHS,2e-5,"external_stage1",SEED)
    # Ephemeral in-memory CPU checkpoint; no upload of weights.
    weights={k:v.detach().cpu().clone() for k,v in stage.state_dict().items()}
    external=np.array(predict(stage,host));del stage;clean()
    pred={k:np.full(len(host),-1,dtype=int) for k in ["official","combined"]}
    info=[]
    for f,(tr,va) in enumerate(folds):
        for arm in pred:
            m=new_model()
            if arm=="combined":m.load_state_dict(weights,strict=True)
            stat=train(m,[host[i] for i in tr],HOST_EPOCHS,2e-5,f"{arm}_fold{f}",SEED+f)
            pred[arm][va]=predict(m,[host[i] for i in va])
            info.append({"fold":f,"arm":arm,**stat})
            del m;clean()
        log("FOLD",{"fold":f,"validation_rows":len(va)})
    assert all((v>=0).all() for v in pred.values())
    pred["external"]=external
    truth=np.array([idx[y] for y in t.model]);ok={k:v==truth for k,v in pred.items()}
    recall={k:[float(v[truth==i].mean()) for i in range(5)] for k,v in ok.items()}
    ba={k:float(np.mean(v)) for k,v in recall.items()}
    d=ok["combined"].astype(float)-ok["official"].astype(float)
    groups=sorted(t.prompt_id.unique())
    N=np.array([[((t.prompt_id.to_numpy()==g)&(truth==i)).sum() for i in range(5)] for g in groups])
    D=np.array([[d[(t.prompt_id.to_numpy()==g)&(truth==i)].sum() for i in range(5)] for g in groups])
    assert N.sum()==749
    delta=float((D.sum(0)/N.sum(0)).mean());assert np.isclose(delta,ba["combined"]-ba["official"])
    out={"status":"POINT_ESTIMATES_COMPLETE","scope":"five-class spent official DEV; external publisher labels unverified","BA":ba,"recall":recall,"labels":LABELS,"delta":delta,"rescues":int((d>0).sum()),"regressions":int((d<0).sum()),"stage1":stage_info,"stage2":info,"revision":revision,"runtime_seconds":time.monotonic()-start,"peak_vram_bytes":torch.cuda.max_memory_allocated(),"official_submission":False,"promotion":False}
    path=root/"neural_aggregate.json"
    def save():
        temp=path.with_suffix(".tmp");temp.write_text(json.dumps(out,sort_keys=True));temp.replace(path);log("RESULT",out)
    save()
    indices=np.random.default_rng(SEED).integers(0,len(groups),(10000,len(groups)))
    ci=np.quantile((D[indices].sum(1)/N[indices].sum(1)).mean(1),[.025,.975])
    out.update(status="COMPLETE",CI95_cluster=ci.tolist(),advance=bool(delta>=.08 and ci[0]>0))
    save()

if __name__=="__main__":main(Path(sys.argv[1]))

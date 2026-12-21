"""NTL40: private official-TRAIN-only Qwen3 tag objective budget preflight.

Run only in an authorized isolated private environment with a pinned local
Qwen3-4B-Base snapshot and free GPU. Never emit examples, IDs, labels or
predictions; no upload, download, save, submission or external data access.
"""
import argparse, hashlib, json, math, os, random, time
from pathlib import Path

MODEL_REVISION = "906bfd4b4dc7f14ee4320094d8b41684abff8539"
TRAIN_SHA = "40a22ce8d88c5f46feb4637a099db815bef5f713ffe53e89dbe1b7b21de77707"
FOLD_SHA = "bf6f47bfaeebdf817a1f7972b54deabbe5e54fb087c77753b6361970d0c9ee0d"
SEED = 20261031
MAX_LEN = 512
BATCH = 4
EPOCHS = 3
ALPHAS = (0., 1.)
WARMUP = 3
MEASURE = 10

def serialise(tok, text):
    # Preserve task suffix even when a long answer is truncated; keep only
    # response text, never prompt_id, label or metadata as model input.
    suffix = tok("\nSource:", add_special_tokens=False).input_ids
    body = tok(text, add_special_tokens=False).input_ids
    return body[: MAX_LEN - len(suffix)] + suffix

def tags(tok):
    prefix = tok("\nSource:", add_special_tokens=False).input_ids
    out = []
    for char in "ABCDEFGHIJKLMNOPQR":
        one = tok(" "+char, add_special_tokens=False).input_ids
        both = tok("\nSource: "+char, add_special_tokens=False).input_ids
        if len(one) != 1 or both != prefix + one:
            raise ValueError("invalid source tag boundary")
        out.append(one[0])
    if len(set(out)) != 18:
        raise ValueError("nonunique tags")
    return out

def paired_batches(indices, length, seed):
    # Same fixed ordered batches for both objectives; grouping nearby lengths
    # within shuffled windows avoids excessive padding without changing rows.
    order = list(indices)
    random.Random(seed).shuffle(order)
    result = []
    for off in range(0, len(order), BATCH*32):
        chunk = sorted(order[off:off+BATCH*32], key=lambda i: length[i])
        result.extend(chunk[j:j+BATCH] for j in range(0, len(chunk), BATCH))
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--model-snapshot", type=Path, required=True)
    p.add_argument("--daily-free-min", type=float, required=True)
    args=p.parse_args()
    if os.environ.get("KAGGLE_IS_COMPETITION_RERUN"):
        raise SystemExit("private-only")
    if not args.model_snapshot.is_dir() or args.model_snapshot.name != MODEL_REVISION:
        raise SystemExit("require immutable local snapshot revision directory")
    if not math.isfinite(args.daily_free_min) or args.daily_free_min <= 0:
        raise SystemExit("confirmed free quota required")
    if hashlib.sha256(args.train.read_bytes()).hexdigest() != TRAIN_SHA:
        raise SystemExit("official train hash mismatch")
    import numpy as np
    import pandas as pd
    import torch
    from sklearn.model_selection import GroupKFold
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from torch.nn import functional as F
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    assert torch.cuda.get_device_properties(0).total_memory >= 14*1024**3
    data=pd.read_csv(args.train).sort_values("id").reset_index(drop=True)
    assert len(data)==2699 and data.id.nunique()==2699 and data.prompt_id.nunique()==150 and data.model.nunique()==18
    assert not data[["text","prompt_id","model","id"]].isna().any().any()
    folds=list(GroupKFold(5).split(data,y=data.model,groups=data.prompt_id))
    data["fold_id"]=-1
    for fold,(tr,va) in enumerate(folds):
        assert set(data.prompt_id.iloc[tr]).isdisjoint(data.prompt_id.iloc[va])
        data.loc[va,"fold_id"]=fold
    fingerprint=hashlib.sha256("\n".join(f"{r.id},{r.prompt_id},{r.model},{int(r.fold_id)}" for r in data.itertuples(index=False)).encode()).hexdigest()
    assert fingerprint==FOLD_SHA, "fold fingerprint mismatch"
    tok=AutoTokenizer.from_pretrained(args.model_snapshot,local_files_only=True,trust_remote_code=False)
    tag_ids=tags(tok)
    labels={s:i for i,s in enumerate(sorted(data.model.astype(str).unique()))}
    y=[labels[s] for s in data.model.astype(str)]
    xs=[serialise(tok,s) for s in data.text.astype(str)]
    lengths=[len(x) for x in xs]
    plans=[paired_batches(tr,lengths,SEED+fold+epoch*100) for fold,(tr,_) in enumerate(folds) for epoch in range(EPOCHS)]
    train_exposures=2*sum(len(b) for plan in plans for b in plan)
    total_steps=2*sum(len(plan) for plan in plans)
    padded=2*sum(max(lengths[i] for i in b)*len(b) for plan in plans for b in plan)
    fixed=MAX_LEN*train_exposures
    assert train_exposures==64776
    print(json.dumps({"folds":5,"train_rows":2699,"prompt_groups":150,"classes":18,"train_exposures":train_exposures,"optimizer_steps":total_steps,"fixed_padding_tokens":fixed,"bucket_padding_tokens":padded,"padded_token_ratio":padded/fixed,"source_sha256_verified":True,"fold_sha256_verified":True},allow_nan=False),flush=True)
    # Benchmark both objectives with same actual fold-0 batches and same
    # fresh seeded adapter; do not train/evaluate a weak partial candidate.
    plan=plans[0][:WARMUP+MEASURE]
    assert len(plan)==WARMUP+MEASURE
    def load_model():
        torch.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)
        m=AutoModelForCausalLM.from_pretrained(args.model_snapshot,local_files_only=True,trust_remote_code=False,device_map={"":0},quantization_config=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.float16),torch_dtype=torch.float16)
        assert m.config.vocab_size==151936 and m.config.hidden_size==2560
        m.config.use_cache=False
        m=prepare_model_for_kbit_training(m,use_gradient_checkpointing=True)
        return get_peft_model(m,LoraConfig(r=16,lora_alpha=32,lora_dropout=0.,target_modules="all-linear",task_type="CAUSAL_LM")).train()
    results=[]
    for alpha in ALPHAS:
        start=time.perf_counter()
        m=load_model()
        optim=torch.optim.AdamW((p for p in m.parameters() if p.requires_grad),lr=2e-4)
        tids=torch.tensor(tag_ids,device="cuda")
        scaler=torch.amp.GradScaler("cuda")
        wall=[]; steps=0
        torch.cuda.reset_peak_memory_stats()
        for k,b in enumerate(plan):
            n=max(lengths[i] for i in b)
            pad=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
            inp=torch.tensor([[pad]*(n-lengths[i])+xs[i] for i in b],device="cuda")
            am=torch.tensor([[0]*(n-lengths[i])+[1]*lengths[i] for i in b],device="cuda")
            pos=(am.cumsum(-1)-1).clamp_min(0)
            target=torch.tensor([y[i] for i in b],device="cuda")
            torch.cuda.synchronize()
            t=time.perf_counter()
            optim.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.float16):
                z=m(input_ids=inp,attention_mask=am,position_ids=pos,logits_to_keep=1,use_cache=False).logits[:,-1,:].float()
                loss=F.cross_entropy(z,tids[target])+alpha*F.cross_entropy(z[:,tids],target)
            assert torch.isfinite(loss)
            scaler.scale(loss).backward()
            scaler.unscale_(optim)
            grad=torch.nn.utils.clip_grad_norm_([p for p in m.parameters() if p.requires_grad],1.)
            assert torch.isfinite(grad), "nonfinite gradient"
            scaler.step(optim); scaler.update()
            torch.cuda.synchronize()
            if k>=WARMUP:
                wall.append(time.perf_counter()-t); steps+=len(b)
            if time.perf_counter()-start > min(args.daily_free_min*60/4, 600):
                raise SystemExit("preflight arm runtime cap")
        results.append({"alpha":alpha,"seconds_per_exposure":sum(wall)/steps,"measured_exposures":steps,"peak_allocated_bytes":torch.cuda.max_memory_allocated(),"elapsed_sec":time.perf_counter()-start})
        del m,optim,scaler,z,loss,inp,am,pos,target,tids
        torch.cuda.empty_cache()
    # 20% headroom and 5-fold paired exposure only; full validation time
    # remains an additional required allocation, not inferred from this probe.
    projected=sum(r["seconds_per_exposure"] for r in results)*train_exposures/2/60
    print(json.dumps({"arms":results,"paired_train_projected_minutes":projected,"fits_80pct_of_day":projected<=args.daily_free_min*.8,"validation_and_setup_not_included":True,"no_predictions_or_scores":True},allow_nan=False),flush=True)

if __name__=="__main__":
    main()

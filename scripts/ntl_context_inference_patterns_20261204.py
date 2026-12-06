"""Independent adaptation of Profiler (Guo et al., EMNLP 2025).
Paper https://aclanthology.org/2025.emnlp-main.1265/
Reference CC BY 4.0 https://github.com/MarkGHX/Profiler
Full18 official TRAIN DEV, no external target-label data, no donor weights.
"""
import gc,hashlib,json,math,os,sys,time
from pathlib import Path
import numpy as np
import pandas as pd
from train_modernbert_cv import build_folds,fold_fingerprint,EXPECTED_FOLD_FINGERPRINT,EXPECTED_TRAIN_SHA256
MODELS=["mistralai/Mistral-7B-Instruct-v0.2","Qwen/Qwen3-4B"]
W=6
SEED=20261204
CAP=6300

def log(k,v):print("NTL_CONTEXT_"+k+"="+json.dumps(v,sort_keys=True),flush=True)
def prepare(root):
    p=root/"train.csv"
    with p.open("rb") as f:assert hashlib.file_digest(f,"sha256").hexdigest()==EXPECTED_TRAIN_SHA256
    t=build_folds(pd.read_csv(p))
    assert len(t)==2699 and t.model.nunique()==18 and t.prompt_id.nunique()==150
    assert fold_fingerprint(t)==EXPECTED_FOLD_FINGERPRINT
    return t
def stats(x):
    return [float(np.mean(x)),float(np.max(x)),float(np.min(x)),float(np.std(x)),float(np.median(x))]
def features(loss):
    # Same positions for next-token control and all adjacent-token signals.
    if loss.shape[0]==0:return np.zeros(75,dtype=np.float32)
    assert loss.ndim==2 and loss.shape[1]==6 and np.isfinite(loss).all()
    grad=np.gradient(loss,axis=0) if len(loss)>1 else np.zeros_like(loss)
    f=[]
    for j in range(6):f+=stats(loss[:,j])+stats(grad[:,j])
    p=np.maximum(loss.astype(np.float64),1e-9);p/=p.sum(0)
    for j in range(6):
        for k in range(j+1,6):
            f.append(float(np.sum((p[:,j]-p[:,k])*(np.log(p[:,j])-np.log(p[:,k])))))
    return np.asarray(f,dtype=np.float32)

def main(root):
    t=prepare(root)
    if "--preflight" in sys.argv:
        # Check analytic KL identity, offsets and dimensions before accelerator.
        a=np.arange(1,61,dtype=float).reshape(10,6)
        b=features(a);assert b.shape==(75,) and np.isfinite(b).all()
        assert np.allclose(features(np.ones((4,6)))[60:],0)
        assert features(np.empty((0,6))).shape==(75,)
        log("PREFLIGHT",{"rows":len(t),"fold_fingerprint":EXPECTED_FOLD_FINGERPRINT})
        return
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer,BitsAndBytesConfig
    from huggingface_hub import HfApi
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import StandardScaler,Normalizer
    from sklearn.pipeline import FeatureUnion
    from sklearn.svm import LinearSVC
    from scipy.sparse import hstack,csr_matrix
    assert torch.cuda.is_available() and "T4" in torch.cuda.get_device_name()
    torch.set_num_threads(2)
    start=time.monotonic()
    blocks=[];runs=[]
    for model_id in MODELS:
        rev=HfApi().model_info(model_id).sha
        tok=AutoTokenizer.from_pretrained(model_id,revision=rev,trust_remote_code=False)
        config=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",bnb_4bit_compute_dtype=torch.float16)
        model=AutoModelForCausalLM.from_pretrained(model_id,revision=rev,trust_remote_code=False,quantization_config=config,device_map={"":0},torch_dtype=torch.float16,attn_implementation="sdpa").eval()
        prefix=tok.encode("Complete the following text: ",add_special_tokens=False)
        pad=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        out=[None]*len(t);items=[];short=0;clipped=0;tokens=0
        for i,text in enumerate(t.text.astype(str)):
            ids=tok.encode(text[:4000],add_special_tokens=False,verbose=False)
            clipped+=int(len(ids)>512 or len(text)>4000)
            ids=ids[:512]
            if len(ids)<6:
                out[i]=features(np.empty((0,6)));short+=1;continue
            items.append((i,prefix+ids,len(prefix),len(ids)));tokens+=len(ids)
        items.sort(key=lambda x:len(x[1]))
        t0=time.monotonic()
        with torch.inference_mode():
            for j in range(0,len(items),4):
                batch=items[j:j+4];n=max(len(x[1]) for x in batch)
                x=torch.full((len(batch),n),pad,dtype=torch.long,device="cuda")
                mask=torch.zeros_like(x)
                for k,(_,ids,_,_) in enumerate(batch):
                    x[k,:len(ids)]=torch.tensor(ids,device="cuda");mask[k,:len(ids)]=1
                z=model(input_ids=x,attention_mask=mask,use_cache=False).logits
                for k,(i,ids,p,l) in enumerate(batch):
                    # offsets [-2,-1,0,+1,+2,+3] at a single predictive position.
                    # +1 is true next token, previous positions are not future leakage.
                    centers=torch.arange(p+2,p+l-3,device="cuda")
                    parts=[]
                    for c in centers.split(32):
                        if not len(c):continue
                        zz=z[k,c].float()
                        y=x[k,c[:,None]+torch.arange(-2,4,device="cuda")[None,:]]
                        loss=torch.logsumexp(zz,dim=-1)[:,None]-zz.gather(1,y)
                        parts.append(loss.cpu().numpy())
                    out[i]=features(np.concatenate(parts,axis=0) if parts else np.empty((0,6)))
                del z,x,mask
                if j==36:
                    dt=time.monotonic()-t0
                    estimate=dt/40*(len(items)-40)*(2 if not blocks else 1)
                    log("BUDGET",{"model":model_id,"40_rows_seconds":dt,"projected_remaining_seconds":estimate})
                    assert time.monotonic()-start+estimate*1.3<CAP,"FULL_DATA_INFEASIBLE"
                if j%400==0:log("PROGRESS",{"model":model_id,"rows":min(j+4,len(items)),"total":len(items)})
                assert time.monotonic()-start<CAP,"TIME_CAP"
        a=np.stack(out);assert a.shape==(2699,75) and np.isfinite(a).all()
        blocks.append(a);runs.append({"model":model_id,"revision":rev,"rows":len(t),"short":short,"clipped":clipped,"scored_tokens":tokens,"seconds":time.monotonic()-t0})
        log("INFERENCE_COMPLETE",runs[-1])
        del model,tok;gc.collect();torch.cuda.empty_cache()
    f=np.concatenate(blocks,axis=1)
    # Each 75d block has six 10-stat columns; next token offset +1 is column3.
    cols=[75*b+j for b in range(len(blocks)) for j in range(30,40)]
    nx=f[:,cols]
    labels=sorted(t.model.unique());y=np.array([labels.index(l) for l in t.model])
    pred={k:np.full(len(t),-1,dtype=int) for k in ["next_rf","context_rf","lexical","joint"]}
    for fold in range(5):
        tr=np.flatnonzero(t.fold_id.to_numpy()!=fold);va=np.flatnonzero(t.fold_id.to_numpy()==fold)
        for name,arr in [("next_rf",nx),("context_rf",f)]:
            est=RandomForestClassifier(n_estimators=500,min_samples_leaf=2,class_weight="balanced",random_state=SEED,n_jobs=2)
            est.fit(arr[tr],y[tr]);pred[name][va]=est.predict(arr[va])
        v=FeatureUnion([("char",TfidfVectorizer(analyzer="char",ngram_range=(3,5),min_df=3,max_features=100000,sublinear_tf=True)),("word",TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=50000,sublinear_tf=True))])
        xt=v.fit_transform(t.text.iloc[tr]);xv=v.transform(t.text.iloc[va])
        sc=StandardScaler().fit(f[tr]);norm=Normalizer()
        zt=csr_matrix(norm.transform(sc.transform(f[tr])));zv=csr_matrix(norm.transform(sc.transform(f[va])))
        for name,A,B in [("lexical",xt,xv),("joint",hstack([xt,zt]).tocsr(),hstack([xv,zv]).tocsr())]:
            est=LinearSVC(C=1.,class_weight="balanced",dual="auto",random_state=SEED)
            est.fit(A,y[tr]);pred[name][va]=est.predict(B)
        log("FOLD",{"fold":fold,"validation_rows":len(va)})
    assert all((p>=0).all() for p in pred.values())
    ok={k:p==y for k,p in pred.items()}
    recall={k:[float(a[y==i].mean()) for i in range(18)] for k,a in ok.items()}
    ba={k:float(np.mean(v)) for k,v in recall.items()}
    groups=t.prompt_id.to_numpy();g=np.unique(groups)
    N=np.array([[((groups==j)&(y==i)).sum() for i in range(18)] for j in g])
    indices=np.random.default_rng(SEED).integers(0,len(g),(10000,len(g)))
    ns=N[indices].sum(1);assert (ns>0).all()
    def paired(a,b):
        d=ok[a].astype(float)-ok[b].astype(float)
        D=np.array([[d[(groups==j)&(y==i)].sum() for i in range(18)] for j in g])
        boot=(D[indices].sum(1)/ns).mean(1)
        return {"delta":ba[a]-ba[b],"CI95":np.quantile(boot,[.025,.975]).tolist(),"rescues":int((d>0).sum()),"regressions":int((d<0).sum())}
    a=paired("context_rf","next_rf");b=paired("joint","lexical")
    out={"status":"COMPLETE","BA":ba,"recall":recall,"labels":labels,"context_vs_next":a,"joint_vs_lexical":b,"advance":bool(ba["joint"]>=.50 and b["delta"]>=.04 and b["CI95"][0]>0 and a["CI95"][0]>0),"inference":runs,"official_rows":len(t),"fold_fingerprint":EXPECTED_FOLD_FINGERPRINT,"runtime_seconds":time.monotonic()-start,"peak_vram_bytes":torch.cuda.max_memory_allocated(),"external_target_data":0,"official_submission":False,"promotion":False,"scope":"spent full18 official DEV; independent Profiler-inspired implementation, not published exact reproduction"}
    p=root/"context_aggregate.json";p.write_text(json.dumps(out,sort_keys=True));log("RESULT",out)
if __name__=="__main__":main(Path(sys.argv[1]))

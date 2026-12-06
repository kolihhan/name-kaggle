"""Frozen-proxy sequential likelihood fingerprint pilot; NO fitted classifier.
TRACE-inspired rank transitions, not a reproduction of TRACE.
Reference banks: 12 deterministic official TRAIN texts per class.
Test: spent 252 publisher texts, 18 classes, 14 matched prompt blocks.
Controls: same token ranks as unordered categorical histogram.
No training/weight tuning, no official submission, no independent claim.
"""
import hashlib,json,time,argparse
from pathlib import Path
import numpy as np
import pandas as pd
from ntl_fable_preservation252_runtime_20261124 import TOPICS,PANEL_SHA,OFFICIAL_SHA

MODEL='distilbert/distilgpt2'
REV='f241065e938b44ac52db2c5de82c8bd2fafc76d0'
BINS=np.array([1,4,16,64,256,1024])
K=7
SEED='rank-transition-pilot-20261201-v1'

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def load(official,publisher):
    assert sha(official)==OFFICIAL_SHA and sha(publisher)==PANEL_SHA
    tr=pd.read_csv(official)
    labels=sorted(tr.model.unique())
    assert len(tr)==2699 and len(labels)==18
    # Equal reference counts per label; deterministic stratification by length
    # rank within label, four examples from each of three length terciles.
    bank=[]
    for label in labels:
        rows=tr.loc[tr.model==label,['model','text']].dropna().copy()
        rows['len']=rows.text.str.len()
        rows['key']=rows.text.map(lambda t:hashlib.sha256((SEED+'|'+t).encode()).hexdigest())
        rows=rows.sort_values(['len','key'])
        for chunk in np.array_split(np.arange(len(rows)),3):
            bank.append(rows.iloc[chunk].sort_values('key').head(4))
    ref=pd.concat(bank,ignore_index=True)
    src=pd.read_csv(publisher)
    test=pd.concat([src.loc[(src.version==v)&(src.topic_id==t)].sort_values('model',kind='stable')
                    for v,ts in TOPICS.items() for t in ts],ignore_index=True)
    assert len(ref)==216 and ref.model.value_counts().eq(12).all()
    assert len(test)==252 and test.model.value_counts().eq(14).all() and set(test.model)==set(labels)
    norm=lambda t:' '.join(str(t).split()).casefold()
    assert not set(ref.text.map(norm))&set(test.text.map(norm))
    return ref,test,labels

def counts(seqs):
    m=np.zeros(K);t=np.zeros((K,K))
    for s in seqs:
        m+=np.bincount(s,minlength=K)
        if len(s)>1:np.add.at(t,(s[:-1],s[1:]),1)
    return m,t

def fingerprint(texts):
    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM
    torch.set_num_threads(4);torch.set_num_interop_threads(1)
    tok=AutoTokenizer.from_pretrained(MODEL,revision=REV,trust_remote_code=False)
    net=AutoModelForCausalLM.from_pretrained(MODEL,revision=REV,use_safetensors=True,trust_remote_code=False).eval()
    # Fixed first/last 96-token spans, no transition across spans.
    # Prefix context 24 where present; never count padded or repeated tokens.
    all_windows=[];out=[[] for _ in texts]
    for i,text in enumerate(texts):
        ids=tok.encode(str(text),add_special_tokens=False,verbose=False)
        starts=[0] if len(ids)<=192 else [0,len(ids)-96]
        for start in starts:
            end=min(start+96 if len(ids)>192 else len(ids),len(ids))
            left=max(0,start-24)
            if end-left>=2:all_windows.append((i,ids[left:end],max(1,start-left)))
    assert all_windows
    start=time.monotonic()
    with torch.inference_mode():
        for j in range(0,len(all_windows),4):
            batch=all_windows[j:j+4];n=max(len(w[1]) for w in batch)
            ids=torch.full((len(batch),n),tok.eos_token_id,dtype=torch.long)
            mask=torch.zeros_like(ids)
            for k,(_,seq,_) in enumerate(batch):
                ids[k,:len(seq)]=torch.tensor(seq);mask[k,:len(seq)]=1
            logits=net(input_ids=ids,attention_mask=mask,use_cache=False).logits
            for k,(owner,seq,begin) in enumerate(batch):
                z=logits[k,begin-1:len(seq)-1]
                actual=ids[k,begin:len(seq)]
                observed=z.gather(1,actual[:,None])
                rank=(z>observed).sum(1).cpu().numpy()+1
                out[owner].append(np.searchsorted(BINS,rank,side='left'))
            if j%80==0:print('RANK_PROGRESS='+json.dumps({'windows':j+len(batch),'total':len(all_windows),'seconds':round(time.monotonic()-start,1)}),flush=True)
    assert all(out)
    return [counts(x) for x in out]

def measure(ref,test,labels,features):
    r=features[:len(ref)];q=features[len(ref):]
    # Fixed empirical reference counts, symmetric Jeffreys smoothing. No fitted
    # coefficients, optimizer, learned classifier, or observed query labels.
    mc=[];tc=[]
    for l in labels:
        idx=np.flatnonzero(ref.model.to_numpy()==l)
        m=sum((r[i][0] for i in idx),np.zeros(K))+.5
        t=sum((r[i][1] for i in idx),np.zeros((K,K)))+.5
        mc.append(np.log(m/m.sum()))
        tc.append(np.log(t/t.sum(1,keepdims=True)))
    mc=np.stack(mc);tc=np.stack(tc)
    m=np.stack([x[0] for x in q]);t=np.stack([x[1] for x in q])
    assert np.all(m.sum(1)>0) and np.all(t.sum((1,2))>0)
    # Evaluate identical windows and tokens, marginal vs conditional order.
    marginal=(m@mc.T)/m.sum(1,keepdims=True)
    conditional=np.einsum('nij,kij->nk',t,tc)/t.sum((1,2))[:,None]
    y=test.model.to_numpy(str);labs=np.asarray(labels)
    a=labs[marginal.argmax(1)]==y;b=labs[conditional.argmax(1)]==y
    _,g=np.unique(test.version.astype(str)+'|'+test.topic_id.astype(str),return_inverse=True)
    assert np.all(np.bincount(g)==18)
    d=np.bincount(g,weights=b.astype(float)-a.astype(float))/18
    rng=np.random.default_rng(20261201)
    ci=np.quantile(d[rng.integers(0,14,size=(2000,14))].mean(1),[.025,.975])
    return {'reference_rows':len(ref),'test_rows':len(test),'classes':len(labels),
            'marginal_BA18':float(a.mean()),'conditional_BA18':float(b.mean()),
            'delta':float(b.mean()-a.mean()),'CI95':ci.tolist(),
            'rescues':int((~a&b).sum()),'regressions':int((a&~b).sum()),
            'conditional_recall':{l:float(b[y==l].mean()) for l in labels},
            'screen_pass':bool(b.mean()-a.mean()>=.02 and ci[0]>0),
            'reference_sha':OFFICIAL_SHA,'panel_sha':PANEL_SHA,'proxy':MODEL,'revision':REV,
            'independent':False,'spent_panel':True,'new_neural_training':False,'official_submission':False,'promotion':False}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('official');p.add_argument('panel');a=p.parse_args()
    ref,test,labels=load(a.official,a.panel)
    # Test labels only enter measure after all features are extracted.
    features=fingerprint(ref.text.tolist()+test.text.tolist())
    print('RANK_TRANSITION_RESULT='+json.dumps(measure(ref,test,labels,features),sort_keys=True),flush=True)

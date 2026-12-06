"""Frozen no-fit, no-GPU conditional compression pairwise diagnostic.

Two hypotheses: residual style contains model-specific information beyond
champion ranking, or shared prompt/topic/format dominates compression savings.
Raw character evidence is a competing control, not a tuning knob.
Official TRAIN references and publisher queries are spent. No promotion.
"""
import hashlib,re,zlib
import numpy as np
import pandas as pd

def style(text):
    # Retain case, word lengths, digits, punctuation, whitespace and Unicode
    # symbols, but remove lexical word identity. No learned vocabulary.
    return ''.join('A' if c.isupper() else 'a' if c.isalpha() else '0' if c.isdigit() else c for c in text)

def encode(text,mode):
    s=style(text) if mode=='style' else text
    return s.encode('utf-8')[:4096]

def compression_length(query,dictionary=None):
    if dictionary is None:
        obj=zlib.compressobj(level=9,wbits=-15)
    else:
        obj=zlib.compressobj(level=9,wbits=-15,zdict=dictionary)
    return len(obj.compress(query)+obj.flush())

def bank_split(prompt):
    return hashlib.sha256(('ntl-ccr-v1|'+str(prompt)).encode()).digest()[0]%2

def run(train,panel,labs,prob,pred):
    labs=np.asarray(labs,dtype=str);pred=np.asarray(pred,dtype=str)
    y=panel.model.to_numpy(str);texts=panel.text.astype(str).tolist()
    assert len(panel)==252 and len(labs)==18 and prob.shape==(252,18)
    assert train.model.nunique()==18 and train.prompt_id.nunique()==150
    assert np.isfinite(prob).all() and set(pred)<=set(labs)
    rank=np.argsort(-prob,axis=1,kind='stable')[:,:2]
    # Only compare a true incumbent score winner to its runner-up; do not
    # overwrite rows whose original decision differs from the score argmax.
    eligible=pred==labs[rank[:,0]]
    b=train.copy()
    b['bank']=b.prompt_id.map(bank_split)
    assert set(b.bank)=={0,1}
    groups=(panel.version.astype(str)+'|'+panel.topic_id.astype(str)).to_numpy(str)
    _,inv=np.unique(groups,return_inverse=True)
    assert len(set(inv))==14 and np.all(np.bincount(inv)==18)
    rng=np.random.default_rng(20261130);boot=rng.integers(0,14,size=(2000,14))
    def metrics(out):
        old=pred==y;new=out==y
        dif=np.bincount(inv,weights=new.astype(float)-old.astype(float))/18
        return {'BA18':float(new.mean()),'delta':float(new.mean()-old.mean()),
                'CI95':np.quantile(dif[boot].mean(1),[.025,.975]).tolist(),
                'changed':int((out!=pred).sum()),'rescues':int((~old&new).sum()),
                'regressions':int((old&~new).sum())}
    out={}
    for mode in ('style','raw'):
        refs={}
        for (label,bank),g in b.groupby(['model','bank']):
            refs[(label,bank)]=[(str(row.prompt_id),len(str(row.text)),encode(str(row.text),mode)) for row in g.itertuples()]
        # All class comparisons use identical reference prompt IDs in a bank.
        result=pred.copy();votes=np.zeros((len(y),2),dtype=int)
        possible=np.zeros(len(y),bool)
        for i in np.flatnonzero(eligible):
            a,c=labs[rank[i]];q=encode(texts[i],mode)
            if not q:continue
            # Exactly 12 common reference prompts per bank, selected by
            # mean original character-length distance for both candidates.
            # No target truth and no per-class preferential prompt selection.
            for bank in (0,1):
                ra={p:(n,d) for p,n,d in refs[(a,bank)]}
                rc={p:(n,d) for p,n,d in refs[(c,bank)]}
                common=set(ra)&set(rc)
                choices=sorted(common,key=lambda p:(abs(ra[p][0]-len(texts[i]))+abs(rc[p][0]-len(texts[i])),p))[:12]
                if len(choices)!=12:raise ValueError('incomplete common reference bank')
                differences=[compression_length(q,ra[p][1])-compression_length(q,rc[p][1]) for p in choices]
                # Positive means runner-up gives better compression. Strict
                # majority over prompt-paired comparisons; ties abstain.
                votes[i,bank]=int(np.sign(np.sign(differences).sum()))
            possible[i]=True
            if np.all(votes[i]==1):result[i]=c
        top2=eligible & np.any(labs[rank]==y[:,None],axis=1)
        out[mode]={'metrics':metrics(result),'eligible':int(eligible.sum()),
            'both_banks_complete':int(possible.sum()),'top2_truth_eligible':int(top2.sum()),
            'bank_agreement':int((possible&(votes[:,0]==votes[:,1])&(votes[:,0]!=0)).sum()),
            'class_recall':{k:float((result[y==k]==k).mean()) for k in labs}}
    return {'baseline_BA18':float((pred==y).mean()),'comparisons':out,
       'screen_pass':bool(out['style']['metrics']['delta']>=.02 and out['style']['metrics']['CI95'][0]>0 and out['style']['metrics']['delta']>out['raw']['metrics']['delta']),
       'scope':'spent 252 publisher rows; official TRAIN reference-only; no fit or independent transfer; no promotion'}

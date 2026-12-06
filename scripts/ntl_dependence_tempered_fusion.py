"""Actual active-backbone redundancy diagnostic; no fitting or truth at inference.
Compare the exact donor blend against the same blend with redundancy-discounted
weights. Original predictions are returned unchanged. This is a candidate
representation of evidence, not a promoted end-to-end solver.
"""
import json,hashlib,time
from pathlib import Path
import numpy as np
ROOT=Path('/kaggle/working/ntl-dependence-fusion')
def trace_blend(original,terms,labels,ids):
    baseline=original(terms)
    try:
        # Exact native contract: each dict value ALREADY contains its weight.
        # Keep the keys and zero arrays intact: donor normalization depends on them.
        if not isinstance(terms,dict) or not all(isinstance(k,str) for k in terms):
            raise ValueError('unsupported native blend mapping')
        names=[k for k,v in terms.items() if np.max(np.abs(v))>0]
        if len(names)<3:raise ValueError('insufficient distinct active heads')
        x=np.stack([np.asarray(terms[k],dtype=np.float64) for k in names])
        if x.shape!=(len(names),len(ids),18) or len(ids)!=252 or not np.isfinite(x).all():
            raise ValueError('unexpected active score shape')
        z=x-x.mean(2,keepdims=True)
        z=z-z.mean(1,keepdims=True)
        z=z.reshape(len(names),-1)
        norms=np.linalg.norm(z,axis=1)
        if np.any(norms<=1e-12):raise ValueError('constant evidence head')
        z/=norms[:,None]
        similarity=np.clip(z@z.T,0,1)
        discount=1/(similarity**2).sum(1)
        # Preserve total centered evidence magnitude (L2-norm sum), not a
        # nonexistent explicit weight list. Fixed normalization, no tuning.
        scale=discount*norms.sum()/np.dot(discount,norms)
        candidate=dict(terms)
        for k,c in zip(names,scale):candidate[k]=np.asarray(terms[k])*c
        alternative=original(candidate)
        base=np.asarray(baseline,dtype=float);alt=np.asarray(alternative,dtype=float)
        if base.shape!=alt.shape or base.shape!=(252,18) or not np.isfinite(base).all() or not np.isfinite(alt).all():
            raise ValueError('blend result shape mismatch')
        ROOT.mkdir(parents=True,exist_ok=True)
        index=len(list(ROOT.glob('trace-*.npz')))
        np.savez_compressed(ROOT/f'trace-{index:03d}.npz',ids=np.asarray(ids,dtype=str),labels=np.asarray(labels,dtype=str),
          baseline=base,alternative=alt,head_names=np.asarray(names,dtype=str),
          active_scores=x,similarity=similarity,weights=norms,adjusted=norms*scale)
        print('DEPENDENCE_BLEND_CAPTURE='+json.dumps({'index':index,'active_heads':len(names),'names':names,'shape':list(base.shape)}),flush=True)
    except Exception as e:
        # Observer cannot affect donor decisions. No arbitrary error text.
        print('DEPENDENCE_BLEND_BLOCKED='+json.dumps({'type':type(e).__name__,'reason':str(e) if isinstance(e,ValueError) else 'observer_error'}),flush=True)
    return baseline

def finish(frame,labels,final):
    import pandas as pd
    ids=frame.id.astype(str).to_numpy();labs=np.asarray(labels,dtype=str)
    truth=pd.read_csv('/kaggle/temp/ntl-fable-preservation252/truth.csv',dtype={'id':str,'model':str})
    assert np.array_equal(truth.id.to_numpy(),ids) and truth.model.value_counts().eq(14).all()
    y=truth.model.to_numpy(str);g,inv=np.unique(truth.version.astype(str)+'|'+truth.topic_id.astype(str),return_inverse=True)
    assert len(g)==14 and np.all(np.bincount(inv)==18)
    rng=np.random.default_rng(20261130);boot=rng.integers(0,14,size=(2000,14))
    out=[]
    for f in sorted(ROOT.glob('trace-*.npz')):
        with np.load(f,allow_pickle=False) as a:
            assert np.array_equal(a['ids'],ids) and np.array_equal(a['labels'],labs)
            old=labs[a['baseline'].argmax(1)]==y;new=labs[a['alternative'].argmax(1)]==y
            diff=np.bincount(inv,weights=new.astype(float)-old.astype(float))/18
            corr=a['similarity'];off=corr[np.triu_indices(len(corr),1)]
            out.append({'file':f.name,'sha256':hashlib.sha256(f.read_bytes()).hexdigest(),
              'heads':a['head_names'].tolist(),'base_BA18':float(old.mean()),'candidate_BA18':float(new.mean()),
              'delta':float(new.mean()-old.mean()),'CI95':np.quantile(diff[boot].mean(1),[.025,.975]).tolist(),
              'rescues':int((~old&new).sum()),'regressions':int((old&~new).sum()),
              'median_head_similarity':float(np.median(off)),'max_head_similarity':float(np.max(off)),
              'original_centered_norms':a['weights'].tolist(),'discounted_centered_norms':a['adjusted'].tolist()})
    ROOT.mkdir(parents=True,exist_ok=True)
    report={'traces':out,'original_final_BA18':float((np.asarray(final,dtype=str)==y).mean()),
       'scope':'actual active blend stage, spent panel; alternative not propagated through V1/V2; no promotion or submission',
       'screen_pass':bool(out and out[0]['delta']>=.02 and out[0]['CI95'][0]>0)}
    (ROOT/'aggregate.json').write_text(json.dumps(report,sort_keys=True))
    print('DEPENDENCE_FUSION_RESULT='+json.dumps(report,sort_keys=True),flush=True)

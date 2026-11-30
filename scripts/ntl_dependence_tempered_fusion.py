"""Actual active-backbone redundancy diagnostic; no fitting or truth at inference.
Compare the exact donor blend against the same blend with redundancy-discounted
weights. Original predictions are returned unchanged. This is a candidate
representation of evidence, not a promoted end-to-end solver.
"""
import json,hashlib,time
from pathlib import Path
import numpy as np
ROOT=Path('/kaggle/working/ntl-dependence-fusion')
def trace_blend(original,terms,lp,labels,ids):
    baseline=original(terms)
    try:
        # Accept only explicit positive-weight (name, weight) pairs and exact
        # 252 x 18 score arrays. Never guess a head's label order.
        pairs=list(terms)
        if not pairs or not all(isinstance(t,(tuple,list)) and len(t)==2 for t in pairs):
            raise ValueError('unsupported blend terms')
        if all(isinstance(t[0],str) for t in pairs):
            orientation=0
        elif all(isinstance(t[1],str) for t in pairs):
            orientation=1
        else:raise ValueError('unrecognized key orientation')
        names=[t[orientation] for t in pairs];weights=np.array([float(t[1-orientation]) for t in pairs])
        keep=[i for i,(n,w) in enumerate(zip(names,weights)) if w>0 and n in lp]
        if len(keep)<3 or len(set(names))!=len(names):raise ValueError('insufficient distinct active heads')
        x=np.stack([np.asarray(lp[names[i]],dtype=np.float64) for i in keep])
        if x.shape!=(len(keep),len(ids),18) or len(ids)!=252 or not np.isfinite(x).all():
            raise ValueError('unexpected active score shape')
        # Double center removes each head's class bias and row offset.
        z=x-x.mean(2,keepdims=True)
        z=z-z.mean(1,keepdims=True)
        z=z.reshape(len(keep),-1)
        norms=np.linalg.norm(z,axis=1)
        if np.any(norms<=1e-12):raise ValueError('constant evidence head')
        z/=norms[:,None]
        similarity=np.clip(z@z.T,0,1)
        # Duplicate-invariance for equally weighted identical copies. No truth,
        # learned coefficient, margin threshold, or label-specific adjustment.
        discount=1/(similarity**2).sum(1)
        adjusted=weights.copy();adjusted[keep]*=discount
        adjusted[keep]*=weights[keep].sum()/adjusted[keep].sum()
        candidate=[(n,float(w)) if orientation==0 else (float(w),n) for n,w in zip(names,adjusted)]
        alternative=original(candidate)
        base=np.asarray(baseline,dtype=float);alt=np.asarray(alternative,dtype=float)
        if base.shape!=alt.shape or base.shape!=(252,18) or not np.isfinite(base).all() or not np.isfinite(alt).all():
            raise ValueError('blend result shape mismatch')
        ROOT.mkdir(parents=True,exist_ok=True)
        index=len(list(ROOT.glob('trace-*.npz')))
        np.savez_compressed(ROOT/f'trace-{index:03d}.npz',ids=np.asarray(ids,dtype=str),labels=np.asarray(labels,dtype=str),
          baseline=base,alternative=alt,head_names=np.asarray([names[i] for i in keep],dtype=str),
          active_scores=x,similarity=similarity,weights=weights[keep],adjusted=adjusted[keep])
        print('DEPENDENCE_BLEND_CAPTURE='+json.dumps({'index':index,'active_heads':len(keep),'names':[names[i] for i in keep],'shape':list(base.shape)}),flush=True)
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
              'original_weights':a['weights'].tolist(),'discounted_weights':a['adjusted'].tolist()})
    ROOT.mkdir(parents=True,exist_ok=True)
    report={'traces':out,'original_final_BA18':float((np.asarray(final,dtype=str)==y).mean()),
       'scope':'actual active blend stage, spent panel; alternative not propagated through V1/V2; no promotion or submission',
       'screen_pass':bool(out and out[0]['delta']>=.02 and out[0]['CI95'][0]>0)}
    (ROOT/'aggregate.json').write_text(json.dumps(report,sort_keys=True))
    print('DEPENDENCE_FUSION_RESULT='+json.dumps(report,sort_keys=True),flush=True)

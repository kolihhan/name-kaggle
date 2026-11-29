"""Private v29 diagnostic only: stage evidence and same-row counterfactuals.
Use identical 252-row publisher-labelled panel as previous v36 experiment.
No new neural training, official submit, source independence or promotion claim.
Truth is opened only after the original final predictions exist.
"""
from pathlib import Path
import hashlib,json,time,os
import numpy as np
import pandas as pd

ROOT=Path('/kaggle/working/v29-full18-diagnostic')
PIN='58a7db194e3ec53220911edbd2ab7553f7fc42c40eb998bc68e3c713237cfaa8'

def digest(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def validate(ids,labels,pred,score=None):
    ids=np.asarray(ids,dtype=str);labels=np.asarray(labels,dtype=str);pred=np.asarray(pred,dtype=str)
    if len(ids)!=252 or len(set(ids))!=252 or len(labels)!=18 or len(set(labels))!=18:
        raise ValueError('panel or label axis mismatch')
    if pred.shape!=(252,) or not set(pred)<=set(labels):raise ValueError('prediction axis mismatch')
    if score is not None:
        score=np.asarray(score,dtype=np.float64)
        if score.shape!=(252,18) or not np.isfinite(score).all():raise ValueError('score axis mismatch')
    return ids,labels,pred,score

def save_pre_v2(frame,submission,labels,base_path,base_lp):
    ids,labs,p,z=validate(frame.id,labels,submission.model,base_lp)
    if submission.id.astype(str).tolist()!=ids.tolist():raise ValueError('pre-V2 IDs misaligned')
    with np.load(base_path,allow_pickle=False) as a:
        if a['ids'].astype(str).tolist()!=ids.tolist():raise ValueError('native score IDs misaligned')
        al=a['labels'].astype(str).tolist()
        if set(al)!=set(labs):raise ValueError('native score labels misaligned')
        original=np.asarray(a['logits'],dtype=np.float64)[:,[al.index(k) for k in labs]]
        if not np.allclose(original,z,rtol=1e-9,atol=1e-9):raise ValueError('V2 score mismatch')
    ROOT.mkdir(mode=0o700,parents=True,exist_ok=False)
    np.savez_compressed(ROOT/'pre_v2.npz',ids=ids,labels=labs,predictions=p,base_scores=z)

def save_pre_typography(frame,labels,pred,probs,penalty,active,v1_applied,post_lp,selected,protect):
    ids,labs,p,q=validate(frame.id,labels,pred,probs)
    if not active or penalty!=0.0:raise ValueError('expected pinned v29 source default branch')
    if not v1_applied or post_lp is None or selected is None:
        raise ValueError('V1 not applied or missing post scores')
    if np.any(q<0) or not np.allclose(q.sum(1),1,atol=1e-8,rtol=0):
        raise ValueError('invalid typography input probabilities')
    post=np.asarray(post_lp,dtype=np.float64);sel=np.asarray(selected,dtype=bool);prot=np.asarray(protect,dtype=bool)
    if post.shape!=(252,18) or not np.isfinite(post).all() or sel.shape!=(252,) or prot.shape!=(252,):
        raise ValueError('V1/protection evidence axis mismatch')
    np.savez_compressed(ROOT/'pre_typography.npz',ids=ids,labels=labs,predictions=p,probabilities=q,
                        post_v1_scores=post,selected=sel,protect=prot,penalty=np.array(penalty))

def replay(pred,prob,labels,texts,spaced_allowed,*,gemini_rule=True):
    # Pinned v29 default _v30_v2_active combined-mask branch.
    p=np.asarray(pred,dtype=str).copy();q=np.asarray(prob,dtype=float).copy()
    labs=np.asarray(labels,dtype=str)
    no_spaced=np.array([l not in spaced_allowed for l in labs])
    no_curly=np.array([l.startswith(('claude-','glm-')) for l in labs])
    no_gemini=np.array([l.startswith('gemini-') for l in labs])
    for i,t in enumerate(texts):
        a=' — ' in t;b='’' in t;c=gemini_rule and '—' in t
        old=p[i]
        violates=(a and old not in spaced_allowed) or (b and old.startswith(('claude-','glm-'))) or (c and old.startswith('gemini-'))
        if not violates:continue
        mask=np.zeros(18,dtype=bool)
        if a:mask|=no_spaced
        if b:mask|=no_curly
        if c:mask|=no_gemini
        cand=q[i].copy();cand[mask]=0.
        if cand.sum()>0:
            q[i]=cand/cand.sum()
            p[i]=labs[q[i].argmax()]
    return p

def finish(frame,submission,labels,spaced_allowed,started,native_ok):
    if not native_ok:raise ValueError('full native inference not confirmed')
    ids,labs,final,_=validate(frame.id,labels,submission.model)
    if submission.id.astype(str).tolist()!=ids.tolist():raise ValueError('final ID mismatch')
    def read(name):
        with np.load(ROOT/(name+'.npz'),allow_pickle=False) as a:return {k:a[k] for k in a.files}
    pre=read('pre_v2');typo=read('pre_typography')
    for a in (pre,typo):
        if not np.array_equal(a['ids'],ids) or not np.array_equal(a['labels'],labs):
            raise ValueError('saved stage axes mismatch')
    texts=frame.text.fillna('').astype(str).tolist()
    real_replay=replay(typo['predictions'],typo['probabilities'],labs,texts,spaced_allowed)
    parity=int(np.sum(real_replay==final))
    # Exact source-independent replay required before reading truth or attribution.
    if parity!=252:
        raise ValueError('typography replay parity mismatch: '+str(parity)+'/252')
    no_gemini=replay(typo['predictions'],typo['probabilities'],labs,texts,spaced_allowed,gemini_rule=False)
    truth=pd.read_csv('/kaggle/temp/ntl-fable-preservation252/truth.csv',dtype={'id':str,'model':str})
    if truth.id.tolist()!=ids.tolist() or set(truth.model)!=set(labs) or not truth.model.value_counts().eq(14).all():
        raise ValueError('truth alignment mismatch')
    y=truth.model.to_numpy(str)
    groups=(truth.version.astype(str)+'|'+truth.topic_id.astype(str)).to_numpy(str)
    g,inv=np.unique(groups,return_inverse=True)
    if len(g)!=14 or not np.all(np.bincount(inv)==18):raise ValueError('group contract mismatch')
    def counts(a,b):
        old=a==y;new=b==y
        delta=np.bincount(inv,weights=new.astype(float)-old.astype(float))/18
        rng=np.random.default_rng(20261129)
        ci=np.quantile(delta[rng.integers(0,len(g),size=(2000,len(g)))].mean(1),[.025,.975])
        return {'base_BA18':float(old.mean()),'BA18':float(new.mean()),'delta':float(new.mean()-old.mean()),
            'CI95':ci.tolist(),'changed':int((a!=b).sum()),'rescues':int((~old&new).sum()),
            'regressions':int((old&~new).sum()),'correct':int(new.sum()),
            'recall':{k:float(new[y==k].mean()) for k in sorted(set(y))}}
    np.savez_compressed(ROOT/'final.npz',ids=ids,labels=labs,predictions=final)
    result={'source_sha':PIN,'rows':252,'truth_classes':18,'output_classes':18,
        'actual_full_gpu_inference':True,'v1_applied':True,'typography_replay_exact_rows':parity,
        'v1_selected':int(typo['selected'].sum()),'fable_protected':int(typo['protect'].sum()),
        'v2_base_argmax_to_pre_v2':counts(labs[pre['base_scores'].argmax(1)],pre['predictions']),
        'pre_v2_to_residual':counts(pre['predictions'],typo['predictions']),
        'residual_to_final':counts(typo['predictions'],final),
        'final_to_no_gemini_rule':counts(final,no_gemini),
        'final_to_no_typography':counts(final,typo['predictions']),
        'final_BA18':float((final==y).mean()),'historical_v36_same_panel_BA18':151/252,
        'v36_row_paired_comparison_verified':False,
        'elapsed_seconds':time.monotonic()-started,
        'source_independence':False,'historical_mount_versions_verified':False,
        'panel_spent':True,'no_new_neural_training':True,'official_submission':False,'promotion':False}
    result['stage_hashes']={f.name:digest(f) for f in ROOT.glob('*.npz')}
    (ROOT/'aggregate.json').write_text(json.dumps(result,sort_keys=True))
    print('V29_FULL18_AGGREGATE='+json.dumps(result,sort_keys=True),flush=True)

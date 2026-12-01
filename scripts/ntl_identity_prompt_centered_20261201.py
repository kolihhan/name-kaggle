"""Prompt-centered supervised identity learning; matched CE control.
Owner-private Colab T4 only. No official test, no external corpus, no raw exports.
"""
import json,time,random,sys
from pathlib import Path
import numpy as np
import pandas as pd
from train_modernbert_cv import build_folds,fold_fingerprint,EXPECTED_FOLD_FINGERPRINT,EXPECTED_TRAIN_SHA256,sha256_file
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.svm import LinearSVC
from sklearn.metrics import balanced_accuracy_score
SEED=20261201
EPOCHS=3
MICRO=6
ACCUM=2
MAXLEN=192

def split(path):
    assert sha256_file(path)==EXPECTED_TRAIN_SHA256
    df=build_folds(pd.read_csv(path))
    assert fold_fingerprint(df)==EXPECTED_FOLD_FINGERPRINT
    tr=df.loc[df.fold_id!=0].reset_index(drop=True)
    va=df.loc[df.fold_id==0].reset_index(drop=True)
    assert len(tr)==2159 and len(va)==540
    assert tr.prompt_id.nunique()==120 and va.prompt_id.nunique()==30
    assert not set(tr.prompt_id)&set(va.prompt_id)
    labels=sorted(tr.model.unique());assert len(labels)==18 and set(labels)==set(va.model)
    norm=lambda v:' '.join(str(v).split()).casefold()
    assert not set(tr.text.map(norm))&set(va.text.map(norm))
    return tr,va,labels

def lexical(tr,va):
    vec=FeatureUnion([('word',TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True,dtype=np.float32)),
                       ('char',TfidfVectorizer(analyzer='char',ngram_range=(3,5),min_df=2,sublinear_tf=True,dtype=np.float32))])
    a=vec.fit_transform(tr.text);b=vec.transform(va.text)
    clf=LinearSVC(C=1,random_state=SEED,dual='auto',max_iter=5000)
    clf.fit(a,tr.model)
    return clf.predict(b)

def metrics(va,labels,a,b):
    y=va.model.to_numpy(str);a=np.asarray(a);b=np.asarray(b)
    old=a==y;new=b==y
    keys,gi=np.unique(va.prompt_id.astype(str),return_inverse=True)
    yi=np.array([labels.index(k) for k in y]);counts=np.zeros((len(keys),18));diff=np.zeros_like(counts)
    np.add.at(counts,(gi,yi),1);np.add.at(diff,(gi,yi),new.astype(float)-old.astype(float))
    rng=np.random.default_rng(SEED)
    boot=rng.multinomial(len(keys),np.full(len(keys),1/len(keys)),size=2000)
    den=boot@counts;good=np.all(den>0,axis=1)
    assert good.sum()>=1900
    ci=np.quantile(((boot[good]@diff)/den[good]).mean(1),[.025,.975])
    base=float(balanced_accuracy_score(y,a));ba=float(balanced_accuracy_score(y,b))
    return {'lexical_BA18':base,'qlora_BA18':ba,'delta':ba-base,'CI95':ci.tolist(),
            'rescues':int((~old&new).sum()),'regressions':int((old&~new).sum()),
            'recall':{k:float(new[y==k].mean()) for k in labels},
            'advance_to_full_fold':bool(ba>=.45 and ba-base>=.10 and ci[0]>0)}

def schedule(tr):
    rng=np.random.default_rng(SEED)
    groups=[np.asarray(v,dtype=int) for v in tr.groupby('prompt_id',sort=True).indices.values()]
    assert len(groups)==120 and sorted(map(len,groups))==[17]+[18]*119
    epochs=[]
    for ep in range(EPOCHS):
        batches=[]
        for g in rng.permutation(len(groups)):
            p=rng.permutation(groups[g])
            for start in range(0,len(p),MICRO):
                ix=p[start:start+MICRO]
                assert len(ix) in (5,6) and tr.prompt_id.iloc[ix].nunique()==1 and tr.model.iloc[ix].nunique()==len(ix)
                batches.append(ix)
        assert len(batches)==360
        assert np.array_equal(np.sort(np.concatenate(batches)),np.arange(len(tr)))
        epochs.append(batches)
    assert sum(len(x) for x in epochs)//ACCUM==540
    return epochs

def centered(z):
    # Both NumPy and torch broadcast the column sum across rows.
    return (z*z.shape[0]-z.sum(0))/(z.shape[0]-1)

def cpu_preflight(tr):
    plan=schedule(tr)
    z=np.arange(24,dtype=float).reshape(4,6)**2
    assert np.allclose(centered(z),centered(z+np.arange(6)[None,:]*11))
    assert np.allclose(centered(z).sum(0),0)
    assert sum(len(ix) for ep in plan for ix in ep)==6477
    print('IDENTITY_GROUP_PREFLIGHT='+json.dumps({'epochs':3,'batches_per_epoch':360,'updates_per_arm':540,'exposures_per_arm':6477,'common_offset_cancels':True}),flush=True)

def train(tr,va,labels,arm):
    import torch
    from torch.nn import functional as F
    from transformers import AutoTokenizer,get_linear_schedule_with_warmup
    from huggingface_hub import HfApi
    import ntl_pccl_17b_real_qlora_colab_20261120 as prior
    assert torch.cuda.is_available() and 'T4' in torch.cuda.get_device_name(0)
    api=HfApi();info=api.model_info(prior.BASE,revision=prior.REVISION,files_metadata=True);head=api.model_info(prior.BASE,files_metadata=True)
    def blobs(v):return {s.rfilename:s.lfs.sha256 for s in v.siblings if s.rfilename.endswith('.safetensors') and s.lfs is not None}
    assert info.sha==prior.REVISION and getattr(head.card_data,'license',None)=='apache-2.0'
    assert blobs(info)==blobs(head) and blobs(info).get('model.safetensors')=='6df85b39330e5a425ee36253d0f894e4387e4f0a15b9c53cb467d668e6b3a841'
    prior.SEED=SEED;prior.deterministic()
    tok=AutoTokenizer.from_pretrained(prior.BASE,revision=prior.REVISION,use_fast=True,trust_remote_code=False)
    tok.padding_side='right'
    if tok.pad_token_id is None:tok.pad_token=tok.eos_token
    net,nparam=prior.make_model(18)
    net.config.pad_token_id=tok.pad_token_id;net.get_base_model().config.pad_token_id=tok.pad_token_id
    params=[p for p in net.parameters() if p.requires_grad]
    optim=torch.optim.AdamW(params,lr=2e-4,weight_decay=.01)
    plan=schedule(tr)
    steps=sum(len(b)//ACCUM for b in plan)
    assert steps==540
    import gc
    # Synthetic differentiability and shift-invariance check before optimizer updates.
    q=torch.randn(6,18,device='cuda',requires_grad=True)
    off=torch.arange(18,device='cuda',dtype=q.dtype)
    assert torch.allclose(centered(q),centered(q+off),atol=1e-5,rtol=1e-5)
    F.cross_entropy(centered(q),torch.arange(6,device='cuda')).backward()
    assert torch.isfinite(q.grad).all() and q.grad.abs().sum()>0
    del q,off
    prior.deterministic()
    sched=get_linear_schedule_with_warmup(optim,num_warmup_steps=int(.05*steps),num_training_steps=steps)
    encode=lambda texts:{k:v.to('cuda') for k,v in tok(texts,padding=True,truncation=True,max_length=MAXLEN,return_tensors='pt').items()}
    yi=np.array([labels.index(k) for k in tr.model])
    losses=[];updates=0;exposures=0;started=time.monotonic();aux_rows=0
    net.train();optim.zero_grad(set_to_none=True)
    for ep,batches in enumerate(plan):
        for block in range(0,len(batches),ACCUM):
            microbatches=batches[block:block+ACCUM]
            block_size=sum(map(len,microbatches))
            for ix in microbatches:
                inputs=encode(tr.text.iloc[ix].astype(str).tolist())
                target=torch.tensor(yi[ix],device='cuda',dtype=torch.long)
                out=net(**inputs,return_dict=True)
                z=out.logits.float()
                ce=F.cross_entropy(z,target)
                if arm=='C1':
                    ce=.5*ce+.5*F.cross_entropy(centered(z),target)
                    aux_rows+=len(ix)
                if not torch.isfinite(ce):raise RuntimeError('NONFINITE_CE')
                (ce*len(ix)/block_size).backward()
                losses.append(float(ce.detach()));exposures+=len(ix)
                del out,inputs,ce,target,z
            torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            optim.step();sched.step();optim.zero_grad(set_to_none=True);updates+=1
            if updates==1 or updates%50==0 or updates==steps:
                print('IDENTITY_TRAIN_PROGRESS='+json.dumps({'arm':arm,'updates':updates,'target_steps':steps,'exposures':exposures,'epoch':ep+1,'mean_recent_ce':float(np.mean(losses[-100:])),'seconds':round(time.monotonic()-started,1)}),flush=True)
        assert exposures==(ep+1)*len(tr)
    assert updates==540 and exposures==6477
    assert aux_rows==(6477 if arm=='C1' else 0)
    net.eval();pred=[]
    with torch.inference_mode():
        for i in range(0,len(va),8):
            logits=net(**encode(va.text.iloc[i:i+8].astype(str).tolist()),return_dict=True).logits
            assert torch.isfinite(logits).all()
            pred.extend(logits.argmax(1).cpu().tolist())
    assert len(pred)==len(va)
    report={'arm':arm,'aux_rows':aux_rows,'updates':updates,'exposures':exposures,'epochs':EPOCHS,'trainable_parameters':nparam,
           'first_100_ce':float(np.mean(losses[:100])),'last_100_ce':float(np.mean(losses[-100:])),
           'gpu_name':torch.cuda.get_device_name(0),'peak_GiB':torch.cuda.max_memory_allocated()/2**30,
           'seconds':time.monotonic()-started}
    del net,optim,params,sched
    gc.collect();torch.cuda.empty_cache()
    return np.array(labels)[pred],report

def main():
    source=Path(sys.argv[1]);tr,va,labels=split(source)
    cpu_preflight(tr)
    if len(sys.argv)>2 and sys.argv[2]=='--preflight':return
    base=lexical(tr,va)
    print('IDENTITY_LEXICAL_CONTROL='+str(balanced_accuracy_score(va.model,base)),flush=True)
    a,ar=train(tr,va,labels,'C0')
    b,br=train(tr,va,labels,'C1')
    primary=metrics(va,labels,a,b)
    primary['advance_to_full_fold']=bool(primary['qlora_BA18']>=.45 and primary['delta']>=.10 and primary['CI95'][0]>1e-9)
    report={'scope':'official_train_fold0_prompt_centered_spent_DEV','arms':[ar,br],'result':primary,
            'C0_vs_lexical':metrics(va,labels,base,a),'C1_vs_lexical':metrics(va,labels,base,b),
            'source_sha':EXPECTED_TRAIN_SHA256,'fold_fingerprint':EXPECTED_FOLD_FINGERPRINT,
            'train_rows':len(tr),'valid_rows':len(va),'independent':False,'fivefold_complete':False,
            'promotion':False,'official_submission':False}
    Path('/content/identity-prompt-centered-aggregate.json').write_text(json.dumps(report,sort_keys=True))
    print('IDENTITY_PROMPT_CENTERED_RESULT='+json.dumps(report,sort_keys=True),flush=True)
if __name__=='__main__':main()

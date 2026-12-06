"""Frozen style representation author verification, not a candidate fit.
Same pinned inputs/length-stratified references as rank-transition pilot.
No author labels used in encoder, no competition test, no learned classifier.
"""
import argparse,json,time
import numpy as np
from ntl_rank_transition_fingerprint_20261201 import load,OFFICIAL_SHA,PANEL_SHA
MODEL='StyleDistance/styledistance'
REV='b39ff7f47aabc151a6de19fe438d36ea3d64f4da'

def evaluate(ref,test,labels,z):
    assert len(z)==len(ref)+len(test) and np.isfinite(z).all()
    z=z/np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-12)
    bank=z[:len(ref)];query=z[len(ref):]
    r=ref.model.to_numpy(str);y=test.model.to_numpy(str);labs=np.asarray(labels)
    def scores(reference_labels):
        return np.column_stack([(query@bank[reference_labels==k].T).mean(1) for k in labs])
    def family(k):
        return next(p for p in ('claude','gemini','glm','gpt','kimi','qwen') if k.startswith(p))
    fam=np.array([family(k) for k in labs]);yf=np.array([family(k) for k in y])
    yi=np.array([list(labs).index(k) for k in y]);rows=np.arange(len(y))
    def metrics(s):
        pred=labs[s.argmax(1)]
        positive=s[rows,yi]
        eligible=(fam[None,:]==yf[:,None])&(labs[None,:]!=y[:,None])
        dif=positive[:,None]-s
        wins=(dif>0)+.5*(dif==0)
        n=eligible.sum(1);valid=n>0
        within=float(np.mean((wins*eligible).sum(1)[valid]/n[valid]))
        cross=(fam[None,:]!=yf[:,None])
        cross_auc=float(np.mean((wins*cross).sum(1)/cross.sum(1)))
        return {'BA18':float((pred==y).mean()),'sibling_pair_AUC':within,'cross_family_pair_AUC':cross_auc,
          'top2':float(np.mean(np.any(labs[np.argsort(-s,axis=1)[:,:2]]==y[:,None],axis=1))),
          'recall':{k:float((pred[y==k]==k).mean()) for k in labs}}
    real=metrics(scores(r))
    rng=np.random.default_rng(20261201)
    null=[metrics(scores(rng.permutation(r))) for _ in range(32)]
    result={'model':MODEL,'revision':REV,'reference_sha':OFFICIAL_SHA,'panel_sha':PANEL_SHA,
            'reference_rows':len(ref),'test_rows':len(test),'dimension':int(z.shape[1]),'real':real,
            'reference_label_shuffle_mean_BA18':float(np.mean([q['BA18'] for q in null])),
            'reference_label_shuffle_mean_sibling_AUC':float(np.mean([q['sibling_pair_AUC'] for q in null])),
            'native_stage_same_rows_BA18':148/252,
            'screen_pass':bool(real['BA18']>=.50 and real['sibling_pair_AUC']>=.65),
            'spent_panel':True,'independent':False,'promotion':False,'training':False,'gpu':False}
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('official');p.add_argument('panel');a=p.parse_args()
    ref,test,labs=load(a.official,a.panel)
    from sentence_transformers import SentenceTransformer
    import torch
    torch.set_num_threads(4);torch.set_num_interop_threads(1)
    start=time.monotonic()
    net=SentenceTransformer(MODEL,revision=REV,device='cpu',trust_remote_code=False)
    # Use the published encoder/pooling, fixed 256-token limit for CPU cost.
    net.max_seq_length=min(net.max_seq_length,256)
    z=net.encode(ref.text.tolist()+test.text.tolist(),batch_size=8,show_progress_bar=False,normalize_embeddings=True,convert_to_numpy=True)
    print('STYLE_DISTANCE_RESULT='+json.dumps(evaluate(ref,test,labs,z),sort_keys=True),flush=True)
    print('STYLE_CPU_SECONDS='+str(time.monotonic()-start),flush=True)

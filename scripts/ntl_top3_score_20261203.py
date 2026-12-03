"""Frozen full252 scoring. Synthetic self-test is engineering evidence only."""
import csv
import json
import sys
import tempfile
from pathlib import Path
import numpy as np


def read(path):
    with path.open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def score(root, output):
    c,y,p=(read(root/n) for n in ('candidates.csv','truth.csv','pred_private.csv'))
    ids=[v['id'] for v in c]
    assert len(ids)==252 and len(set(ids))==252
    assert ids==[v['id'] for v in y]==[v['id'] for v in p]
    labels=np.array([v['model'] for v in y]); groups=np.array([v['group'] for v in y])
    cls,counts=np.unique(labels,return_counts=True); assert len(cls)==18 and np.all(counts==14)
    gs,counts=np.unique(groups,return_counts=True); assert len(gs)==14 and np.all(counts==18)
    cand=np.array([[v['c0'],v['c1'],v['c2']] for v in c]); pred=np.array([v['prediction'] for v in p])
    assert all(len(set(row))==3 and set(row)<=set(cls) for row in cand)
    assert (cand==pred[:,None]).any(1).all()
    a=cand[:,0]==labels; b=pred==labels; d=b.astype(int)-a.astype(int)
    cover=(cand==labels[:,None]).any(1)
    assert a.sum()==131 and cover.sum()==207
    diffs=np.array([d[groups==g].mean() for g in gs])
    rng=np.random.default_rng(20261203); ci=np.quantile(diffs[rng.integers(0,14,(20000,14))].mean(1),[.025,.975])
    r=json.loads((root/'runtime.json').read_text()); assert r['rows']==252 and r['labels']==18
    assert all(r[k] is False for k in ('fit','official_submission','promotion'))
    r.update({'scope':'spent publisher full18 diagnostic only','groups':14,'control_correct':int(a.sum()),'candidate_correct':int(b.sum()),'control_BA':float(a.mean()),'candidate_BA':float(b.mean()),'delta':float(d.mean()),'CI95_cluster':ci.tolist(),'rescues':int((d>0).sum()),'regressions':int((d<0).sum()),'top3_coverage':float(cover.mean()),'advance':bool(d.mean()>=.08 and ci[0]>0),'per_class':{str(l):{'control':int(a[labels==l].sum()),'candidate':int(b[labels==l].sum())} for l in cls}})
    assert r['candidate_correct']-131==r['rescues']-r['regressions']
    tmp=output.with_suffix('.tmp'); tmp.write_text(json.dumps(r,sort_keys=True)); tmp.replace(output)
    return r


def selftest():
    with tempfile.TemporaryDirectory() as t:
        root=Path(t); c=[];y=[];p=[]
        for i in range(252):
            l=i%18; labels=[str(l),str((l+1)%18),str((l+2)%18),str((l+3)%18)]
            order=labels[:3] if i<131 else [labels[1],labels[0],labels[2]] if i<207 else labels[1:]
            c.append(dict(id=str(i),c0=order[0],c1=order[1],c2=order[2]));y.append(dict(id=str(i),model=labels[0],group=str(i//18)));p.append(dict(id=str(i),prediction=labels[0] if i<207 else order[0]))
        for name,rows in [('candidates.csv',c),('truth.csv',y),('pred_private.csv',p)]:
            with (root/name).open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
        (root/'runtime.json').write_text(json.dumps(dict(rows=252,labels=18,fit=False,official_submission=False,promotion=False)))
        out=root/'aggregate.json';r=score(root,out)
        assert r['candidate_correct']==207 and r['rescues']==76 and r['regressions']==0 and r['advance']
        assert json.loads(out.read_text())==r
        p[0]['prediction']='invalid'
        with (root/'pred_private.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=p[0]);w.writeheader();w.writerows(p)
        try:score(root,root/'invalid.json')
        except AssertionError:pass
        else:raise AssertionError('invalid prediction accepted')
        assert not (root/'invalid.json').exists()
        print('NTL_TOP3_SCORER_SELFTEST_OK synthetic only',flush=True)

if __name__=='__main__':
    if sys.argv[1:] == ['--self-test']:selftest()
    else:
        r=score(Path(sys.argv[1]),Path(sys.argv[2]));print('NTL_TOP3_RESULT='+json.dumps(r,sort_keys=True),flush=True)

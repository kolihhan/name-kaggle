# NTL CPU 13:30 follow-on: equal-capacity word-vs-character candidate coverage

CPU session #84017 after #50056 missed gold outside top 2 in 300/387 errors. Same 540-row, 30-group, 18-label historical TRAIN DEV and fixed NTL char-SVC top 1. B changes runner-up only to the strongest non-top1 word-SVC proposal; no tags, eval labels, or prompt IDs as features. 10 independently refit A estimators reproduced top two exactly. Code frozen before fitting and +5pp / positive paired cluster CI gate. This is oracle coverage, **not** top-1 accuracy or .691. Raw inputs not included. No paid compute or GPU.

Macro top-two coverage .44444 → .41667 (−2.78pp; group 95% CI −7.59 to +1.48pp), 41 newly covered / 56 no longer covered. Top-1 BA fixed at .28333 by design. Diagnostic STOP; next step should not tune same word/char pool or the pair selection on these rows. 28.9s wall-clock.

```json
{"A": 0.44444444444444425, "B": 0.41666666666666646, "CI": [-0.07592592592592591, 0.014814814814814815], "AA": 10, "unchanged_top1_BA": 0.2833333333333334, "changed_candidates": 367, "rescued": 41, "regressed": 56, "gate": false, "elapsed": 28.906129387999954}
```

```python
"""Preregs: NTL #50056 missed gold in 300/387 errors even at top 2.
Hypothesis: different evidence, not a more elaborate reranker, makes room
for the real author. Same training/test groups and same 2 candidates.
A char SVC top-2; B freeze A's top-1, replace only runner-up with word-SVC's
best label different from A's top-1. Run A/A ten fits. Score TOP-2 cover,
not classification BA (no oracle allowed in real inference). GO if paired
group-bootstrap CI excludes 0 and top2 coverage rises >=5 pp; otherwise
retire word-view as an automatic second proposal. Cap 95 s CPU.
"""
import json,time
import numpy as np,pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupKFold
from sklearn.svm import LinearSVC
from sklearn.metrics import balanced_accuracy_score
start=time.monotonic()
df=pd.read_csv("train.csv"); y=df.model.to_numpy(); groups=df.prompt_id.to_numpy()
a,b=list(GroupKFold(5).split(df,y,groups))[0]; assert not set(groups[a])&set(groups[b])
def features(v):
 return v.fit_transform(df.text.iloc[a].fillna("")),v.transform(df.text.iloc[b].fillna(""))
x,z=features(TfidfVectorizer(analyzer="char",ngram_range=(3,5),max_features=16000,min_df=3,sublinear_tf=True))
def fit(x):return LinearSVC(C=1,dual=True,random_state=1330,max_iter=6000,tol=1e-4).fit(x,y[a])
mc=fit(x); A=mc.classes_[np.argsort(mc.decision_function(z),axis=1)[:,-2:][:,::-1]]
for _ in range(9):
 m=fit(x); assert np.array_equal(A,m.classes_[np.argsort(m.decision_function(z),axis=1)[:,-2:][:,::-1]])
xw,zw=features(TfidfVectorizer(analyzer="word",ngram_range=(1,2),max_features=16000,min_df=3,sublinear_tf=True))
mw=fit(xw); w=mw.classes_[np.argsort(mw.decision_function(zw),axis=1)[:,-2:][:,::-1]]
B=np.column_stack([A[:,0],np.where(w[:,0]==A[:,0],w[:,1],w[:,0])])
assert np.all(B[:,0]!=B[:,1])
yt=y[b]; ac=np.any(A==yt[:,None],axis=1); bc=np.any(B==yt[:,None],axis=1)
cl,reps=np.unique(yt,return_counts=True); wp=np.array([1/reps[np.searchsorted(cl,q)] for q in yt]); wp/=wp.sum()
gg=np.unique(groups[b]); rng=np.random.default_rng(1340)
dl=[]
for _ in range(2500):
 ix=np.concatenate([np.flatnonzero(groups[b]==g) for g in rng.choice(gg,len(gg),replace=True)])
 i,c=np.unique(yt[ix],return_counts=True); ws=1/c[np.searchsorted(i,yt[ix])]
 dl.append(float(ws@(bc[ix].astype(float)-ac[ix])/ws.sum()))
aa=float(wp@ac); bb=float(wp@bc); ci=np.quantile(dl,[.025,.975])
print(json.dumps(dict(A=aa,B=bb,CI=ci.tolist(),AA=10,unchanged_top1_BA=balanced_accuracy_score(yt,A[:,0]),
 changed_candidates=int(np.sum(A[:,1]!=B[:,1])),rescued=int(np.sum(~ac&bc)),regressed=int(np.sum(ac&~bc)),
 gate=bool(bb-aa>=.05 and ci[0]>0),elapsed=time.monotonic()-start)))
```

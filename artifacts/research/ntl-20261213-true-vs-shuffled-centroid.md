# NTL CPU #12736: true vs shuffled labels on the same reference texts

2026-12-13 16:00 MYT. Test the reference-author hypothesis requested by the owner on 2,699 historical official TRAIN rows / 150 prompt groups / all 18 classes. Five prompt-disjoint GroupKFold folds, no borrowed logits or external data. Training references remain strictly inside each training fold. A char-SVC; B exactly A plus fixed weight .20 standardized cosine scores to true model text centroids; C exactly B with reference labels shuffled within prompt groups (same reference texts and per-prompt class counts). Input and TF-IDF unchanged. Same-fit A/A 10 actual full refits on first held-out fold, bitwise margins match; not 10 repetitions on every fold. Single fixed placebo permutation per fold, not a permutation-test p-value. CPU completed 81.88 s. Source SHA256 4c64fe6631ed0a7e8684e4b47d693724ead6e528217831b13daa44474d33e2d3; train pinned at 6c9bd62cd4eb218d853e0f214ab4ee169d945972, SHA256 40a22ce8d88c5f46feb4637a099db815bef5f713ffe53e89dbe1b7b21de77707. Syntax typo on first invocation failed before any score; corrected before launch. No samples or predictions redistributed.

BA A **29.5225%**; true B **30.1524%** (+0.630 pp, 37 rescues vs 20 regressions, 4/5 folds nonnegative); shuffled C **28.8558%** (B−C +1.297 pp). Bootstrap 95% interval for group mean accuracy difference (not pooled BA, not independent draws across trained folds): B−A [+0.11,+1.15] pp; B−C [+0.31,+2.33] pp. Small positive diagnostic result for alignment of reference labels under this old distribution; B−C can reflect the shuffled scores hurting. Neither gain reaches +1.5pp preregistered gate. Stop this centroid reranker on this panel rather than tuning the tested weight; preserve candidate mechanism only for stronger evidence. This is not the .691 Lightning baseline, not official Kaggle scoring, and not novel-source validation. Next secure exact same-row strong baseline or legal independent panel; not opened.

```jsonl
{"fold": 0, "n": 540, "a_a": 10, "ba": [0.2851851851851852, 0.2925925925925926, 0.2851851851851852], "rescues": 5, "regressed": 1}
{"fold": 1, "n": 540, "a_a": 0, "ba": [0.2611111111111111, 0.26851851851851855, 0.25740740740740736], "rescues": 8, "regressed": 4}
{"fold": 2, "n": 540, "a_a": 0, "ba": [0.29814814814814816, 0.3018518518518518, 0.2888888888888889], "rescues": 6, "regressed": 4}
{"fold": 3, "n": 540, "a_a": 0, "ba": [0.30740740740740735, 0.32407407407407407, 0.3037037037037037], "rescues": 13, "regressed": 4}
{"fold": 4, "n": 539, "a_a": 0, "ba": [0.3243295019157088, 0.32062579821200515, 0.3075989782886335], "rescues": 5, "regressed": 7}
{"ba": [0.2952249565001243, 0.30152373850360426, 0.28855828983345755], "delta_BA": 0.006298782003479941, "delta_BC": 0.012965448670146706, "rescues": 37, "regressions": 20, "elapsed_s": 81.88346996899998, "fold_nonnegative": 4, "group_acc_ci_BA": [0.0011111111111111113, 0.011481481481481481], "group_acc_ci_BC": [0.003071350762527234, 0.023333333333333334], "gate": false}
```

```python
"""NTL #12736. Is there label-specific style information in authorized exact
18-class historical references beyond a fixed char SVC? A = unchanged char-SVC.
B = A plus a frozen 0.20 normalized char-centroid score from other prompt groups
in the training fold. C = identical reference texts/every label count per group,
but shuffle labels within each prompt group; remove no samples. Cosine rows and
SVC margins standardized separately before addition. Same five GroupKFold tests,
first fold 10 true baseline refits. Advance only if B improves BA over both A
and C by >=1.5pp and >=4 folds nonnegative vs A; else do not promote. Old TRAIN
proxy, not independent .691 or official leaderboard. Same budget and samples."""
import time,json,pandas as pd,numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.preprocessing import normalize
from sklearn.metrics import balanced_accuracy_score as ba
d=pd.read_csv('train.csv').fillna(''); y=d.model.to_numpy(); x=d.text.to_numpy(); groups=d.prompt_id.to_numpy()
def rownorm(a):return (a-a.mean(1,keepdims=True))/np.maximum(a.std(1,keepdims=True),1e-12)
def fit(t,v):
    f=TfidfVectorizer(analyzer='char',ngram_range=(3,5),max_features=16000,sublinear_tf=True,min_df=2)
    X=f.fit_transform(x[t]); V=f.transform(x[v]); m=LinearSVC(C=1.,random_state=730,dual='auto').fit(X,y[t])
    return X,V,m.classes_,m.decision_function(V)
start=time.monotonic();out=[np.empty_like(y) for _ in range(3)]; nonneg=0
for i,(t,v) in enumerate(GroupKFold(5).split(x,y,groups)):
    assert not set(groups[t])&set(groups[v]); X,V,classes,m=fit(t,v)
    if i==0:
        for _ in range(10):
            # Gold inputs, vocabulary and weights actually refit, no cached replay.
            assert np.array_equal(m,fit(t,v)[3])
    orig=y[t].copy();sh=orig.copy(); gt=groups[t];rng=np.random.default_rng(12736+i)
    for g in np.unique(gt):
        pos=np.flatnonzero(gt==g);sh[pos]=rng.permutation(orig[pos])
    def sims(labels):
        cen=normalize(np.stack([np.asarray(X[labels==c].mean(0)).ravel() for c in classes]))
        return rownorm(V@cen.T)
    aa=rownorm(m); p=[classes[np.argmax(z,axis=1)] for z in (aa,aa+.2*sims(orig),aa+.2*sims(sh))]
    scores=[ba(y[v],z) for z in p];nonneg+=int(scores[1]>=scores[0])
    for o,z in zip(out,p):o[v]=z
    print(json.dumps(dict(fold=i,n=len(v),a_a=10 if i==0 else 0,ba=scores,rescues=int(((p[0]!=y[v])&(p[1]==y[v])).sum()),regressed=int(((p[0]==y[v])&(p[1]!=y[v])).sum()))))
sc=[ba(y,z) for z in out];ac,bc,cc=[z==y for z in out]
def ci(u,v):
    diff=v.astype(float)-u
    block=np.array([diff[groups==g].mean() for g in np.unique(groups)])
    return np.quantile(np.random.default_rng(20261213).choice(block,(10000,len(block)),replace=True).mean(1),[.025,.975]).tolist()
print(json.dumps(dict(ba=sc,delta_BA=sc[1]-sc[0],delta_BC=sc[1]-sc[2],rescues=int((~ac&bc).sum()),regressions=int((ac&~bc).sum()),elapsed_s=time.monotonic()-start,fold_nonnegative=nonneg,group_acc_ci_BA=ci(ac,bc),group_acc_ci_BC=ci(cc,bc),gate=bool(sc[1]-sc[0]>=.015 and sc[1]-sc[2]>=.015 and nonneg>=4))))

```

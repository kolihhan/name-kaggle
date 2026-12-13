# NTL 14:00: per-class conditional character likelihood

CPU #1404. Preregistered after thirteen-thirty candidate-coverage failure. Re-used historic official TRAIN, 2159 train, 540 DEV, 30 test prompt groups, 18 classes. Same folds and baseline training; no eval group in feature extraction or counts. A TF-IDF linear SVC, B 4-gram conditional class likelihood smoothed by the train pooled next-character distribution. Unseen 4-grams contribute zero (class-independent backoff). Related motivation: [Peng et al., 2003](https://aclanthology.org/E03-1053/); implementation is not their published system. Code SHA256 046033b8970fd92bbe7ca08ebee345893f0c935c6a7e12529de2b2a394a49dea. No external tokens, private test, raw texts/IDs or weights shared.

A/A 10 matching fits. BA 28.33%→23.89% (−4.44pp; paired prompt-cluster 95% CI −7.22 to −1.67pp), 49 rescued / 73 regressed. Top-2 coverage also fell 44.44%→40.93%. CPU 45.0s. **STOP** under registered +2pp and positive-CI admission gate. Not a score against .691, no submission promotion. Do not sweep Markov smoothing or 4-gram order on these reused DEV rows.

```json
{"rows": 540, "train": 2159, "groups": 30, "n_classes": 18, "AA": 10, "A": 0.2833333333333334, "B": 0.23888888888888887, "A_top2": 0.4444444444444444, "B_top2": 0.40925925925925927, "rescues": 49, "regressions": 73, "CI": [-0.07222222222222224, -0.016666666666666607], "gate": false, "elapsed": 45.005885430000035}
```

```python
"""Prereg: NTL #50056/#84017 showed that 2-candidate rescoring is coverage-limited.
Switch one classifier type: A char TF-IDF linear SVC; B class conditional 4-char
language model with global shrinkage over prefixes, inspired by Peng et al E03-1053.
Same historical official TRAIN DEV fold, fit only train groups. A/A 10. Primary
macro BA, pass +2pp and paired group CI>0 to admit to independent screening,
else stop. Top2 secondary; CPU 100s. No comparison to Kaggle .691.
"""
import json,time
import numpy as np,pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer,CountVectorizer
from sklearn.model_selection import GroupKFold
from sklearn.svm import LinearSVC
from sklearn.metrics import balanced_accuracy_score
start=time.monotonic(); df=pd.read_csv('train.csv')
y=df.model.to_numpy(); pg=df.prompt_id.to_numpy(); a,b=list(GroupKFold(5).split(df,y,pg))[0]
assert not set(pg[a])&set(pg[b])
tr=df.text.iloc[a].fillna(""); te=df.text.iloc[b].fillna("")
v=TfidfVectorizer(analyzer='char',ngram_range=(3,5),max_features=16000,min_df=3,sublinear_tf=True)
x=v.fit_transform(tr); z=v.transform(te)
def f():return LinearSVC(C=1,dual=True,random_state=1330,max_iter=6000,tol=1e-4).fit(x,y[a])
model=f(); A=model.predict(z); labs=model.classes_
for _ in range(9): assert np.array_equal(f().predict(z),A)
cv=CountVectorizer(analyzer='char',ngram_range=(4,4),min_df=2)
xc=cv.fit_transform(tr); zc=cv.transform(te); grams=cv.get_feature_names_out()
pref,ip=np.unique([k[:3] for k in grams],return_inverse=True)
counts=np.stack([np.asarray(xc[y[a]==c].sum(axis=0)).ravel().astype(float) for c in labs])
total=counts.sum(axis=0); den=np.bincount(ip,total,minlength=len(pref))
prior=total/den[ip]; alpha=24.
def weights(c):
 d=np.bincount(ip,c,minlength=len(pref))
 return np.log((c+alpha*prior)/(d[ip]+alpha))-np.log(prior)
scores=np.stack([zc@weights(c) for c in counts],axis=1)
B=labs[scores.argmax(axis=1)]
yt=y[b]; ac=A==yt; bc=B==yt
at=labs[np.argsort(model.decision_function(z),axis=1)[:,-2:]]
bt=labs[np.argsort(scores,axis=1)[:,-2:]]
gg=np.unique(pg[b]); rng=np.random.default_rng(1400); ds=[]
for _ in range(2000):
 i=np.concatenate([np.flatnonzero(pg[b]==g) for g in rng.choice(gg,len(gg),replace=True)])
 ds.append(balanced_accuracy_score(yt[i],B[i])-balanced_accuracy_score(yt[i],A[i]))
aa=balanced_accuracy_score(yt,A); bb=balanced_accuracy_score(yt,B); ci=np.quantile(ds,[.025,.975])
print(json.dumps(dict(rows=len(b),train=len(a),groups=len(gg),n_classes=len(labs),AA=10,A=aa,B=bb,
 A_top2=float(np.mean(np.any(at==yt[:,None],axis=1))),B_top2=float(np.mean(np.any(bt==yt[:,None],axis=1))),
 rescues=int(np.sum(~ac&bc)),regressions=int(np.sum(ac&~bc)),CI=ci.tolist(),gate=bool(bb-aa>=.02 and ci[0]>0),elapsed=time.monotonic()-start)))
```

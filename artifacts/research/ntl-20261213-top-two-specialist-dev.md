# NTL CPU 13:30 MYT: replace all-class top-two margin by a pair specialist

CPU session #50056, completed Dec 13. Historical official TRAIN, GroupsKFold 1/5, 2159 fit / 540 DEV / 30 test groups / 18 labels. File hash `40a22ce8d88c5f46feb4637a099db815bef5f713ffe53e89dbe1b7b21de77707`. No raw text/IDs/logits included. Same train-only TF-IDF, regularization and rows; B picks only between A's top two. Each binary separator saw only its pair in the training groups; DEV inputs only route via A's unlabelled prediction. This reused diagnostic is not an independent benchmark or the exact .691 Lightning notebook.

A/A ten fits, identical predictions. A BA .28333 → B .28148 (−0.19 pp; cluster bootstrap 95% CI −2.41 to +2.41 pp), 26 rescued / 27 regressed. 87 of 387 baseline errors had the right class in top two (22.5%); 300 were impossible to rescue with this routing. 128 specialists were queried; 123 changes. 38.0 s CPU wall. **STOP** under pre-registered +2pp and positive-CI gate; target complementary evidence before re-ranking, rather than tuning this branch.

```json
{"rows": 540, "train": 2159, "groups": 30, "classes": 18, "AA": 10, "A": 0.2833333333333334, "B": 0.28148148148148144, "changed": 123, "rescued": 26, "regressed": 27, "specialists": 128, "A_errors": 387, "truth_top2_errors": 87, "CI": [-0.02407407407407408, 0.024074074074074053], "gate": false, "elapsed": 38.020842310000035}
```

```python
"""Preregistered CPU proxy, official TRAIN spent DEV: H overlapping class
boundaries make 18-way OvR margins poor at deciding its top 2. Same TF-IDF
and L-SVM C; B only replaces the selected top-two comparison with a specialist
trained on these two labels (selection uses predictions, never gold labels).
A/A ten deterministic refits, A/B same DEV fold; balanced accuracy main.
GO to independent strong A/B only if +2pp and paired group-bootstrap CI>0.
Otherwise retire top-two bypass. Neither estimates .691. Cap 100s CPU.
"""
import time,json,warnings
import numpy as np,pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupKFold
from sklearn.svm import LinearSVC
from sklearn.metrics import balanced_accuracy_score
start=time.monotonic()
df=pd.read_csv("train.csv")
y=df.model.to_numpy(); groups=df.prompt_id.to_numpy()
a,b=list(GroupKFold(5).split(df,y,groups))[0]
assert not set(groups[a])&set(groups[b])
v=TfidfVectorizer(analyzer="char",ngram_range=(3,5),max_features=16000,min_df=3,sublinear_tf=True)
x=v.fit_transform(df.text.iloc[a].fillna("")); z=v.transform(df.text.iloc[b].fillna(""))
def model():return LinearSVC(C=1,dual=True,random_state=1330,max_iter=6000,tol=1e-4)
m=model().fit(x,y[a]); A=m.predict(z)
for _ in range(9): assert np.array_equal(model().fit(x,y[a]).predict(z),A)
score=m.decision_function(z); top=np.argsort(score,axis=1)[:,-2:]
pairs=np.sort(top,axis=1); B=A.copy()
for p,q in np.unique(pairs,axis=0):
 keep=np.isin(y[a],m.classes_[[p,q]])
 test=np.flatnonzero((pairs[:,0]==p)&(pairs[:,1]==q))
 B[test]=model().fit(x[keep],y[a][keep]).predict(z[test])
yt=y[b]; ac=A==yt; bc=B==yt; group_ids=np.unique(groups[b]); rng=np.random.default_rng(1330)
dl=[]
for _ in range(2500):
 ix=np.concatenate([np.flatnonzero(groups[b]==g) for g in rng.choice(group_ids,len(group_ids),replace=True)])
 dl.append(balanced_accuracy_score(yt[ix],B[ix])-balanced_accuracy_score(yt[ix],A[ix]))
aa=balanced_accuracy_score(yt,A); bb=balanced_accuracy_score(yt,B); ci=np.quantile(dl,[.025,.975])
print(json.dumps(dict(rows=len(b),train=len(a),groups=len(group_ids),classes=len(m.classes_),AA=10,A=aa,B=bb,
 changed=int(np.sum(A!=B)),rescued=int(np.sum(~ac&bc)),regressed=int(np.sum(ac&~bc)),
 specialists=len(np.unique(pairs,axis=0)),A_errors=int(np.sum(~ac)),truth_top2_errors=int(np.sum(~ac&np.any(m.classes_[top]==yt[:,None],axis=1))),
 CI=ci.tolist(),gate=bool(bb-aa>=.02 and ci[0]>0),elapsed=time.monotonic()-start)))
```

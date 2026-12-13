# CPU 1230: fixed-budget error triage

Hypothesis: predicted-class confidence offsets learned on separate prompt groups catch more baseline mistakes than raw margin at the same 20% review budget. Continue only if +5 pp precision and a positive two-sided group-bootstrapped lower bound; otherwise stop this calibration. An error selected for inspection is not a correction. Proxy historical official TRAIN, SHA256 `40a22ce8d88c5f46feb4637a099db815bef5f713ffe53e89dbe1b7b21de77707` at `6c9bd62cd4eb218d853e0f214ab4ee169d945972/data/train.csv`. Same char SVC, 10 identical independent fits, disjoint training/calibration/held prompt groups within this previously used cohort. Raw gap caught 91/107; adding predicted class caught 88/107. No change to baseline predictions, not .691, no public submission implications. Local session 18723.

```json
{"eval_rows": 539, "train": 1620, "cal": 540, "groups": 30, "quota": 107, "AA": 10, "base_ba": 0.27988505747126435, "mistakes_A": 91, "mistakes_B": 88, "error_precision_delta": -0.028037383177570093, "ci": [-0.2798546209761165, 0.23321218414676376], "decision": "STOP", "elapsed": 33.15690815800008}
```

```python
"""Historical DEV proxy only. Rank potential mistakes for a more expensive second pass.
Compare A raw top-two SVC gap, B class-specific error calibration from a separate
prompt-group fold, both with equal review capacity (20% of evaluation rows).
No second classifier applied; keep only if B flags at least +5pp more mistakes 
within the quota and the paired prompt-group bootstrap lower bound is >0.
"""
import time,json,hashlib
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupKFold
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import balanced_accuracy_score
t=time.monotonic()
d=pd.read_csv('train.csv')
folds=[ix for _,ix in GroupKFold(5).split(d,groups=d.prompt_id)]
tr=d.iloc[np.concatenate(folds[:3])]; cal=d.iloc[folds[3]]; te=d.iloc[folds[4]]
assert not (set(tr.prompt_id)&set(cal.prompt_id) or set(tr.prompt_id)&set(te.prompt_id) or set(cal.prompt_id)&set(te.prompt_id))
x=TfidfVectorizer(analyzer='char',ngram_range=(3,5),min_df=3,max_features=15000)
xt=x.fit_transform(tr.text); xc=x.transform(cal.text); xe=x.transform(te.text)
def infer(seed):
 f=LinearSVC(random_state=seed,dual=False).fit(xt,tr.model)
 def get(a,rows):
  s=f.decision_function(a)
  p=f.classes_[s.argmax(axis=1)]
  top=np.sort(s,axis=1)
  return pd.DataFrame({'gap':top[:,-1]-top[:,-2],'pred':p}), np.array(p!=rows.model)
 return (*get(xc,cal), *get(xe,te))
a,ya,b,y=infer(100); digest=hashlib.sha256(b.to_csv(index=False).encode()).hexdigest()
assert all(hashlib.sha256(infer(i)[2].to_csv(index=False).encode()).hexdigest()==digest for i in range(101,110))
f=make_pipeline(ColumnTransformer([('gap',StandardScaler(),['gap']),('class',OneHotEncoder(handle_unknown='ignore'),['pred'])]),LogisticRegression(C=1.0))
f.fit(a,ya)
k=len(b)//5
A=np.zeros(len(b),dtype=bool); B=A.copy()
A[np.argsort(b.gap,kind='stable')[:k]]=True
B[np.argsort(-f.predict_proba(b)[:,1],kind='stable')[:k]]=True
difference=y*(B.astype(int)-A.astype(int))
g=te.prompt_id.to_numpy(); rng=np.random.default_rng(0)
groups=np.unique(g); per=np.array([(difference[g==p].sum(),k*(g==p).mean()) for p in groups]); draw=per[rng.integers(len(per),size=(3000,len(per)))].sum(axis=1); lo,hi=np.quantile(draw[:,0]/draw[:,1],[.025,.975])
delta=float(difference.sum()/k)
print(json.dumps(dict(eval_rows=len(b),train=len(tr),cal=len(cal),groups=len(groups),quota=k,AA=10,base_ba=balanced_accuracy_score(te.model,b.pred),mistakes_A=int((y&A).sum()),mistakes_B=int((y&B).sum()),error_precision_delta=delta,ci=[lo,hi],decision='KEEP_PROXY_LEAD' if delta>=.05 and lo>0 else 'STOP',elapsed=time.monotonic()-t)))
```

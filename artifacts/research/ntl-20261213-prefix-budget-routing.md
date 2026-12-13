# NTL CPU 1300: prefix routing 
 
One change: decide which long inputs receive full text. A randomly allocates 70 of the available full-text slots in a fixed order (RNG 41307), B picks the 70 examples with lowest 80-word top-two margin. Same fitted linear SVC, same text windows and slot count. Gates: +2 pp balanced accuracy and positive 95% prompt-group bootstrap lower bound. Total words differ by 455 (+1.65%); not an exactly token- or time-matched compute claim. Historical official TRAIN, held previously used 18-class grouped fold, not independent validation or .691. Input SHA-256 40a22ce8d88c5f46feb4637a099db815bef5f713ffe53e89dbe1b7b21de77707; local session 25418. Ten deterministic baseline fits. B gained only +0.91 pp, CI -3.26 to +5.02 pp, 14 rescues/12 regressions. Do not promote this routing cut.
 
```json
{"rows": 282, "prompt_groups": 30, "quota": 70, "AA": 10, "prefix": 0.2849985908293442, "full": 0.3790279468362544, "A": 0.3055232821873689, "B": 0.31461609235087046, "delta": 0.009092810163501552, "ci": [-0.032648486474385556, 0.05019322759212465], "rescues": 14, "regressions": 12, "A_tokens": 27525, "B_tokens": 27980, "decision": "STOP", "cpu_seconds": 55.58806631200014}
```

```python
"""Same text windows, same 25% pass-two quota. A gives full text to a
predeclared random order, B gives full text to the smallest prefix margin.
Keep only at >=2pp mean BA gain with group CI lower >0 (DEV only).
"""
import time,json
import pandas as pd, numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupKFold
from sklearn.svm import LinearSVC
from sklearn.metrics import balanced_accuracy_score as BA
t=time.monotonic()
d=pd.read_csv('train.csv')
tr,te=list(GroupKFold(5).split(d,groups=d.prompt_id))[4]
tr,te=d.iloc[tr],d.iloc[te]
assert not set(tr.prompt_id)&set(te.prompt_id)
te=te[te.text.str.split().str.len()>100]
y=te.model.to_numpy(); assert len(set(y))==18
p=te.text.str.split().str[:80].str.join(' ')
feat=TfidfVectorizer(analyzer='char',ngram_range=(3,5),min_df=3,max_features=12000)
a=feat.fit_transform(tr.text); x=feat.transform(p); z=feat.transform(te.text)
n=len(p); k=n//4
rng=np.random.default_rng(41307)
order=rng.permutation(n); budget_mask=np.zeros(n,dtype=bool); budget_mask[order[:k]]=True
def eval(seed):
 m=LinearSVC(dual=False,random_state=seed).fit(a,tr.model)
 s=m.decision_function(x); q=np.sort(s,axis=1)
 pred=m.classes_[s.argmax(axis=1)]; full=m.predict(z)
 out=pred.copy(); out[budget_mask]=full[budget_mask]
 return pred,full,q[:,-1]-q[:,-2],out
p,full,margin,A=eval(0)
for i in range(1,10):
 assert np.array_equal(eval(i)[-1],A)
B=p.copy(); sel=np.argsort(margin,kind='stable')[:k]; B[sel]=full[sel]
delta=BA(y,B)-BA(y,A)
groups=np.unique(te.prompt_id); ids=[np.flatnonzero(te.prompt_id.to_numpy()==g) for g in groups]
ci=[]
for _ in range(1500):
 idx=np.concatenate([ids[i] for i in rng.integers(len(ids),size=len(ids))])
 ci.append(BA(y[idx],B[idx])-BA(y[idx],A[idx]))
lo,hi=np.quantile(ci,[.025,.975])
print(json.dumps(dict(rows=n,prompt_groups=len(groups),quota=k,AA=10,prefix=BA(y,p),full=BA(y,full),A=BA(y,A),B=BA(y,B),delta=delta,ci=[lo,hi],rescues=int(np.sum((A!=y)&(B==y))),regressions=int(np.sum((A==y)&(B!=y))),A_tokens=int(te.text[budget_mask].str.split().str.len().sum())+80*(n-k),B_tokens=int(te.iloc[sel].text.str.split().str.len().sum())+80*(n-k),decision='KEEP_PROXY' if delta>=.02 and lo>0 else 'STOP',cpu_seconds=time.monotonic()-t)))

```
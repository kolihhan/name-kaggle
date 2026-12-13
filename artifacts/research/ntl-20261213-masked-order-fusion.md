# NTL CPU #66872: does the masked word-order signal add value to full character SVC?

2026-12-13 17:00 MYT. Same old official TRAIN 2,699 rows, 150 prompt groups, 18 models, five matched prompt-disjoint folds. Same base char 3–5 TF-IDF LinearSVC frozen. B adds a fixed .20 of row-standardized masked word-order classifier margins, C adds the identical classifier observing token-order-shuffled texts with same per-response masked tokens. A/A 10 complete identical first-fold A refits (bit-exact raw margins). No parameter sweep. Source SHA256 54e5a17847a3bcfd95df304f140dc9749d6b83a3db51dd4f0117a8088aae6cfb. Public repository's old authorized train input pinned SHA256 40a22ce8d88c5f46feb4637a099db815bef5f713ffe53e89dbe1b7b21de77707. No raw text/output predictions are redistributed. Run 95.97 s.

BA A **29.52%**, B **30.71%**, C **29.63%**. B rescues 92, regresses 60 vs A, one fold about −1.12pp; paired group-macro accuracy difference bootstrap [+0.34,+2.04]pp (not BA, no claim of independent sampling). Pooled B−A **+1.19pp**, B−C **+1.07pp**: both below the preregistered +1.5pp gate, despite 4/5 folds nonnegative. Stop this component on reused old TRAIN. Ranking and competitiveness of .691 or modern foundation encoder unchanged/unknown. No next experiment started: stop masking variations on this dataset and seek same-row outputs for a genuinely strong authorized baseline or independently sourced full-18 data.

```jsonl
{"fold": 0, "n": 540, "ba": [0.2851851851851852, 0.30000000000000004, 0.29444444444444445]}
{"fold": 1, "n": 540, "ba": [0.2611111111111111, 0.2796296296296296, 0.262962962962963]}
{"fold": 2, "n": 540, "ba": [0.29814814814814816, 0.30925925925925923, 0.30000000000000004]}
{"fold": 3, "n": 540, "ba": [0.30740740740740735, 0.3333333333333333, 0.312962962962963]}
{"fold": 4, "n": 539, "ba": [0.3243295019157088, 0.3130906768837803, 0.3113665389527458]}
{"ba": [0.2952249565001243, 0.30707680835197615, 0.2963385533184191], "delta_ab": 0.011851851851851836, "delta_cb": 0.010738255033557076, "rescue": 92, "regress": 60, "group_acc_ci": [0.003376906318082791, 0.02037037037037037], "nonnegative_folds": 4, "elapsed": 95.96852832799993, "gate": false}
```

```python
"""NTL #66872. Preregistered out-of-fold component ablation. Test whether
the real ordering signal from masked function words is complementary to full
character baseline, not whether masked model should replace it. A = fixed full
char-SVC. B = A + .20 of row-standardized real-order masked SVC margins.
C = A + .20 of same-model masked-but-shuffled SVC margins, same counts per
response. No tuning. Advance only if pooled BA beats both A and C by >=1.5pp,
and B not worse than A in >=4 folds. Same old official TRAIN grouped data,
not .691 or independent. First-fold A/A ten fresh refits, bit-exact margins.
"""
import re,time,json,numpy as np,pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.feature_extraction.text import TfidfVectorizer,ENGLISH_STOP_WORDS
from sklearn.svm import LinearSVC
from sklearn.metrics import balanced_accuracy_score as ba
from hashlib import sha256
d=pd.read_csv('train.csv').fillna('')
y=d.model.to_numpy(); groups=d.prompt_id.to_numpy()
def token_views(s):
 token=[x if x in ENGLISH_STOP_WORDS else '_' for x in re.findall('[a-z]+',s.lower())]
 sh=token.copy(); random=np.random.default_rng(int.from_bytes(sha256(s.encode()).digest()[:8],'big'));random.shuffle(sh)
 return ' '.join(token),' '.join(sh)
a,b=map(np.asarray,zip(*(token_views(s) for s in d.text)))
def fit(x,t,v,full):
 f=TfidfVectorizer(**(dict(analyzer='char',ngram_range=(3,5)) if full else dict(token_pattern=r'(?u)\b\w+\b',ngram_range=(1,4))),min_df=2,max_features=16000,sublinear_tf=True)
 model=LinearSVC(random_state=730,C=1,dual='auto').fit(f.fit_transform(x[t]),y[t])
 return model.classes_,model.decision_function(f.transform(x[v]))
def scale(z):return (z-z.mean(1,keepdims=True))/np.maximum(z.std(1,keepdims=True),1e-12)
s=time.monotonic(); out=[np.empty_like(y) for _ in range(3)]; gains=[]; x=d.text.to_numpy()
for j,(t,v) in enumerate(GroupKFold(5).split(x,y,groups)):
 assert not set(groups[t]) & set(groups[v])
 c,raw=fit(x,t,v,True)
 if j==0:
  for _ in range(10):assert np.array_equal(raw,fit(x,t,v,True)[1])
 c1,m1=fit(a,t,v,False);c2,m2=fit(b,t,v,False); assert np.array_equal(c,c1) and np.array_equal(c,c2)
 m=scale(raw);mat=(m,m+.20*scale(m1),m+.20*scale(m2))
 for o,z in zip(out,mat):o[v]=c[z.argmax(1)]
 sc=[ba(y[v],o[v]) for o in out];gains.append(sc[1]-sc[0])
 print(json.dumps(dict(fold=j,n=len(v),ba=sc)))
sc=[ba(y,o) for o in out];ac,bc,cc=[z==y for z in out]
def ci(x,y):
 d=y.astype(float)-x; a=np.array([d[groups==g].mean() for g in np.unique(groups)])
 return np.quantile(np.random.default_rng(492).choice(a,(10000,len(a)),replace=True).mean(1),[.025,.975]).tolist()
wins=sum(z>=0 for z in gains)
print(json.dumps(dict(ba=sc,delta_ab=sc[1]-sc[0],delta_cb=sc[1]-sc[2],rescue=int((~ac&bc).sum()),regress=int((ac&~bc).sum()),group_acc_ci=ci(ac,bc),nonnegative_folds=wins,elapsed=time.monotonic()-s,gate=bool(sc[1]-sc[0]>=.015 and sc[1]-sc[2]>=.015 and wins>=4))))

```

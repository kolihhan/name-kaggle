# NTL CPU #35192: do masked function-word patterns retain author signal?

2026-12-13 16:30 MYT. Same 2,699 historical official TRAIN rows, 150 prompt groups, full 18 labels; five GroupKFold prompt-disjoint folds. Probe tests whether ordering matters after most content terms replaced with a single placeholder. A observes actual order; B shuffles the same token multiset within every document before fitting and testing, with one fixed reproducible draw per document. Case folded in both. Same TF-IDF word-gram (1–4) and SVC. Ten genuine identical A/A refits first fold only. Source SHA256 44c425749280986ab216fd42719a500d6c2a885614082d5590c824015d49b4d4; data pinned at 6c9bd62cd4eb218d853e0f214ab4ee169d945972, SHA256 40a22ce8d88c5f46feb4637a099db815bef5f713ffe53e89dbe1b7b21de77707.

A **21.89%** BA vs shuffled **16.71%** (+5.18pp, all 5 folds >2pp, 371 only-A correct vs 231 only-B; group-macro accuracy bootstrap [3.41,6.90]pp). A still fails absolute 25% gate, and prior full char data on the same cohort was 29.52% (not the .691 Kaggle version). Do not replace the representation with masked function words or retune this reuse panel. This demonstrates sequential structure under masking, not exclusively grammatical style: placeholder positions and sentence length can also remain. Not independent, not formal score. Next seek same-row eval with stronger baseline, not another masked variant.

```jsonl
{"fold": 0, "n": 540, "ba": [0.22407407407407406, 0.1648148148148148]}
{"fold": 1, "n": 540, "ba": [0.2185185185185185, 0.1574074074074074]}
{"fold": 2, "n": 540, "ba": [0.21481481481481482, 0.17777777777777778]}
{"fold": 3, "n": 540, "ba": [0.2296296296296296, 0.17407407407407408]}
{"fold": 4, "n": 539, "ba": [0.2074712643678161, 0.1613026819923372]}
{"ba": [0.21890628883917476, 0.16705940840169028], "delta": 0.05184688043748448, "fold_win_at_least_2pp": 5, "correct_only_real_order": 371, "correct_only_shuffled": 231, "group_accuracy_ci": [0.03411764705882352, 0.0689760348583878], "seconds": 21.58512172600001, "gate": false}
```

```python
"""NTL #35192: content-invariant function-word sequence probe, not another
centroid setting. Hypothesis: role/grammar ordering carries signal even when
non-function words and all their identities are hidden. A is purely function-
word frequencies + sequence n-grams with every other token replaced by '_'.
B uses identical masked strings and same function-word counts per response,
but randomly permutes token order deterministically within each response.
Same groups/train/test, same classifier and no unmasked text/features.
Require actual-order BA >=.25 and >=.02 over shuffled in ≥4/5 folds to merit
evaluating transfer to a strong baseline. Otherwise stop order-only route.
Five old-training folds; first-fold 10 genuine baseline refits.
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
def fit(x,t,v):
 f=TfidfVectorizer(token_pattern=r'(?u)\b\w+\b',ngram_range=(1,4),min_df=2,max_features=16000,sublinear_tf=True)
 return LinearSVC(random_state=102,C=1,dual='auto').fit(f.fit_transform(x[t]),y[t]).predict(f.transform(x[v]))
s=time.monotonic();out=[np.empty_like(y),np.empty_like(y)]; successful=0
for j,(t,v) in enumerate(GroupKFold(5).split(a,y,groups)):
 assert not set(groups[t]) & set(groups[v])
 qa=fit(a,t,v)
 if j==0:
  for _ in range(10): assert np.array_equal(qa,fit(a,t,v))
 qb=fit(b,t,v);out[0][v]=qa;out[1][v]=qb
 sc=[ba(y[v],z) for z in (qa,qb)];successful+=int(sc[0]-sc[1]>=.02)
 print(json.dumps(dict(fold=j,n=len(v),ba=sc)))
sc=[ba(y,z) for z in out]; ac,bc=[o==y for o in out]; dif=ac.astype(float)-bc
gd=[float(dif[groups==g].mean()) for g in np.unique(groups)]
ci=np.quantile(np.random.default_rng(83).choice(gd,(10000,len(gd)),replace=True).mean(axis=1),[.025,.975])
print(json.dumps(dict(ba=sc,delta=sc[0]-sc[1],fold_win_at_least_2pp=successful,correct_only_real_order=int((ac&~bc).sum()),correct_only_shuffled=int((~ac&bc).sum()),group_accuracy_ci=ci.tolist(),seconds=time.monotonic()-s,gate=bool(sc[0]>=.25 and successful>=4))))

```

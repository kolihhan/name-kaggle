# NTL 15:00: pair-assignment sensitivity to imperfect group membership

CPU #94161, 28.0s, 540 historical OFFICIAL TRAIN DEV rows / 30 prompt groups / 18 labels; same 2159 fit rows as last round. 10 new deterministic SVM fits matched raw scores exactly. 1000 fixed repeat selections of two passages per known DEV prompt, same sampled rows for no assignment, correctly grouped assignment, and 20% wrong memberships (three disjoint swaps of one member each). Decoder only breaks identical top-1 collisions by selecting the smaller marginal loss. Truth not used in decoding. Repeated subsamples are dependent, so draw quantiles are descriptive, not a statistical CI or new eval samples. This is explicitly not Kaggle hidden grouping, not a grouping classifier, not the .691 or an external validation.

No assign 28.73%, perfect pairs 29.36% (+0.63pp), 20% errors 29.20% (+0.46pp); noisy arm beats A on 43.3% of selections. Net individual prediction changes across repeated (not unique) draws: exact 855 rescues / 482 regressions, noisy 743 / 462. Preregistered +1pp and >90% positive draws fails. **STOP** hard pair assignment in this low-score regime; don't assume exact-group DEV improvements survive missed group membership. This does not rule out any particular validated strong model.

```json
{"n_source": 540, "groups": 30, "pairs_per_draw": 30, "draws": 1000, "AA": 10, "means": [0.2873415453083592, 0.29364159740790235, 0.29196616200225883], "exact_gain": 0.0063000520995435206, "noisy_gain": 0.004624616693899782, "noisy_pos_rate": 0.433, "noisy_quantiles": [-0.04166666666666663, 0.05149684873949576], "mean_collisions": 3.508, "exact_and_noisy_rescues": [855, 743], "exact_and_noisy_regressions": [482, 462], "gate": false, "elapsed": 27.97973012400007}
```

```python
"""1500 prereg: repeat reuse of exact prompt groups overstates value of decode.
Diagnostic A = no assignment on simulated two-row groups; D = enforce uniqueness
only on duplicate top-1 predictions, choose best constrained margin sum.
Compare D at correct membership versus same identical rows/pair sizes with 20%
pair misgrouping (3 disjoint swaps among 30 pairs). Only use official TRAIN DEV
prompt IDs for controlled grouping and truth only for scoring. 10 real A/A fits,
1000 fixed selections; require noisy paired gain >=1pp, >90% selection repeats
positive, else STOP investigation of hard two-row assignment. No Kaggle data/score.
"""
import json,time,numpy as np,pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupKFold
from sklearn.svm import LinearSVC
start=time.monotonic();df=pd.read_csv('train.csv');y=df.model.to_numpy();pg=df.prompt_id.to_numpy()
a,b=list(GroupKFold(5).split(df,y,pg))[0]; assert not set(pg[a])&set(pg[b])
f=TfidfVectorizer(analyzer='char',ngram_range=(3,5),max_features=16000,min_df=3,sublinear_tf=True)
x=f.fit_transform(df.text.iloc[a].fillna(""));z=f.transform(df.text.iloc[b].fillna(""))
def fit():return LinearSVC(C=1,dual=True,random_state=1330,max_iter=6000,tol=1e-4).fit(x,y[a])
m=fit();sc=m.decision_function(z)
for _ in range(9):assert np.array_equal(sc,fit().decision_function(z))
idx=np.argsort(-sc,axis=1)[:,:2]
lab=m.classes_; gold=np.searchsorted(lab,y[b]);rng=np.random.default_rng(1500)
groups=[np.flatnonzero(pg[b]==g) for g in np.unique(pg[b])]
def score(p,t):
 has=np.bincount(gold[t],minlength=len(lab)); got=np.bincount(gold[t],weights=(p==gold[t]),minlength=len(lab))
 return float(np.mean(got[has>0]/has[has>0]))
def decode(pairs):
 best=idx[pairs,0].copy(); cl=best[:,0]; both=cl==best[:,1]
 dr=sc[pairs,idx[pairs,0]]-sc[pairs,idx[pairs,1]]
 choose=(dr[:,0]>dr[:,1]).astype(int); ii=np.flatnonzero(both); j=choose[ii]
 best[ii,j]=idx[pairs[ii,j],1]
 return best
results=[]; ncl=0; rescue=[0,0];damage=[0,0]
for t in range(1000):
 pairs=np.array([rng.choice(g,2,replace=False) for g in groups]);q=pairs.copy()
 swaps=rng.choice(len(q),6,replace=False).reshape(-1,2)
 for i,j in swaps:q[i,1],q[j,1]=q[j,1],q[i,1]
 base=idx[pairs,0].ravel(); exact=decode(pairs).ravel(); wrong=decode(q).ravel()
 ids=pairs.ravel(); altids=q.ravel()
 results.append([score(base,ids),score(exact,ids),score(wrong,altids)])
 ncl+=int(np.sum(idx[pairs[:,0],0]==idx[pairs[:,1],0]))
 for i,(pr,rs) in enumerate([(exact,ids),(wrong,altids)]):
  ac=idx[rs,0]==gold[rs]; bc=pr==gold[rs]
  rescue[i]+=int(np.sum(~ac&bc));damage[i]+=int(np.sum(ac&~bc))
d=np.asarray(results); noisy=d[:,2]-d[:,0]
print(json.dumps(dict(n_source=len(b),groups=len(groups),pairs_per_draw=len(groups),draws=len(d),AA=10,
 means=d.mean(0).tolist(),exact_gain=float((d[:,1]-d[:,0]).mean()),noisy_gain=float(noisy.mean()),
 noisy_pos_rate=float(np.mean(noisy>0)),noisy_quantiles=np.quantile(noisy,[.025,.975]).tolist(),mean_collisions=ncl/len(d),
 exact_and_noisy_rescues=rescue,exact_and_noisy_regressions=damage,
 gate=bool(noisy.mean()>=.01 and np.mean(noisy>0)>.90),elapsed=time.monotonic()-start)))
```

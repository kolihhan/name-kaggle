# NTL CPU #60248: within-word vs across-word character features

2026-12-13 15:30 MYT, direct CPU. Historical official TRAIN 2,699 rows / 150 prompt groups / 18 labels, five prompt-disjoint GroupKFold folds; **not** independent data, .691, or leaderboard. A is char 3–5 TF-IDF/LinearSVC; B only changes analyzer to char_wb. The treatment removes across-word spans and adds analyzer word-boundary padding, so it does not isolate the effect of cross-word tokens alone. Predeclared +1pp pooled BA and ≥4/5 nonnegative folds for continuation. Exact deterministic A predictions in ten actual refits on first fold only; no separate resolution estimated on other four. Source SHA256 aa5324d997484295a327a2365f73dcf858766506812bebbfca11315835a841b8. Train CSV pinned to repo 6c9bd62cd4eb218d853e0f214ab4ee169d945972, SHA256 40a22ce8d88c5f46feb4637a099db815bef5f713ffe53e89dbe1b7b21de77707; Python local scikit-learn 1.8.0, single thread. No public predictions, labels, or model weights redistributed here.

**STOP** BA 29.5225% → 27.3378% (−2.1847pp), 162 correct rescues, 221 regressions, 4/5 folds down. Group-macro accuracy difference bootstrap 95% interval [−3.56,−0.81] pp (not BA CI; shared training folds and old-label domain limit inference). Combined fit+predict seconds per five folds 29.39→19.65, not enough reason to accept the loss. Keep the baseline representation; do not retune char_wb on this reused panel. Next prioritize a legally recoverable strong baseline and independent exact same-row evidence, instead of more sparse-feature tweaks; not started.

```jsonl
{"fold": 0, "n": 540, "scores": [0.2851851851851852, 0.2629629629629629], "aa": 10, "rescue": 30, "regress": 42, "seconds": [6.038887998000064, 3.9254263450000053]}
{"fold": 1, "n": 540, "scores": [0.2611111111111111, 0.26296296296296295], "aa": 0, "rescue": 32, "regress": 31, "seconds": [5.698368405999872, 3.9945917009999903]}
{"fold": 2, "n": 540, "scores": [0.29814814814814816, 0.26851851851851855], "aa": 0, "rescue": 35, "regress": 51, "seconds": [5.842183276000014, 4.3187520660001155]}
{"fold": 3, "n": 540, "scores": [0.30740740740740735, 0.29629629629629634], "aa": 0, "rescue": 40, "regress": 46, "seconds": [6.238719272000026, 3.6735322959998484]}
{"fold": 4, "n": 539, "scores": [0.3243295019157088, 0.27618135376756064], "aa": 0, "rescue": 25, "regress": 51, "seconds": [5.567464253000026, 3.7367485780000607]}
{"scores": [0.2952249565001243, 0.2733780760626398], "delta": -0.021846880437484506, "rescue": 162, "regress": 221, "group_mean_accuracy_diff_ci": [-0.03555555555555556, -0.00814814814814815], "groups": 150, "classes": 18, "fold_nonnegative": 1, "elapsed": 105.97619438399988, "fit_seconds": [29.385623205, 19.64905098600002], "gate": false}
```

```python
"""NTL #60248. Across-word char ngrams may get high weight from shared prompt
phrases, hurting recognition on unseen prompt groups. Change only analyzer,
char to char_wb, with ngram 3:5, 16k cap, identical C and folds. Score all
five legacy TRAIN folds (2,699 rows, 18 labels), paired, never fit on held-out
groups. First fold same-start refit A/A 10 actual repeats. Advance to a clean
dataset only if pooled BA improves >= .01 and at least 4 of 5 folds nonnegative;
otherwise don't replace char. Report per-fold rescues/regressions and timing.
Analytic old-data CPU proxy, not .691 or independent evidence."""
import time,json
import pandas as pd,numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import balanced_accuracy_score as ba
d=pd.read_csv('train.csv').fillna('')
x=d.text.to_numpy(); y=d.model.to_numpy(); groups=d.prompt_id.to_numpy()
def predict(analyzer,t,v):
    model=TfidfVectorizer(analyzer=analyzer,ngram_range=(3,5),max_features=16000,sublinear_tf=True,min_df=2,dtype=np.float64)
    return LinearSVC(C=1.,random_state=730,dual='auto').fit(model.fit_transform(x[t]),y[t]).predict(model.transform(x[v]))
start=time.monotonic(); out=[np.empty_like(y),np.empty_like(y)]; gains=[]; totals_t=np.zeros(2)
for i,(t,v) in enumerate(GroupKFold(5).split(x,y,groups)):
    assert not set(groups[t])&set(groups[v])
    s=time.monotonic(); a=predict('char',t,v); ta=time.monotonic()-s
    if i==0:
        for _ in range(10):assert np.array_equal(a,predict('char',t,v))
    s=time.monotonic(); b=predict('char_wb',t,v); tb=time.monotonic()-s
    ya,yb=a==y[v],b==y[v]; scores=[ba(y[v],p) for p in (a,b)]; gains.append(scores[1]-scores[0]); totals_t+=[ta,tb]
    for o,z in zip(out,(a,b)): o[v]=z
    print(json.dumps(dict(fold=i,n=len(v),scores=scores,aa=10 if i==0 else 0,rescue=int((~ya&yb).sum()),regress=int((ya&~yb).sum()),seconds=[ta,tb])))
scores=[ba(y,o) for o in out]; a,b=[o==y for o in out]; gd=[]
for g in sorted(set(groups)):
    s=groups==g; gd.append(float(np.mean((b.astype(float)-a)[s])))
rng=np.random.default_rng(730); ci=np.quantile(rng.choice(gd,(10000,len(gd)),replace=True).mean(axis=1),[.025,.975])
print(json.dumps(dict(scores=scores,delta=scores[1]-scores[0],rescue=int((~a&b).sum()),regress=int((a&~b).sum()),group_mean_accuracy_diff_ci=ci.tolist(),groups=len(gd),classes=len(set(y)),fold_nonnegative=sum(g>=0 for g in gains),elapsed=time.monotonic()-start,fit_seconds=totals_t.tolist(),gate=bool(scores[1]-scores[0]>=.01 and sum(g>=0 for g in gains)>=4))))
```

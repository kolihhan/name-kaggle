# MAABench two-sibling length-only negative control

[Same pinned data and frozen A](./ntl-20261213-maabench-sibling.md). Rule written before this run: full-text A must beat length-only B by >=8 pp in each of the same two evaluation sources to keep this as cross-source evidence beyond length. B changes the representation only to log character length and log word length, standardized on the same training data, identical labels and SVC. Same 900 evaluation rows and ranking. Published NC research-only data excluded from any submission or competition training.

```json
{
  "run": 8,
  "results": {
    "patent": {
      "n": 450,
      "full_A": 0.78,
      "length_only_B": 0.6466666666666666,
      "length_only_rescues": 41,
      "length_only_regressions": 101
    },
    "stackexchange": {
      "n": 450,
      "full_A": 0.62,
      "length_only_B": 0.5955555555555555,
      "length_only_rescues": 92,
      "length_only_regressions": 103
    }
  },
  "gate": "Signal beyond length supported only if full leads length-only by at least 0.08 across both sources; no evidence of cause or competitive transfer",
  "elapsed_s": 3.5200133360001473
}
```

Patent +13.33 pp full over length; StackExchange only +2.44 pp. Gate fails; do not promote as source-robust stylometry. This does not prove length causes all sizable differences, nor invalidate the Patent-specific result.

Replace code at `p=predict(aa);` in the original script with the following:

```python
from sklearn.preprocessing import StandardScaler
def lengthfeat(rows):
 return np.array([[np.log1p(len(t)),np.log1p(len(t.split()))] for t in rows])
f=StandardScaler(); X=f.fit_transform(lengthfeat(traintext)); model=LinearSVC(C=1,dual=False,random_state=230)
p=predict(aa)
q=model.fit(X,aa).predict(f.transform(lengthfeat(testtext)))
out={}
for i,name in enumerate(['patent','stackexchange']):
 sl=slice(450*i,450*(i+1));u=p[sl]==zz[sl];v=q[sl]==zz[sl]
 out[name]={'n':len(u),'full_A':float(u.mean()),'length_only_B':float(v.mean()),'length_only_rescues':int((v&~u).sum()),'length_only_regressions':int((~v&u).sum())}
print(json.dumps({'run':os.getpid(),'results':out,'gate':'Signal beyond length supported only if full leads length-only by at least 0.08 across both sources; no evidence of cause or competitive transfer','elapsed_s':time.monotonic()-start},indent=2))
```

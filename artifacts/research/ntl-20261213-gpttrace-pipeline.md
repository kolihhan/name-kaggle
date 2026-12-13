# GPTTrace source-isolated two-model pipeline diagnostic

[Publisher dataset revision 3f31325](https://huggingface.co/datasets/nakas/gpttrace-text-train/tree/3f31325869bfc5414c1e8c713a6a4fd75b3eebb7); permissive config only, literal manufacturer model tags, no vendor-output config, per-row licence restrictions retained and no raw texts redistributed. Results do not authenticate model-serving versions, missing original prompt UIDs preclude claiming prompt disjointness, and v5/v7 may differ in instructions and generation setup. This is only a proxy. No Kaggle submission or leaderboard test.

## Frozen protocol
Hypothesis: identity cues for the Qwen2.5-7B and Phi-4-mini pair survive transfer across different generation pipelines, not just source domains. In GPTTrace permissive, compare A training on v7 arXiv generator rows and B on v5 arXiv generator rows. Same two literal generators (no chained rewrites), 300 each per model/arm; same fixed word+char TF-IDF LinearSVC. Evaluate exactly the same held-out v7 Taskmaster and PIILO rows with source and duplicate isolation, 150 per model per source, stable hash selection. About 10 true A/A independent fits. Promote the dataset route for further mechanism study only if A and B both score >=0.65 on both sources and B is at most 5 percentage points below A on either; else stop and identify the failing source. This is a two-label older-model diagnostic, not full18, 0.691, or competition-facing training. No downloaded texts redistributed.

## Exit 0, CPU PID 9, MYT 2026-12-13 10:30 cycle

```json
{
  "run": 9,
  "split_results": {
    "Taskmaster": {
      "n": 300,
      "A": 0.5,
      "B": 0.5133333333333333,
      "rescue": 12,
      "regress": 8,
      "rates_by_class": [
        [
          1.0,
          0.0
        ],
        [
          0.9466666666666667,
          0.08
        ]
      ]
    },
    "PIILO": {
      "n": 300,
      "A": 0.6933333333333334,
      "B": 0.6033333333333334,
      "rescue": 26,
      "regress": 53,
      "rates_by_class": [
        [
          0.5466666666666666,
          0.84
        ],
        [
          0.22666666666666666,
          0.98
        ]
      ]
    }
  },
  "aa_agreement": 10,
  "data_sha": "bbdf445b450ce52daa66195ac04db06c46fdb7899f149797c4b520f401a14f2c",
  "available_unique_by_arm": {
    "('B', 0)": 665,
    "('A', 1)": 467,
    "('A', 0)": 481,
    "('B', 1)": 667,
    "('PIILO', 1)": 448,
    "('PIILO', 0)": 428,
    "('Taskmaster', 1)": 439,
    "('Taskmaster', 0)": 434
  },
  "decision": "STOP exact route",
  "elapsed_s": 35.33298537700102
}
```

Taskmaster: A predicted all rows as Qwen; the +4 net correct in B does not overcome its 8% Phi recall. PIILO: 26 rescues / 53 regressions and −9 pp. No promotion. The result isolates the bundled generation route as a factor, not a specific pipeline component.

## Reproduction

Python with numpy, scikit-learn and pyarrow 20.0.0. Verify the file SHA-256 from above; run on an authorized researcher machine with single-thread CPU settings and the public permissive train parquet named `gpttrace.parquet`.

```python
import collections,hashlib,json,re,time,sys,os
import numpy as np
import pyarrow.parquet as pq
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.svm import LinearSVC
start=time.monotonic()
file='gpttrace.parquet'
labels={'Qwen/Qwen2.5-7B-Instruct-AWQ':0,'microsoft/Phi-4-mini-instruct':1}
spec={('ai:arxiv','gpttrace-v7-data/train-formal-ai.parquet','CC0-1.0'):'A',('arxiv','gpttrace-prep-v5/pairs.parquet','CC0-1.0'):'B',('ai:taskmaster','gpttrace-v7-data/train-casual-ai.parquet','CC-BY-4.0'):'Taskmaster',('ai:piilo','gpttrace-v7-data/train-casual-ai.parquet','CC-BY-4.0'):'PIILO'}
bins=collections.defaultdict(dict); groups=collections.defaultdict(set)
for batch in pq.ParquetFile(file).iter_batches(batch_size=8192,columns=['source','generator','method','licence','label','from_dataset','text']):
    for r in batch.to_pylist():
        lab=labels.get(r['generator']); g=spec.get((r['source'],r['from_dataset'],r['licence']))
        if lab is None or not g or r['label']!=1 or r['method']: continue
        t=' '.join(r['text'].split())
        if len(t)<80:continue
        h=hashlib.sha256(t.casefold().encode()).hexdigest()
        bins[g,lab][h]=t
        groups[h].add((g,lab))
def pack(g,n):
    arr=[(t,lab,h) for lab in [0,1] for h,t in sorted(bins[g,lab].items()) if len(groups[h])==1]
    arr=[x for lab in [0,1] for x in [k for k in arr if k[1]==lab][:n]]
    assert len(arr)==n*2,(g,collections.Counter(x[1] for x in arr))
    return [x[0] for x in arr],np.array([x[1] for x in arr])
A=pack('A',300); B=pack('B',300); lm=[pack('Taskmaster',150),pack('PIILO',150)]
def predict(train):
    f=FeatureUnion([('c',TfidfVectorizer(analyzer='char',ngram_range=(3,5),min_df=2,max_features=30000,sublinear_tf=True)),('w',TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=15000,sublinear_tf=True))])
    X=f.fit_transform(train[0]); m=LinearSVC(C=1,random_state=9,dual=False)
    return m.fit(X,train[1]).predict(f.transform([t for rows,y in lm for t in rows]))
a=predict(A); aa=sum(np.array_equal(a,predict(A)) for _ in range(9))+1
assert aa==10
b=predict(B); g={}
for j, (name, (_,y)) in enumerate(zip(['Taskmaster','PIILO'],lm)):
    x=a[j*300:(j+1)*300]==y; z=b[j*300:(j+1)*300]==y
    g[name]={'n':int(x.size),'A':float(x.mean()),'B':float(z.mean()),'rescue':int((~x&z).sum()),'regress':int((x&~z).sum()),'rates_by_class':[[float(a1[y==lab].mean()) for lab in [0,1]] for a1 in [x,z]]}
ok=all(min(d['A'],d['B'])>=.65 and d['B']-d['A']>=-.05 for d in g.values())
print(json.dumps({'run':os.getpid(),'split_results':g,'aa_agreement':aa,'data_sha':hashlib.file_digest(open(file,'rb'),'sha256').hexdigest(),'available_unique_by_arm':{str(k):len(v) for k,v in bins.items()},'decision':'KEEP research proxy only' if ok else 'STOP exact route','elapsed_s':time.monotonic()-start},indent=2))
```

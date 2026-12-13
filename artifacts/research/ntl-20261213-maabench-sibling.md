# MAABench model-sibling discrimination (non-commercial research only)

[Dataset revision 1d92517](https://huggingface.co/datasets/ming9999/maabench/tree/1d92517f263cf56a75424fd4bcdae504dd9a7770), CC BY-NC 4.0. Respect upstream Llama terms. This compares publisher-reported model identifiers only. No claim of authenticated served version, no output or checkpoint redistribution, no competition-facing training or submission. Source IDs anchor the published seed documents; this is not a .691 or full 18-label validation.

## Frozen protocol
Research-only, no prize or submission use, no raw text/model export. Test near-sibling identifiability on MAABench CC-BY-NC-4.0 using only publisher-labeled Llama-3.1-70B and Llama-3.3-70B texts. Hypothesis: model identity retains measurable signal outside training domains when within each seed both versions answered the same source. Same fixed sparse classifier, same matched 480 training seed pairs across academic/comment/news/wiki. A actual labels vs B independently swap same-prompt labels within training seeds, balanced exact deterministic flips per domain. Evaluate identical 225 matched seeds each in patents and StackExchange, unseen sources and disjoint by seed and normalized cross-arm text hash; ten independent deterministic A refits. Pursue only if A >=0.60 in each source and exceeds shuffled A/B control B by at least .08 in each. If no, retire this measurement route, not all sibling classification. No .691 comparison.

## CPU PID 11, exit 0
```json
{
  "run": 11,
  "input_sha256": {
    "maabench_version.jsonl": "1cab8bb8e1e141d4c2e675f1edefd6416012ec6865cfe001b937aacc0e80925c",
    "maabench_joint.jsonl": "285a1576718ffcdbd3093d957670173bcfad27fe75db6e11d18297cecaa07f48"
  },
  "results": {
    "patent": {
      "n": 450,
      "true": 0.78,
      "shuffled": 0.5066666666666667,
      "rescues": 160,
      "regressions": 37,
      "true_recall": [
        0.6577777777777778,
        0.9022222222222223
      ]
    },
    "stackexchange": {
      "n": 450,
      "true": 0.62,
      "shuffled": 0.45111111111111113,
      "rescues": 161,
      "regressions": 85,
      "true_recall": [
        0.8044444444444444,
        0.43555555555555553
      ]
    }
  },
  "aa_fit_agreement": 10,
  "decision": "KEEP mechanism only",
  "elapsed_s": 35.41850860599993
}
```

The preregistered two-domain signal threshold passed, but recall for Llama 3.3 on StackExchange was only 43.56%. The available dataset supports a research-only signal and does not establish cross-provider transfer; consider checking whether document length can explain the apparent signal before another qualitative claim.

## Reproduction
Download only the two pinned benchmark files for permitted non-commercial research, verify SHA-256, and run Python with NumPy and scikit-learn on CPU. The script selects only the two Llama siblings and outputs metrics, not texts.
```python
import json,hashlib,re,collections,statistics,time,os
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.svm import LinearSVC
def h(t):return hashlib.sha256(t.encode()).hexdigest()
start=time.monotonic()
def load(path):
 d=collections.defaultdict(dict)
 for s in open(path):
    r=json.loads(s)
    if r['source']!='llama' or r['role'] not in ['test-1','test-2']:continue
    num=['test-1','test-2'].index(r['role'])
    expect=['Llama-3.1-70B-Instruct','Llama-3.3-70B-Instruct'][num].casefold()
    assert expect in r['model'].casefold(),r['model']
    d[(r['domain'],r['seed_id'])][num]=' '.join(r['text'].split())
 return {k:a for k,a in d.items() if set(a)=={0,1} and a[0].casefold()!=a[1].casefold()}
names=['maabench_version.jsonl','maabench_joint.jsonl'];a,b=[load(f) for f in names]
assert not a.keys() & b.keys()
touched={h(t.casefold()) for k,r in b.items() for t in r.values()}
def select(d,domain,n,exclude):
 keys=sorted([k for k,v in d.items() if k[0]==domain and all(h(t.casefold()) not in exclude for t in v.values())],key=lambda k:h('seed1100:' + k[1]))
 assert len(keys)>=n,(domain,len(keys))
 return [d[k] for k in keys[:n]]
train=[select(a,dom,120,touched) for dom in ['academic','comment','news','wiki']]
test=[select(b,dom,225,set()) for dom in ['patent','stackexchange']]
traintext=[r[i] for grp in train for r in grp for i in (0,1)]
testtext=[r[i] for grp in test for r in grp for i in (0,1)]
aa=np.tile([0,1],sum(map(len,train))); zz=np.tile([0,1],sum(map(len,test)))
bb=aa.copy()
for group in range(4):
 for k in sorted(range(120),key=lambda q:h(f'true-v-flip:{group}:{q}'))[:60]:
    j=2*(group*120+k);bb[j:j+2]=[1,0]
def predict(Y):
 f=FeatureUnion([('w',TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=12000)),('c',TfidfVectorizer(analyzer='char',ngram_range=(3,5),min_df=2,max_features=25000))])
 M=f.fit_transform(traintext); model=LinearSVC(C=1,dual=False,random_state=230)
 return model.fit(M,Y).predict(f.transform(testtext))
p=predict(aa); repeats=sum(np.array_equal(p,predict(aa)) for _ in range(9))+1
q=predict(bb)
out={}
for i,name in enumerate(['patent','stackexchange']):
 sl=slice(450*i,450*(i+1));u=p[sl]==zz[sl];v=q[sl]==zz[sl]
 out[name]={'n':len(u),'true':float(u.mean()),'shuffled':float(v.mean()),'rescues':int((u&~v).sum()),'regressions':int((~u&v).sum()),'true_recall':[float(u[::2].mean()),float(u[1::2].mean())]}
print(json.dumps({'run':os.getpid(),'input_sha256':{f:hashlib.file_digest(open(f,'rb'),'sha256').hexdigest() for f in names},'results':out,'aa_fit_agreement':repeats,'decision':'KEEP mechanism only' if repeats==10 and all(r['true']>=.6 and r['true']-r['shuffled']>=.08 for r in out.values()) else 'STOP','elapsed_s':time.monotonic()-start},indent=2))
```

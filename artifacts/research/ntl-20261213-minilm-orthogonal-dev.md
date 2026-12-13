# NTL 14:30 CPU: add frozen MiniLM features to char SVM

Run #33709; one change adds a frozen dense passage vector to train-only char TF-IDF, same fixed C, grouped fold, and labels. Historical official TRAIN 2159 fit / 540 DEV / 30 evaluation prompts, 18 labels, no train/evaluation group overlap. 10 A/A refits matched. [MiniLM release](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) Apache-2.0, revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, published AVX2 INT8 ONNX, mean pool with pad mask, max 128 wordpieces, CPU local only. Each TF-IDF and dense block has unit norm; B concatenation changes whole-vector norm/effective regularization in addition to information, so this rules out this exact concatenation, not all embeddings. No Kaggle .691 comparison, no sample uploads/no scored submission.

A 28.33%→B 24.26% (−4.07pp; cluster 95% CI −7.04 to −1.11pp), 44 rescues / 66 regressions; 68.2s wall. **STOP** under prereg +2pp / positive CI. Do not tune this fusion on the spent DEV fold; use a materially new external evaluation/reference source before another semantic fusion attempt.

```
b941bf19f1f1283680f449fa6a7336bb5600bdcd5f84d10ddc5cd72218a0fd21  encode.onnx
be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037  tokenizer.json
40a22ce8d88c5f46feb4637a099db815bef5f713ffe53e89dbe1b7b21de77707  train.csv
```

```json
{"rows":540,"train":2159,"groups":30,"AA":10,"A":0.2833333333333334,"B":0.24259259259259258,"rescues":44,"regressions":66,"CI":[-0.0703703703703703,-0.011111111111111127],"gate":false,"elapsed":68.16969268499997}
```

```python
"""1430 prereg: char scores missed the correct top two in most DEV failures.
Add one frozen MiniLM embedding view to char TF-IDF (equal L2 block weights,
fixed C, same historical TRAIN groups). A char alone; B char + frozen mean-pooled
MiniLM from pinned public ONNX. No supervised model fit to DEV. +2pp and positive
paired group CI to keep, otherwise stop. 180s cap; .691 not available.
"""
import json,time,os
import numpy as np,pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupKFold
from sklearn.svm import LinearSVC
from sklearn.metrics import balanced_accuracy_score
from scipy.sparse import hstack,csr_matrix
from tokenizers import Tokenizer
import onnxruntime as ort
start=time.monotonic(); df=pd.read_csv('train.csv')
y=df.model.to_numpy(); pg=df.prompt_id.to_numpy(); a,b=list(GroupKFold(5).split(df,y,pg))[0]
assert not set(pg[a])&set(pg[b]); texts=df.text.fillna("")
v=TfidfVectorizer(analyzer='char',ngram_range=(3,5),max_features=16000,min_df=3,sublinear_tf=True)
x=v.fit_transform(texts.iloc[a]); z=v.transform(texts.iloc[b])
def f(q):return LinearSVC(C=1,dual=True,random_state=1330,max_iter=6000,tol=1e-4).fit(q,y[a])
model=f(x); A=model.predict(z)
for _ in range(9): assert np.array_equal(f(x).predict(z),A)
tok=Tokenizer.from_file('tokenizer.json'); tok.enable_truncation(max_length=128);tok.enable_padding()
opt=ort.SessionOptions();opt.intra_op_num_threads=2;opt.inter_op_num_threads=1
sess=ort.InferenceSession('encode.onnx',sess_options=opt,providers=['CPUExecutionProvider'])
names={i.name for i in sess.get_inputs()}
def embed(ts):
 vec=[]
 for i in range(0,len(ts),32):
  enc=tok.encode_batch(ts.iloc[i:i+32].tolist())
  feed={key:np.asarray([getattr(e,attr) for e in enc],dtype=np.int64) for key,attr in [('input_ids','ids'),('attention_mask','attention_mask'),('token_type_ids','type_ids')] if key in names}
  out=sess.run(None,feed)[0]
  assert out.ndim==3 and out.shape[-1]==384
  mask=feed['attention_mask'][...,None]
  pool=(out*mask).sum(axis=1)/np.maximum(mask.sum(axis=1),1)
  vec.append(pool/np.maximum(np.linalg.norm(pool,axis=1,keepdims=True),1e-9))
 return csr_matrix(np.vstack(vec))
e=embed(texts.iloc[a]); ez=embed(texts.iloc[b])
X=hstack([x,e],format="csr"); Z=hstack([z,ez],format="csr")
new=f(X); B=new.predict(Z)
yt=y[b]; ac=A==yt; bc=B==yt
gg=np.unique(pg[b]); rng=np.random.default_rng(1430); ds=[]
for _ in range(2000):
 i=np.concatenate([np.flatnonzero(pg[b]==k) for k in rng.choice(gg,len(gg),replace=True)])
 ds.append(balanced_accuracy_score(yt[i],B[i])-balanced_accuracy_score(yt[i],A[i]))
aa=balanced_accuracy_score(yt,A); bb=balanced_accuracy_score(yt,B); ci=np.quantile(ds,[.025,.975])
print(json.dumps(dict(rows=len(b),train=len(a),groups=len(gg),AA=10,A=aa,B=bb,
 rescues=int(np.sum(~ac&bc)),regressions=int(np.sum(ac&~bc)),CI=ci.tolist(),gate=bool(bb-aa>=.02 and ci[0]>0),elapsed=time.monotonic()-start)))
```

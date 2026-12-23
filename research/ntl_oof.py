"""Private offline DEV only. python ntl_oof.py train.csv /path/to/Qwen3-4B-Base private.npz
Run --self-test with numpy, pandas, sklearn. Real extraction also requires torch and transformers.
No NTL adapter, fitted feature bank, external predictions or prompt IDs as features.
"""
import hashlib
import json
import sys
import tempfile
import time
from threadpoolctl import threadpool_limits
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, log_loss, confusion_matrix
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer

TRAIN = '40a22ce8d88c5f46feb4637a099db815bef5f713ffe53e89dbe1b7b21de77707'
SPLIT = 'bf6f47bfaeebdf817a1f7972b54deabbe5e54fb087c77753b6361970d0c9ee0d'
# Qwen3-4B-Base revision 906bfd4b4dc7f14ee4320094d8b41684abff8539
SHARDS = ['4c807e2503d68ae373d508689d00a41f4b33f33c2536da97ab81a20caddc1241',
          'f4707585548b2fc75a6b1d732e8465c62040a8699903c32850781beeb9b27826',
          'c7b1aa8fb672de2e00423c99876926022e50b18d4f0d140670788510a27f9965']


def require(ok, message):
    if not ok:
        raise ValueError(message)


def split(d):
    require(d.id.is_unique and not d[['id','model','prompt_id','text']].isna().any().any(), 'bad rows')
    f = np.full(len(d), -1)
    for i, (tr, va) in enumerate(GroupKFold(5).split(d, d.model, d.prompt_id)):
        require(set(d.prompt_id.iloc[tr]).isdisjoint(d.prompt_id.iloc[va]), 'prompt overlap')
        require((f[va] == -1).all(), 'duplicate validation')
        f[va] = i
    require((f >= 0).all(), 'missing validation')
    return f


def extract(root, texts):
    import torch
    from transformers import AutoModel, AutoTokenizer
    require(not list(root.glob('adapter*')) and len(list(root.glob('*.safetensors'))) == 3, 'unexpected model')
    for i, expected in enumerate(SHARDS, 1):
        with (root / f'model-{i:05d}-of-00003.safetensors').open('rb') as handle:
            require(hashlib.file_digest(handle, 'sha256').hexdigest() == expected, 'wrong checkpoint')
    require(torch.cuda.is_available(), 'need GPU for first extraction')
    tok = AutoTokenizer.from_pretrained(root, local_files_only=True, trust_remote_code=False)
    tok.padding_side = 'right'
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModel.from_pretrained(root, local_files_only=True, trust_remote_code=False,
                                      torch_dtype=torch.float16, use_safetensors=True, device_map={'':0}).eval()
    require(model.config.model_type == 'qwen3' and len(model.layers) == 36, 'wrong architecture')
    # Collect two final-position vectors without retaining all hidden states.
    cache = {}
    def capture(_, __, output):
        h = output[0] if isinstance(output, tuple) else output
        cache['mid'] = h[idx, ends].float()
    hook = model.layers[17].register_forward_hook(capture)
    rows = []
    try:
        with torch.inference_mode():
            order = np.argsort(texts.str.len().to_numpy(), kind='stable')
            for start in range(0,len(order),8):
                inputs = tok(texts.iloc[order[start:start+8]].tolist(), return_tensors='pt',
                             truncation=True, max_length=512, padding=True).to('cuda')
                ends = inputs['attention_mask'].sum(1)-1
                idx = torch.arange(len(ends), device='cuda')
                last = model(**inputs, use_cache=False).last_hidden_state[idx,ends].float()
                pair = torch.stack([cache.pop('mid'), last], dim=1)
                rows.append(torch.nn.functional.normalize(pair,dim=2).cpu().numpy())
    finally:
        hook.remove()
    return np.concatenate(rows)[np.argsort(order)]


def predict(x, y, folds):
    k = len(np.unique(y))
    p = np.full((len(y), k), np.nan)
    for i in range(5):
        va = folds == i
        require(va.any() and len(np.unique(y[~va])) == k, 'bad fold')
        clf = make_pipeline(Normalizer(), LogisticRegression(C=10, max_iter=1000, tol=1e-6))
        clf.fit(x[~va], y[~va])
        require(clf[-1].n_iter_.max() < 1000, 'fit failed to converge')
        p[va] = clf.predict_proba(x[va])
    require(np.isfinite(p).all() and np.allclose(p.sum(1), 1), 'invalid probabilities')
    return p


def metrics(y, p):
    rank = 1 + np.argmax(np.argsort(-p, axis=1, kind='stable') == y[:,None], axis=1)
    return dict(ba=float(balanced_accuracy_score(y, p.argmax(1))), nll=float(log_loss(y,p)),
                topk=[float(np.mean(rank <= k)) for k in [1,2,3,5]])


def paired(y, groups, a, b):
    # Recompute class denominators in each paired prompt bootstrap sample.
    g, gi = np.unique(groups, return_inverse=True)
    n = np.zeros((len(g), a.shape[1]))
    change = np.zeros_like(n)
    win, old = b.argmax(1) == y, a.argmax(1) == y
    np.add.at(n, (gi,y), 1)
    np.add.at(change, (gi,y), win.astype(int)-old.astype(int))
    weights = np.random.default_rng(20261223).multinomial(len(g), np.ones(len(g))/len(g), 4000)
    denominators = weights @ n
    valid = (denominators > 0).all(axis=1)
    require(valid.any(), 'no complete bootstrap replicates')
    weights, denominators = weights[valid], denominators[valid]
    delta = ((weights @ change)/denominators).mean(1)
    return dict(valid_draws=int(valid.sum()), skipped=int((~valid).sum()), rescues=int((win & ~old).sum()), regressions=int((old & ~win).sum()),
                delta_ba=float((change.sum(0)/n.sum(0)).mean()),
                ci95=np.quantile(delta,[.025,.975]).tolist())


def evaluate(d, f, features):
    labels, y = np.unique(d.model.to_numpy(dtype=str), return_inverse=True)
    require(features.shape[:2] == (len(d),2), 'feature shape')
    a = predict(features[:,1], y, f)
    b = predict(features.reshape(len(y),-1), y, f)
    report = dict(last=metrics(y,a), multi=metrics(y,b), paired=paired(y,d.prompt_id,a,b))
    report['fold_ba_delta'] = [metrics(y[f==i],b[f==i])['ba']-metrics(y[f==i],a[f==i])['ba']
                               for i in range(5)]
    return report, dict(id=d.id.to_numpy(dtype=str), prompt=d.prompt_id.to_numpy(dtype=str),
                        labels=labels, truth=y, fold=f, last=a, multi=b,
                        last_cm=confusion_matrix(y,a.argmax(1)), multi_cm=confusion_matrix(y,b.argmax(1)))


def cached(path, d, f, compute):
    ids = d.id.to_numpy(dtype=str)
    spec = json.dumps([TRAIN,SPLIT,SHARDS,'raw512-last-token-l2-depth18-final-fp16-v1'])
    if not path.exists():
        x = compute()
        require(x.shape==(len(d),2,2560) and np.isfinite(x).all(), 'bad extraction')
        with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as tmp:
            np.savez(tmp, id=ids, fold=f, features=x, spec=spec)
        Path(tmp.name).replace(path)
    with np.load(path, allow_pickle=False) as src:
        require(src['spec'].item()==spec and np.array_equal(src['id'],ids)
                and np.array_equal(src['fold'],f), 'cache provenance or ID mismatch')
        x = src['features']
        require(x.shape==(len(d),2,2560) and np.isfinite(x).all() and
                np.allclose(np.linalg.norm(x,axis=-1),1,atol=1e-4),'invalid cache vectors')
        return x


def self_test():
    rng = np.random.default_rng(12)
    d = pd.DataFrame(dict(id=np.arange(2700), prompt_id=np.repeat(np.arange(150),18),
                          model=np.tile(np.arange(18),150), text='fixture')).iloc[:-1].copy()
    f = split(d)
    x = rng.normal(size=(len(d),2,8))
    report, data = evaluate(d,f,x)
    a, b, y = data['last'], data['multi'], data['truth']
    require(np.isclose(report['paired']['delta_ba'],report['multi']['ba']-report['last']['ba']), 'BA')
    require(paired(y,d.prompt_id,a,a)['ci95'] == [0.,0.], 'null')
    altered = y.copy()
    altered[f==0] = (altered[f==0]+1)%18
    require(np.allclose(predict(x[:,1],altered,f)[f==0],a[f==0]), 'label leakage')
    require(data['multi_cm'].sum()==2699 and np.isfinite(b).all(), 'coverage')
    rare = np.array([0,0,0,1])
    probs = np.eye(2)[rare]
    check = paired(rare,np.arange(4),probs,probs)
    require(0 < check['skipped'] < 4000 and check['ci95']==[0.,0.], 'absent class')
    with tempfile.TemporaryDirectory() as t:
        path = Path(t)/'cache.npz'
        v = np.zeros((4,2,2560),dtype=np.float32)
        v[:,:,0] = 1
        cached(path,d.iloc[:4],f[:4],lambda:v)
        require(np.array_equal(v,cached(path,d.iloc[:4],f[:4],None)), 'cache replay')
        try:
            cached(path,d.iloc[:4][::-1],f[:4],None)
        except ValueError:
            pass
        else:
            raise AssertionError('accepted shuffled ids')
    print('Synthetic only: fold isolation, pooled BA, paired null and coverage passed')


if __name__ == '__main__':
    if sys.argv[1:] == ['--self-test']:
        self_test()
    else:
        train, root, out = map(Path,sys.argv[1:])
        require(not out.exists() and hashlib.sha256(train.read_bytes()).hexdigest()==TRAIN, 'output exists or wrong train')
        d = pd.read_csv(train).sort_values('id').reset_index(drop=True)
        f = split(d)
        rows = '\n'.join(f'{r.id},{r.prompt_id},{r.model},{i}' for r,i in zip(d.itertuples(),f))
        require(hashlib.sha256(rows.encode()).hexdigest()==SPLIT, 'split drift')
        started = time.monotonic()
        cache_file = out.with_name('ntl63_features.npz')
        features = cached(cache_file,d,f,lambda:extract(root,d.text))
        with threadpool_limits(limits=2):
            report, data = evaluate(d, f, features)
        report['seconds'] = round(time.monotonic()-started,2)
        report['cache_bytes'] = cache_file.stat().st_size
        report['cache_sha256'] = hashlib.sha256(cache_file.read_bytes()).hexdigest()
        require(report['paired']['valid_draws'] >= 3800, 'insufficient full support')
        with out.open('xb') as handle:
            np.savez_compressed(handle, **data)
        with np.load(out,allow_pickle=False) as saved:
            require(np.array_equal(saved['id'],data['id']) and
                    metrics(saved['truth'],saved['multi'])==report['multi'], 'OOF replay')
        print('NTL63_RESULT '+json.dumps(report),flush=True)

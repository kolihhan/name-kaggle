"""Single historical DEV contrast. Keep if B gains .025 BA and paired CI excludes zero."""
from collections import Counter, defaultdict
import json
from time import perf_counter

import numpy as np
from ntl_dev_sibling_screen import (
    FeatureUnion, GroupKFold, LinearSVC, TfidfVectorizer,
    balanced_accuracy_score, make_pipeline, pd, threadpool_limits,
)


def main():
    start = perf_counter()
    data = pd.read_csv("data/train.csv")
    ti, ei = list(GroupKFold(5).split(data, groups=data.prompt_id))[1]
    train, held = data.iloc[ti], data.iloc[ei]
    assert not set(train.prompt_id) & set(held.prompt_id)
    analyzer = TfidfVectorizer(ngram_range=(1, 2)).build_analyzer()
    docs, groups = Counter(), defaultdict(set)
    for text, prompt in zip(train.text, train.prompt_id):
        for term in set(analyzer(text)):
            docs[term] += 1
            groups[term].add(prompt)
    pool = [term for term, count in docs.items() if count >= 2]
    vocabs = [sorted(pool, key=lambda term: (-support(term), term))[:10000]
              for support in (docs.__getitem__, lambda term: len(groups[term]))]
    assert all(len(vocab) == 10000 for vocab in vocabs)
    preds = []
    for vocab in vocabs:
        model = make_pipeline(FeatureUnion([
            ("char", TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=3)),
            ("word", TfidfVectorizer(ngram_range=(1, 2), vocabulary=vocab)),
        ]), LinearSVC(C=1, dual=True, random_state=0))
        preds.append(model.fit(train.text, train.model).predict(held.text))
    labels, y = np.unique(held.model, return_inverse=True)
    assert len(labels) == 18
    a, b = [balanced_accuracy_score(held.model, pred) for pred in preds]
    ac, bc = [pred == held.model.to_numpy() for pred in preds]
    effect = bc.astype(int) - ac
    blocks = [np.flatnonzero(held.prompt_id.to_numpy() == key) for key in sorted(held.prompt_id.unique())]
    rng = np.random.default_rng(112)
    draws = []
    for _ in range(2000):
        ix = np.concatenate([blocks[i] for i in rng.integers(len(blocks), size=len(blocks))])
        count = np.bincount(y[ix], minlength=18)
        if count.min() > 0:
            draws.append(np.mean(np.bincount(y[ix], weights=effect[ix], minlength=18)/count))
    lo, hi = np.quantile(draws, [.025, .975])
    print(json.dumps(dict(a=a, b=b, delta=b-a, ci95=[lo, hi], rows=len(held), prompts=len(blocks),
                          train_rows=len(train), vocabulary_shared=len(set(vocabs[0]) & set(vocabs[1])),
                          rescues=int((~ac & bc).sum()), regressions=int((ac & ~bc).sum()),
                          decision="KEEP" if b-a >= .025 and lo > 0 else "STOP",
                          elapsed_seconds=perf_counter()-start)))


if __name__ == "__main__":
    with threadpool_limits(1):
        main()

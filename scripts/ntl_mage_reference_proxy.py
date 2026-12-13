"""Source-disjoint top-two author reference test on publisher-labeled MAGE."""
import json
import sys
from time import perf_counter

import numpy as np
from sklearn.preprocessing import normalize
from ntl_dev_sibling_screen import TfidfVectorizer, fit, pd, threadpool_limits

FIT, REF, EVAL = ("hswag", "xsum"), ("cmv", "wp"), ("sci_gen", "yelp")


def main(path):
    start = perf_counter()
    raw = pd.read_csv(path)
    data = raw[raw.label == 0].copy()
    data[["source", "model"]] = data.src.str.extract(r"^(.+?)_machine_continuation_(.+)$")
    data = data.dropna(subset=["source", "model", "text"])
    data = data[data.source.isin(FIT + REF + EVAL)]
    data = data.assign(text=data.text.str[:1600]).drop_duplicates("text", keep=False)
    counts = data.groupby(["model", "source"]).size().unstack(fill_value=0)
    eligible = counts.loc[:, FIT + REF + EVAL].min(axis=1)
    labels = sorted(eligible[eligible >= 35].index)[:8]
    assert len(labels) == 8, f"Only {len(labels)} eligible models"
    data = data[data.model.isin(labels)]

    def take(sources, n):
        return data[data.source.isin(sources)].groupby(["source", "model"]).sample(n, random_state=191)

    train, refs, test = take(FIT, 35), take(REF, 20), take(EVAL, 35)
    baseline = fit(train)
    assert set(baseline.classes_) == set(labels)
    z = baseline.decision_function(test.text)
    order = np.argsort(z, axis=1)[:, -2:]
    a = order[:, 1]
    vec = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=3)
    vec.fit(train.text)
    rx, tx = vec.transform(refs.text), vec.transform(test.text)
    shuffled = refs.model.to_numpy().copy()
    rng = np.random.default_rng(191)
    for src in REF:
        mask = refs.source.to_numpy() == src
        shuffled[mask] = rng.permutation(shuffled[mask])

    def verify(names):
        centroids = normalize(np.vstack([
            np.asarray(rx[names == label].mean(axis=0)).ravel() for label in baseline.classes_
        ]))
        similarity = np.asarray(tx @ centroids.T)
        values = np.take_along_axis(z + .50 * similarity, order, axis=1)
        return order[np.arange(len(test)), values.argmax(axis=1)]

    b, c = verify(refs.model.to_numpy()), verify(shuffled)
    y = np.searchsorted(baseline.classes_, test.model.to_numpy())
    ac, bc, cc = a == y, b == y, c == y
    out = {}
    for src in EVAL:
        mask = test.source.to_numpy() == src
        out[src] = dict(rows=int(mask.sum()), a=float(ac[mask].mean()), b=float(bc[mask].mean()),
                        c=float(cc[mask].mean()), rescues=int((mask & ~ac & bc).sum()),
                        regressions=int((mask & ac & ~bc).sum()))
    keep = (bc.mean()-ac.mean() >= .02 and bc.mean()-cc.mean() >= .02
            and all(r["b"]-r["a"] >= -.01 for r in out.values()))
    print(json.dumps(dict(labels=labels, train=len(train), references=len(refs),
                          results=out, pooled=[float(v.mean()) for v in (ac, bc, cc)],
                          decision="KEEP" if keep else "STOP", seconds=perf_counter()-start)))


if __name__ == "__main__":
    with threadpool_limits(1):
        main(sys.argv[1])

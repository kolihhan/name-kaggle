"""Fixed three-model RAID genre screen, changing only word-view digits."""
import json
import re
import sys
from time import perf_counter

import numpy as np
from ntl_dev_sibling_screen import (
    FeatureUnion, LinearSVC, TfidfVectorizer, balanced_accuracy_score,
    make_pipeline, pd, threadpool_limits,
)

MODELS = ("chatgpt", "gpt4", "llama-chat")
TRAIN = ("books", "news")
EVAL = ("recipes", "reviews")


def main(path):
    start = perf_counter()
    pieces = []
    for chunk in pd.read_csv(path, usecols=["source_id", "model", "decoding",
                         "repetition_penalty", "domain", "generation"], chunksize=20000):
        pieces.append(chunk[chunk.model.isin(MODELS) & chunk.domain.isin(TRAIN + EVAL)
                            & (chunk.decoding == "sampling")
                            & (chunk.repetition_penalty.astype(str).str.lower() == "no")])
    data = pd.concat(pieces).dropna(subset=["source_id", "generation"])
    sets = {}
    for domain in TRAIN + EVAL:
        rows = data[data.domain == domain].drop_duplicates(["source_id", "model"])
        counts = rows.groupby("source_id").model.nunique()
        n = 80 if domain in TRAIN else 50
        ids = sorted(counts[counts == len(MODELS)].index)[:n]
        assert len(ids) == n, (domain, len(ids))
        sets[domain] = rows[rows.source_id.isin(ids)].sort_values(["source_id", "model"])
    train = pd.concat([sets[name] for name in TRAIN])
    test = pd.concat([sets[name] for name in EVAL])
    assert not set(train.source_id) & set(test.source_id)
    assert not set(train.generation) & set(test.generation)
    x, t = train.generation.str[:1600], test.generation.str[:1600]

    def fit(normalize):
        prep = (lambda text: re.sub(r"\d+", "0", text.lower())) if normalize else None
        return make_pipeline(FeatureUnion([
            ("char", TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=3)),
            ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, preprocessor=prep)),
        ]), LinearSVC(C=1, dual=True, random_state=0)).fit(x, train.model).predict(t)

    a = fit(False)
    aa = [int(np.sum(a != fit(False))) for _ in range(9)]
    b = fit(True)
    result = {}
    for domain in EVAL:
        mask = test.domain.to_numpy() == domain
        y = test.model.to_numpy()[mask]
        a0, b0 = a[mask], b[mask]
        ba, bb = [balanced_accuracy_score(y, p) for p in (a0, b0)]
        changes = {label: float(((b0 == label)[y == label]).mean() -
                                ((a0 == label)[y == label]).mean()) for label in MODELS}
        result[domain] = dict(rows=len(y), a=ba, b=bb, delta=bb-ba, recalls=changes,
                              rescues=int(((a0 != y) & (b0 == y)).sum()),
                              regressions=int(((a0 == y) & (b0 != y)).sum()))
    keep = not any(aa) and all(r["delta"] >= .01 and min(r["recalls"].values()) >= -.020000001
                               for r in result.values())
    print(json.dumps(dict(train=len(train), results=result, aa=aa,
                          decision="KEEP" if keep else "STOP", seconds=perf_counter()-start)))


if __name__ == "__main__":
    with threadpool_limits(1):
        main(sys.argv[1])

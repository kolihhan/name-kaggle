"""Fixed SemEval five-model screen: add a word-shape channel without masking words."""
import json
from pathlib import Path
import re
import sys
from time import perf_counter

from ntl_dev_sibling_screen import (
    FeatureUnion, LinearSVC, TfidfVectorizer, balanced_accuracy_score,
    make_pipeline, pd, threadpool_limits,
)


def shape(text):
    return " ".join("".join(re.sub(r"(.)\1+", r"\1", "".join(
        "X" if c.isupper() else "x" if c.islower() else "d" if c.isdigit() else c
        for c in term))) for term in text.split())


def classify(train, held, auxiliary):
    views = [
        ("char", TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=3,
                                 max_features=60000)),
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=60000)),
    ]
    if auxiliary:
        views.append(("shape", TfidfVectorizer(preprocessor=shape, token_pattern=r"\S+",
                                               ngram_range=(1, 3), min_df=3, max_features=10000)))
    weights = {"shape": .25} if auxiliary else None
    model = make_pipeline(FeatureUnion(views, transformer_weights=weights),
                          LinearSVC(C=1, dual=True, random_state=0))
    return model.fit(train.text, train.model).predict(held.text)


def main(root):
    start = perf_counter()
    raw, dev = (pd.read_parquet(root / f"{name}.parquet") for name in ("train", "dev"))
    raw, dev = raw[raw.model != "human"], dev[dev.model != "human"]
    train = raw[raw.source != "reddit"].groupby(["source", "model"]).sample(180, random_state=19)
    reddit = raw[raw.source == "reddit"].groupby("model").sample(400, random_state=19)
    held = pd.concat([dev, reddit], ignore_index=True)
    assert len(train) == 2700 and len(dev) == 2500 and len(reddit) == 2000
    assert not set(train.source) & set(held.source)
    assert not set(train.text) & set(held.text)
    train = train.assign(text=train.text.str[:2500])
    held = held.assign(text=held.text.str[:2500])
    a = classify(train, held, False)
    repeat = classify(train, held, False)
    b = classify(train, held, True)
    result = {}
    for name in ("peerread", "reddit"):
        mask = held.source.to_numpy() == name
        y = held.model.to_numpy()[mask]
        pa, pb = a[mask], b[mask]
        ba, bb = [balanced_accuracy_score(y, guess) for guess in (pa, pb)]
        classes = {label: float((pb[y == label] == label).mean() -
                               (pa[y == label] == label).mean()) for label in sorted(set(y))}
        result[name] = dict(rows=len(y), a=ba, b=bb, delta=bb-ba, recall_delta=classes,
                            rescues=int(((pa != y) & (pb == y)).sum()),
                            regressions=int(((pa == y) & (pb != y)).sum()))
    aa = int((a != repeat).sum())
    keep = aa == 0 and all(row["delta"] >= .01 and row["recall_delta"]["chatGPT"] >= -.02
                           for row in result.values())
    print(json.dumps(dict(train=len(train), aa_row_disagreements=aa, results=result,
                          decision="KEEP_FOR_NEW_SOURCE" if keep else "STOP",
                          elapsed_seconds=perf_counter()-start)))


if __name__ == "__main__":
    with threadpool_limits(1):
        main(Path(sys.argv[1]))

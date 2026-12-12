"""Frozen CPU DEV screen: specialize only after the baseline picks a family."""
import json
from pathlib import Path
import sys
from time import perf_counter

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits


def family(label):
    return label.split("-", 1)[0]


def fit(frame):
    return make_pipeline(FeatureUnion([
        ("char", TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=3)),
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2)),
    ]), LinearSVC(C=1, dual=True, random_state=0)).fit(frame.text, frame.model)


def main(path):
    start = perf_counter()
    data = pd.read_csv(path)
    folds = list(GroupKFold(5).split(data, groups=data.prompt_id))
    excluded = set(data.iloc[folds[0][1]].prompt_id) | set(data.iloc[folds[1][1]].prompt_id)
    train = data.iloc[folds[2][0]]
    train = train[~train.prompt_id.isin(excluded)]
    held = data.iloc[folds[2][1]]
    assert not set(train.prompt_id) & set(held.prompt_id)
    assert not set(held.prompt_id) & excluded and held.model.nunique() == 18
    baseline = fit(train).predict(held.text)
    candidate = baseline.copy()
    for name, members in train.groupby(train.model.map(family)):
        mask = [family(label) == name for label in baseline]
        if any(mask) and members.model.nunique() > 1:
            candidate[mask] = fit(members).predict(held.text[mask])
    truth = held.model.to_numpy()
    a, b = [balanced_accuracy_score(truth, predictions) for predictions in (baseline, candidate)]
    print(json.dumps(dict(rows=len(held), groups=held.prompt_id.nunique(), train=len(train),
                          baseline_ba=a, candidate_ba=b, delta=b-a,
                          rescues=int(((baseline != truth) & (candidate == truth)).sum()),
                          regressions=int(((baseline == truth) & (candidate != truth)).sum()),
                          decision="KEEP_FOR_FRESH_VALIDATION" if b-a >= .025 else "STOP",
                          elapsed_seconds=perf_counter()-start)))


if __name__ == "__main__":
    with threadpool_limits(1):
        main(Path(sys.argv[1]))

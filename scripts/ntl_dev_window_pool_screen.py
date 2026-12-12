"""CPU-only screen on previously used official TRAIN prompts."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits


def run(path, explore):
    started = perf_counter()
    data = pd.read_csv(path)
    folds = list(GroupKFold(5).split(data, groups=data.prompt_id))
    train = data.iloc[folds[0][0] if explore else folds[1][0]]
    held = data.iloc[folds[0][1] if explore else folds[1][1]]
    if not explore:
        train = train[~train.prompt_id.isin(data.iloc[folds[0][1]].prompt_id)]
    x, y = held.text.to_list(), held.model.to_numpy()
    assert len(set(y)) == 18
    assert not set(train.prompt_id) & set(held.prompt_id)

    def fit():
        return make_pipeline(FeatureUnion([
            ("char", TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=3)),
            ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2)),
        ]), LinearSVC(C=1, dual=True, random_state=0)).fit(train.text, train.model)

    model = fit()
    scores = model.decision_function(x)
    baseline = model.classes_[scores.argmax(axis=1)]
    report = dict(rows=len(y), groups=held.prompt_id.nunique(), train_rows=len(train),
                  train_groups=train.prompt_id.nunique(),
                  input_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  baseline_ba=balanced_accuracy_score(y, baseline))
    if explore:
        errors = y != baseline
        lengths = np.array([len(text.split()) for text in x])
        report["errors"] = {name: [int((errors & mask).sum()), int(mask.sum())]
                            for name, mask in (("short", lengths < 120), ("long", lengths >= 120))}
    else:
        repeat_deltas = []
        disagreements = []
        for _ in range(9):
            repeat = fit().predict(x)
            repeat_deltas.append(balanced_accuracy_score(y, repeat) - report["baseline_ba"])
            disagreements.append(int((repeat != baseline).sum()))
        head, tail, changed = [], [], []
        for text in x:
            words = text.split()
            changed.append(len(words) >= 120)
            head.append(" ".join(words[:80]))
            tail.append(" ".join(words[-80:]))
        window_scores = (model.decision_function(head) + model.decision_function(tail)) / 2
        mixed = np.where(np.asarray(changed)[:, None], (scores + window_scores) / 2, scores)
        candidate = model.classes_[mixed.argmax(axis=1)]
        gain = balanced_accuracy_score(y, candidate) - report["baseline_ba"]
        report.update(candidate_ba=report["baseline_ba"] + gain, delta=gain,
                      aa_deltas=repeat_deltas, aa_row_disagreements=disagreements,
                      rescues=int(((baseline != y) & (candidate == y)).sum()),
                      regressions=int(((baseline == y) & (candidate != y)).sum()),
                      changed_eligible_rows=sum(changed),
                      decision="KEEP_FOR_FRESH_VALIDATION" if gain >= .025 and
                      gain > max(map(abs, repeat_deltas)) else "STOP")
    report["elapsed_seconds"] = perf_counter() - started
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("--explore", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(1):
        run(args.train, args.explore)

"""NTL-24. Response-only inference. Groups are used only during training/splitting."""
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits


def log_ratio_scores(x, y, valid, classes):
    """NB-SVM. Class-conditional document presence, fit partition only."""
    binary = x.copy()
    binary.data.fill(1.)
    total = np.asarray(binary.sum(axis=0)).ravel()
    scores = []
    for label in classes:
        positive = y == label
        counts = np.asarray(binary[positive].sum(axis=0)).ravel()
        p, q = counts+1, total-counts+1
        ratio = np.log(p/p.sum())-np.log(q/q.sum())
        assert np.isfinite(ratio).all()
        classifier = LinearSVC(random_state=42, max_iter=5000)
        classifier.fit(x.multiply(ratio).tocsr(), positive)
        scores.append(classifier.decision_function(valid.multiply(ratio).tocsr()))
    return np.column_stack(scores)


def paired(df):
    t = time.monotonic()
    groups = df.prompt_id.to_numpy()
    labels, y = np.unique(df.model, return_inverse=True)
    predictions = np.full((2, len(y)), -1)
    deltas = []
    for tr, va in GroupKFold(5).split(df.text, y, groups):
        assert not set(groups[tr]) & set(groups[va])
        assert len(np.unique(y[tr])) == len(np.unique(y[va])) == len(labels)
        vector = TfidfVectorizer(analyzer="char", ngram_range=(3, 4),
                                 lowercase=False, min_df=2, max_features=30000)
        train = vector.fit_transform(df.text.iloc[tr])
        valid = vector.transform(df.text.iloc[va])
        model = LinearSVC(random_state=42, max_iter=5000).fit(train, y[tr])
        predictions[0, va] = model.predict(valid)
        scores = log_ratio_scores(train, y[tr], valid, model.classes_)
        predictions[1, va] = model.classes_[scores.argmax(axis=1)]
        a, b = [balanced_accuracy_score(y[va], p[va]) for p in predictions]
        deltas.append(float(b-a))
    assert (predictions >= 0).all()
    base, candidate = [float(balanced_accuracy_score(y, p)) for p in predictions]
    control, treatment = predictions == y
    gains = [float(treatment[y == k].mean()-control[y == k].mean()) for k in np.unique(y)]
    _, blocks = np.unique(groups, return_inverse=True)
    counts = np.zeros((blocks.max()+1, len(labels)))
    gain = np.zeros_like(counts)
    np.add.at(counts, (blocks, y), 1)
    np.add.at(gain, (blocks, y), treatment.astype(int)-control.astype(int))
    n = len(counts)
    draws = np.random.default_rng(23).multinomial(n, np.full(n, 1/n), size=2000)
    assert (draws @ counts > 0).all()
    interval = np.quantile(((draws @ gain)/(draws @ counts)).mean(axis=1), [.025, .975])
    return dict(class_gain=sorted(gains), base=base, candidate=candidate, delta=candidate-base,
                rescue=int((treatment & ~control).sum()), regress=int((control & ~treatment).sum()),
                ci=interval.tolist(), fold_delta=deltas, elapsed_s=round(time.monotonic()-t, 2))


if __name__ == "__main__":
    paths = [p for p in (Path("/kaggle/input/competitions/name-that-llm/train.csv"),
                         Path("/kaggle/input/name-that-llm/train.csv")) if p.is_file()]
    assert len(paths) == 1
    frame = pd.read_csv(paths[0], usecols=["text","prompt_id","model","id"])
    assert not frame.isna().any().any() and frame.text.str.strip().ne("").all()
    assert (len(frame), frame.id.nunique(), frame.prompt_id.nunique(), frame.model.nunique()) == (2699,2699,150,18)
    assert not frame.duplicated(["prompt_id","model"]).any()
    warnings.filterwarnings("error", category=ConvergenceWarning)
    with threadpool_limits(limits=2):
        result = paired(frame)
    result.update(stage="ntl24", rows=2699, prompts=150, classes=18, folds=5)
    print("paired_result="+json.dumps(result, allow_nan=False), flush=True)

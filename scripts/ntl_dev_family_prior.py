"""Frozen historical DEV diagnostic using group-OOF training margins only."""
from collections import Counter
import json
from time import perf_counter

import numpy as np
from ntl_dev_sibling_screen import GroupKFold, balanced_accuracy_score, family, fit, pd, threadpool_limits


def margins(matrix):
    top = np.sort(matrix, axis=1)[:, -2:]
    return top[:, 1] - top[:, 0]


def main():
    start = perf_counter()
    data = pd.read_csv("data/train.csv")
    ti, ei = list(GroupKFold(5).split(data, groups=data.prompt_id))[1]
    train, held = data.iloc[ti], data.iloc[ei]
    labels = np.unique(train.model)
    families, family_ids = np.unique([family(label) for label in labels], return_inverse=True)
    assert not set(train.prompt_id) & set(held.prompt_id)
    assert len(labels) == held.model.nunique() == 18
    scores = np.empty((len(train), len(labels)))
    for fitted, oof in GroupKFold(3).split(train, groups=train.prompt_id):
        model = fit(train.iloc[fitted])
        assert np.array_equal(model.classes_, labels)
        scores[oof] = model.decision_function(train.iloc[oof].text)
    cutoff = np.quantile(margins(scores), .25)
    low = margins(scores) <= cutoff
    pred = scores.argmax(axis=1)
    truth = np.searchsorted(labels, train.model.to_numpy())
    errors = Counter(families[family_ids[pred[low & (pred != truth)]]])
    n = sum(errors.values())
    share = max(errors.values(), default=0) / max(n, 1)
    report = dict(train_rows=len(train), low_margin_errors=n, family_errors=dict(errors),
                  largest_share=share, margin_cutoff=cutoff)
    if n < 100 or share < .30:
        print(json.dumps(dict(report, decision="STOP_NO_CONCENTRATION", seconds=perf_counter()-start)))
        return
    counts = np.ones((len(families), len(families)))
    np.add.at(counts, (family_ids[pred[low]], family_ids[truth[low]]), 1)
    prior = counts.sum(axis=0) / counts.sum()
    correction = .15 * np.log(counts / counts.sum(axis=1, keepdims=True) / prior)
    model = fit(train)
    assert np.array_equal(model.classes_, labels)
    base = model.decision_function(held.text)
    a = base.argmax(axis=1)
    adjusted = base.copy()
    active = margins(base) <= cutoff
    adjusted[active] += correction[family_ids[a[active]]][:, family_ids]
    b = adjusted.argmax(axis=1)
    y = np.searchsorted(labels, held.model.to_numpy())
    ac, bc = a == y, b == y
    ba, bb = [balanced_accuracy_score(y, v) for v in (a, b)]
    groups = [np.flatnonzero(held.prompt_id.to_numpy() == key) for key in sorted(held.prompt_id.unique())]
    rng = np.random.default_rng(112)
    effect = bc.astype(int) - ac
    draws = []
    for _ in range(2000):
        rows = np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
        count = np.bincount(y[rows], minlength=18)
        if count.min() > 0:
            draws.append(np.mean(np.bincount(y[rows], weights=effect[rows], minlength=18) / count))
    lo, hi = np.quantile(draws, [.025, .975])
    print(json.dumps(dict(report, rows=len(held), groups=len(groups), adjusted_rows=int(active.sum()),
                          baseline_ba=ba, candidate_ba=bb, delta=bb-ba, ci95=[lo, hi],
                          rescues=int((~ac & bc).sum()), regressions=int((ac & ~bc).sum()),
                          decision="KEEP" if bb-ba >= .025 and lo > 0 else "STOP",
                          seconds=perf_counter()-start)))


if __name__ == "__main__":
    with threadpool_limits(1):
        main()

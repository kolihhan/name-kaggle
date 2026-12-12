"""Historical DEV fold 2: remove only the word feature view."""
import json
from time import perf_counter

import numpy as np
from ntl_dev_sibling_screen import (
    GroupKFold, LinearSVC, TfidfVectorizer, balanced_accuracy_score, fit,
    make_pipeline, pd, threadpool_limits,
)


def main():
    start = perf_counter()
    data = pd.read_csv("data/train.csv")
    train_ids, eval_ids = list(GroupKFold(5).split(data, groups=data.prompt_id))[1]
    train, held = data.iloc[train_ids], data.iloc[eval_ids]
    assert not set(train.prompt_id) & set(held.prompt_id)
    labels, truth = np.unique(held.model, return_inverse=True)
    assert len(labels) == 18
    a = fit(train).predict(held.text)
    repeats = [int((fit(train).predict(held.text) != a).sum()) for _ in range(9)]
    b = make_pipeline(
        TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=3),
        LinearSVC(C=1, dual=True, random_state=0),
    ).fit(train.text, train.model).predict(held.text)
    good_a, good_b = a == held.model.to_numpy(), b == held.model.to_numpy()
    ba, bb = [balanced_accuracy_score(held.model, pred) for pred in (a, b)]
    groups = [np.flatnonzero(held.prompt_id.to_numpy() == label) for label in sorted(held.prompt_id.unique())]
    rng = np.random.default_rng(112)
    delta = good_b.astype(int) - good_a
    draws = []
    for _ in range(2000):
        rows = np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
        count = np.bincount(truth[rows], minlength=18)
        if count.min() > 0:
            draws.append(np.mean(np.bincount(truth[rows], weights=delta[rows], minlength=18) / count))
    low, high = np.quantile(draws, [.025, .975])
    keep = bb-ba >= .025 and low > 0 and not any(repeats)
    print(json.dumps(dict(rows=len(held), train=len(train), prompts=len(groups),
                          baseline_ba=ba, candidate_ba=bb, delta=bb-ba,
                          paired_ci95=[low, high], bootstrap_samples=len(draws),
                          rescues=int((~good_a & good_b).sum()),
                          regressions=int((good_a & ~good_b).sum()),
                          aa_row_disagreements=repeats, decision="KEEP" if keep else "STOP",
                          elapsed_seconds=perf_counter()-start)))


if __name__ == "__main__":
    with threadpool_limits(1):
        main()

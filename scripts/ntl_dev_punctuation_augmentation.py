"""Frozen fold 5 screen. Keep if shifted BA gains .025 and clean BA loses at most .01."""
import json
import sys
from time import perf_counter
import unicodedata

from ntl_dev_sibling_screen import GroupKFold, balanced_accuracy_score, fit, pd, threadpool_limits


def strip(text):
    return "".join(" " if unicodedata.category(c).startswith("P") else c for c in text)


def main(path):
    start = perf_counter()
    data = pd.read_csv(path)
    folds = list(GroupKFold(5).split(data, groups=data.prompt_id))
    training, evaluation = folds[4]
    train, held = data.iloc[training], data.iloc[evaluation]
    previously_evaluated = set().union(*(set(data.iloc[val].prompt_id) for _, val in folds[:4]))
    assert not set(held.prompt_id) & (set(train.prompt_id) | previously_evaluated)
    assert held.model.nunique() == 18
    a = fit(train)
    b = fit(pd.concat([train, train.assign(text=train.text.map(strip))], ignore_index=True))
    results = {}
    y = held.model.to_numpy()
    for name, text in (("original", held.text), ("shifted", held.text.map(strip))):
        base, candidate = a.predict(text), b.predict(text)
        ba, bb = [balanced_accuracy_score(y, pred) for pred in (base, candidate)]
        results[name] = dict(a=ba, b=bb, delta=bb-ba,
                             rescues=int(((base != y) & (candidate == y)).sum()),
                             regressions=int(((base == y) & (candidate != y)).sum()))
    keep = results["shifted"]["delta"] >= .025 and results["original"]["delta"] >= -.01
    print(json.dumps(dict(rows=len(held), prompts=held.prompt_id.nunique(), train_rows=len(train),
                          results=results, decision="KEEP_FOR_FRESH_VALIDATION" if keep else "STOP",
                          elapsed_seconds=perf_counter()-start)))


if __name__ == "__main__":
    with threadpool_limits(1):
        main(sys.argv[1])

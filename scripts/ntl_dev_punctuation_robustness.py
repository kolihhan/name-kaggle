"""Matched single perturbation on the fourth historical prompt fold."""
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter
import unicodedata

from ntl_dev_sibling_screen import GroupKFold, balanced_accuracy_score, fit, pd, threadpool_limits


def main(path):
    start = perf_counter()
    data = pd.read_csv(path)
    folds = list(GroupKFold(5).split(data, groups=data.prompt_id))
    seen = set().union(*(set(data.iloc[test].prompt_id) for _, test in folds[:3]))
    train, held = (data.iloc[index] for index in folds[3])
    assert not set(held.prompt_id) & (seen | set(train.prompt_id))
    assert held.model.nunique() == 18
    model = fit(train)
    a = model.predict(held.text)
    repeats = [int((fit(train).predict(held.text) != a).sum()) for _ in range(9)]
    perturbed = held.text.map(lambda s: "".join(
        " " if unicodedata.category(c).startswith("P") else c for c in s))
    b = model.predict(perturbed)
    y = held.model.to_numpy()
    ba, bb = balanced_accuracy_score(y, a), balanced_accuracy_score(y, b)
    print(json.dumps(dict(rows=len(y), groups=held.prompt_id.nunique(), train_rows=len(train),
                          changed_rows=int((held.text != perturbed).sum()),
                          baseline_ba=ba, perturbation_ba=bb, delta=bb-ba,
                          aa_row_disagreements=repeats,
                          rescues=int(((a != y) & (b == y)).sum()),
                          regressions=int(((a == y) & (b != y)).sum()),
                          decision="SENSITIVE" if ba-bb >= .025 and not any(repeats)
                          else "NO_MATERIAL_DROP_ESTABLISHED",
                          input_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                          elapsed_seconds=perf_counter()-start)))


if __name__ == "__main__":
    with threadpool_limits(1):
        main(Path(sys.argv[1]))

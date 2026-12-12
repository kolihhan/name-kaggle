"""Fixed CPU DEV diagnostic: full versus first 80 words on the same >100-word rows."""
from collections import Counter
from fractions import Fraction
import json
import sys
from time import perf_counter

from ntl_dev_sibling_screen import GroupKFold, family, fit, pd, threadpool_limits


def main(path):
    start = perf_counter()
    data = pd.read_csv(path)
    train, test = list(GroupKFold(5).split(data, groups=data.prompt_id))[3]
    train, held = data.iloc[train], data.iloc[test]
    assert not set(train.prompt_id) & set(held.prompt_id)
    words = held.text.str.split()
    mask = words.str.len() > 100
    held, words = held[mask], words[mask]
    counts = Counter(held.model)
    assert len(counts) == 18
    model = fit(train)
    full = model.predict(held.text)
    prefix = model.predict(words.str[:80].str.join(" "))
    gain = Counter()
    rescues = regressions = 0
    a = b = Fraction()
    for label, left, right in zip(held.model, full, prefix):
        weight = Fraction(1, 18 * counts[label])
        a += weight * (label == left)
        b += weight * (label == right)
        loss = int(label == left) - int(label == right)
        gain[family(label)] += weight * loss
        rescues += loss == -1
        regressions += loss == 1
    drop = a - b
    largest = max(gain.values())
    keep = drop >= Fraction(3, 100) and largest >= drop * Fraction(2, 5)
    print(json.dumps(dict(rows=len(held), groups=held.prompt_id.nunique(), train=len(train),
                          full_ba=float(a), prefix_ba=float(b), drop=float(drop),
                          rescues=rescues, regressions=regressions,
                          family_ba_loss={name: float(value) for name, value in sorted(gain.items())},
                          decision="FOLLOW_ON_NEW_SOURCE" if keep else "STOP",
                          elapsed_seconds=perf_counter()-start)))


if __name__ == "__main__":
    with threadpool_limits(1):
        main(sys.argv[1])

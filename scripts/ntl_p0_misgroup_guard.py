"""Frozen margin guard on controlled RAID source swaps."""
import json
import sys
from time import perf_counter

from ntl_p0_group_density import fit, linear_sum_assignment, np, pick, threadpool_limits


def main(train_path, eval_path):
    start = perf_counter()
    train = pick(train_path, ("books", "news"), 75)
    pool = pick(eval_path, ("code",), 300)
    blocked = set(pool.iloc[:400].source_id)
    held = pool.iloc[400:]
    assert len(held) == 800 and not set(held.source_id) & (blocked | set(train.source_id))
    assert not set(held.text) & set(train.text)
    model = fit(train)
    scores = model.decision_function(held.text)
    y = np.searchsorted(model.classes_, held.model.to_numpy())
    raw = scores.argmax(axis=1)
    rank = np.sort(scores, axis=1)
    confidence = rank[:, -1] - rank[:, -2] >= .20
    rng = np.random.default_rng(311)
    clean = np.arange(len(held)).reshape(-1, 4)
    noisy = clean.copy()
    touched = rng.permutation(len(clean))[:40].reshape(-1, 2)
    for left, right in touched:
        a, b = rng.integers(4, size=2)
        noisy[left, a], noisy[right, b] = noisy[right, b], noisy[left, a]

    def score(groups, units):
        hard = np.empty_like(raw)
        for group in groups:
            rows, cols = linear_sum_assignment(-scores[group])
            hard[group[rows]] = cols
        guard = confidence & (hard != raw)
        result = np.where(guard, raw, hard)
        rows = units.ravel()
        ac, bc, rc = hard == y, result == y, raw == y
        diff = (bc.astype(int) - ac)[units].mean(axis=1)
        ci = np.quantile(rng.choice(diff, (2000, len(diff))).mean(axis=1), [.025, .975])
        return dict(rows=len(rows), raw=float(rc[rows].mean()), hard=float(ac[rows].mean()),
                    guarded=float(bc[rows].mean()), delta=float(diff.mean()), ci95=ci.tolist(),
                    raw_correct_harmed_by_a=int((rc & ~ac)[rows].sum()),
                    raw_correct_harmed_by_b=int((rc & ~bc)[rows].sum()),
                    rescues=int((~ac & bc)[rows].sum()), regressions=int((ac & ~bc)[rows].sum()),
                    overrides=int(guard[rows].sum()))

    untouched = score(clean, clean)
    disrupted = score(noisy, clean[touched].reshape(-1, 8))
    keep = untouched["delta"] >= -.01 and disrupted["delta"] >= .03 and disrupted["ci95"][0] > 0
    print(json.dumps(dict(clean=untouched, perturbed=disrupted, swapped_rows=40,
                          decision="KEEP" if keep else "STOP", seconds=perf_counter()-start)))


if __name__ == "__main__":
    with threadpool_limits(1):
        main(*sys.argv[1:])

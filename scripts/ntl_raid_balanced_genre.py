"""Matched RAID genre allocation. Keep at +.02 BA and no >.04 class drop per genre."""
import json
import sys
from time import perf_counter

import numpy as np
from ntl_dev_sibling_screen import fit, pd, threadpool_limits

MODELS = ("chatgpt", "gpt4", "llama-chat")
TRAIN = ("books", "news", "abstracts")
EVAL = ("poetry", "wiki")


def main(path, confirm=False):
    started = perf_counter()
    previous_domains = ("recipes", "reviews") if confirm else ()
    domains_used = TRAIN + EVAL + previous_domains
    pieces = []
    for rows in pd.read_csv(path, usecols=["source_id", "model", "decoding",
                            "repetition_penalty", "domain", "generation"], chunksize=20000):
        pieces.append(rows[rows.model.isin(MODELS) & rows.domain.isin(domains_used)
                           & (rows.decoding == "sampling")
                           & (rows.repetition_penalty.astype(str).str.lower() == "no")])
    data = pd.concat(pieces).dropna(subset=["source_id", "generation"])
    domains = {name: data[data.domain == name].drop_duplicates(["source_id", "model"])
               for name in domains_used}

    def take(name, n, exclude=()):
        rows = domains[name]
        counts = rows.groupby("source_id").model.nunique()
        keys = sorted(set(counts[counts == len(MODELS)].index) - set(exclude))
        if n is not None:
            assert len(keys) >= n, (name, len(keys))
            keys = keys[:n]
        return rows[rows.source_id.isin(keys)].sort_values(["source_id", "model"])

    def prepare(rows):
        return rows.assign(text=rows.generation.str[:1600])

    a_train = prepare(pd.concat([take(name, n) for name, n in zip(TRAIN, (80, 20, 20))]))
    b_train = prepare(pd.concat([take(name, 40) for name in TRAIN]))
    if confirm:
        past = set(a_train.source_id) | set(b_train.source_id)
        for name, n in (("news", 80), ("books", 80), ("recipes", 50), ("reviews", 50),
                        ("poetry", 50), ("wiki", 50)):
            past.update(take(name, n).source_id)
        available = {name: take(name, None, past).source_id.nunique() for name in EVAL}
        print(json.dumps(dict(available=available)), flush=True)
        if min(available.values()) < 200:
            print(json.dumps(dict(decision="INSUFFICIENT_GROUPS", seconds=perf_counter()-started)))
            return
        test = prepare(pd.concat([take(name, 200, past) for name in EVAL]))
        assert not set(test.source_id) & past
    else:
        test = prepare(pd.concat([take(name, 50) for name in EVAL]))
    assert len(a_train) == len(b_train) == 360
    for arm in (a_train, b_train):
        assert not set(arm.source_id) & set(test.source_id)
        assert not set(arm.text) & set(test.text)
    a = fit(a_train).predict(test.text)
    aa = [int(np.sum(fit(a_train).predict(test.text) != a)) for _ in range(9)]
    b = fit(b_train).predict(test.text)
    result = {}
    for name in EVAL:
        mask = test.domain.to_numpy() == name
        y = test.model.to_numpy()[mask]
        ac, bc = a[mask] == y, b[mask] == y
        scores = (bc.astype(int) - ac).reshape(-1, len(MODELS))
        groups = scores.mean(axis=1)
        rng = np.random.default_rng(112)
        ci = np.quantile(rng.choice(groups, size=(2000, len(groups))).mean(axis=1), [.025, .975])
        recalls = {label: [float(ac[y == label].mean()), float(bc[y == label].mean())]
                   for label in MODELS}
        result[name] = dict(rows=len(y), groups=len(groups), a=float(ac.mean()), b=float(bc.mean()),
                            delta=float(groups.mean()), ci95=ci.tolist(), recalls=recalls,
                            rescues=int((~ac & bc).sum()), regressions=int((ac & ~bc).sum()))
    keep = not any(aa) and all(r["delta"] >= .02 and r["ci95"][0] > 0
                               and all(b-a >= -.040000001 for a, b in r["recalls"].values())
                               for r in result.values())
    print(json.dumps(dict(train=len(a_train), aa=aa, results=result,
                          decision="KEEP" if keep else "STOP", seconds=perf_counter()-started)))


if __name__ == "__main__":
    with threadpool_limits(1):
        main(sys.argv[1], "--confirm" in sys.argv[2:])

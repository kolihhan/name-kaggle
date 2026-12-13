"""Same-row four-class proxy on RAID Code. No leaderboard calibration."""
import json
import sys
from time import perf_counter

import numpy as np
from scipy.optimize import linear_sum_assignment
from ntl_dev_sibling_screen import fit, pd, threadpool_limits

LABELS = ("chatgpt", "gpt4", "llama-chat", "mistral-chat")


def pick(path, domains, n):
    parts = []
    for rows in pd.read_csv(path, usecols=["source_id", "domain", "model", "decoding",
                            "repetition_penalty", "generation"], chunksize=20000):
        parts.append(rows[rows.domain.isin(domains) & rows.model.isin(LABELS)
                          & (rows.decoding == "sampling")
                          & (rows.repetition_penalty.astype(str).str.lower() == "no")])
    data = pd.concat(parts).dropna(subset=["source_id", "generation"])
    out = []
    for domain in domains:
        d = data[data.domain == domain].drop_duplicates(["source_id", "model"])
        count = d.groupby("source_id").model.nunique()
        ids = sorted(count[count == len(LABELS)].index)[:n]
        assert len(ids) == n, (domain, len(ids))
        out.append(d[d.source_id.isin(ids)].sort_values(["source_id", "model"]))
    rows = pd.concat(out)
    return rows.assign(text=rows.generation.str[:1600])


def main(train_path, code_path):
    start = perf_counter()
    train = pick(train_path, ("books", "news"), 75)
    held = pick(code_path, ("code",), 100)
    assert not set(train.source_id) & set(held.source_id)
    assert not set(train.text) & set(held.text)
    model = fit(train)
    labels = model.classes_
    score = model.decision_function(held.text).reshape(-1, 4, 4)
    truth = held.model.to_numpy().reshape(-1, 4)
    full, sparse = [], []
    rng = np.random.default_rng(319)
    for block in score:
        rr, cc = linear_sum_assignment(-block)
        full.append(labels[cc[np.argsort(rr)]])
        order = rng.permutation(4)
        pair_preds = np.empty(4, dtype=labels.dtype)
        for pair in order.reshape(2, 2):
            r, c = linear_sum_assignment(-block[pair])
            pair_preds[pair[r]] = labels[c]
        sparse.append(pair_preds)
    a, b = np.asarray(full) == truth, np.asarray(sparse) == truth
    raw = labels[score.argmax(axis=2)] == truth
    delta = (a.astype(int)-b).mean(axis=1)
    ci = np.quantile(rng.choice(delta, size=(3000, len(delta))).mean(axis=1), [.025, .975])
    print(json.dumps(dict(train=len(train), rows=len(held), groups=len(delta),
                          raw=float(raw.mean()), full=float(a.mean()), sparse=float(b.mean()),
                          delta=float(delta.mean()), ci95=ci.tolist(),
                          rescues=int((a & ~b).sum()), regressions=int((~a & b).sum()),
                          decision="DENSITY_SENSITIVE" if delta.mean() >= .03 and ci[0] > 0 else "STOP",
                          seconds=perf_counter()-start)))


if __name__ == "__main__":
    with threadpool_limits(1):
        main(*sys.argv[1:])

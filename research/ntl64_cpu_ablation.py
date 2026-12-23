"""Private offline NTL64 CPU-only ablation using cached NTL63 features.

Usage:
  python research/ntl64_cpu_ablation.py --self-test
  python research/ntl64_cpu_ablation.py train.csv ntl63_features.npz ntl63_oof.npz out_ntl64_oof.npz

No GPU required, no Qwen model download, no external predictions or prompt IDs as features.
Oracle prompt-conditioned centering is reported strictly as a diagnostic upper bound, never
as a deployable inference arm.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, log_loss
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer

TRAIN_SHA256 = "40a22ce8d88c5f46feb4637a099db815bef5f713ffe53e89dbe1b7b21de77707"
SPLIT_SHA256 = "bf6f47bfaeebdf817a1f7972b54deabbe5e54fb087c77753b6361970d0c9ee0d"
CACHE_SHA256 = "73b3115bfd13fbfa97d62382a89c919cabdb404d9b0f93d74349f7848320579c"
CACHE_BYTES = 55429202
SHARDS = [
    "4c807e2503d68ae373d508689d00a41f4b33f33c2536da97ab81a20caddc1241",
    "f4707585548b2fc75a6b1d732e8465c62040a8699903c32850781beeb9b27826",
    "c7b1aa8fb672de2e00423c99876926022e50b18d4f0d140670788510a27f9965",
]
EXPECTED_SPEC = json.dumps([TRAIN_SHA256, SPLIT_SHA256, SHARDS, "raw512-last-token-l2-depth18-final-fp16-v1"])

C_GRID = [0.1, 1.0, 10.0, 100.0]
BOOTSTRAP_DRAWS = 4000
BOOTSTRAP_SEED = 20261223

HARD_PAIRS = [
    ("gemini-3.7-flash", "gemini-3.8-flash"),
    ("claude-fable-5", "glm-5.3"),
    ("gpt-5.6-luna", "gpt-5.6-terra"),
    ("claude-fable-5", "glm-5.3-flash"),
]
HARD_TRIPLE = ("claude-fable-5", "glm-5.3", "glm-5.3-flash")


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def split_folds(d: pd.DataFrame) -> np.ndarray:
    require(d.id.is_unique and not d[["id", "model", "prompt_id", "text"]].isna().any().any(), "bad rows")
    f = np.full(len(d), -1, dtype=int)
    for i, (tr, va) in enumerate(GroupKFold(5).split(d, d.model, d.prompt_id)):
        require(set(d.prompt_id.iloc[tr]).isdisjoint(d.prompt_id.iloc[va]), "prompt overlap")
        require((f[va] == -1).all(), "duplicate validation")
        f[va] = i
    require((f >= 0).all(), "missing validation")
    return f


def fit_predict_fixed(x_tr: np.ndarray, y_tr: np.ndarray, x_va: np.ndarray, k: int, c_val: float) -> tuple[np.ndarray, int]:
    require(len(np.unique(y_tr)) == k, "missing class in train fold")
    clf = make_pipeline(Normalizer(), LogisticRegression(C=c_val, max_iter=1000, tol=1e-6))
    clf.fit(x_tr, y_tr)
    n_iter = int(np.max(clf[-1].n_iter_))
    require(n_iter < 1000, f"logistic failed to converge at C={c_val}")
    probs = clf.predict_proba(x_va)
    require(np.isfinite(probs).all() and np.allclose(probs.sum(1), 1.0, atol=1e-5), "invalid probs")
    return probs, n_iter


def compute_metrics(y: np.ndarray, p: np.ndarray, k: int | None = None) -> dict:
    if k is None:
        k = p.shape[1]
    ranks = 1 + np.argmax(np.argsort(-p, axis=1, kind="stable") == y[:, None], axis=1)
    labels_arg = list(range(k))
    present = np.unique(y)
    ba = float(balanced_accuracy_score(y, p.argmax(1))) if len(present) == k else float(
        np.mean([(p[y == c].argmax(1) == c).mean() for c in present])
    )
    nll = float(log_loss(y, p, labels=labels_arg))
    return {
        "n": int(len(y)),
        "class_support": int(len(present)),
        "ba": ba,
        "acc": float(np.mean(p.argmax(1) == y)),
        "nll": nll,
        "topk": {str(t): float(np.mean(ranks <= t)) for t in (1, 2, 3, 5)},
        "top_hits": {str(t): int(np.sum(ranks <= t)) for t in (1, 2, 3, 5)},
    }


def paired_prompt_bootstrap(
    y: np.ndarray,
    groups: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    n_draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> dict:
    k = a.shape[1]
    g, gi = np.unique(groups, return_inverse=True)
    n_mat = np.zeros((len(g), k), dtype=np.float64)
    delta_mat = np.zeros_like(n_mat)
    win_b = b.argmax(1) == y
    win_a = a.argmax(1) == y
    np.add.at(n_mat, (gi, y), 1.0)
    np.add.at(delta_mat, (gi, y), win_b.astype(np.float64) - win_a.astype(np.float64))

    rng = np.random.default_rng(seed)
    weights = rng.multinomial(len(g), np.ones(len(g)) / len(g), size=n_draws)
    denominators = weights @ n_mat
    valid = (denominators > 0).all(axis=1)
    require(bool(valid.any()), "no complete bootstrap replicates")
    w_valid = weights[valid]
    d_valid = denominators[valid]
    deltas = ((w_valid @ delta_mat) / d_valid).mean(axis=1)
    return {
        "valid_draws": int(valid.sum()),
        "skipped_draws": int((~valid).sum()),
        "rescues": int(np.sum(win_b & ~win_a)),
        "regressions": int(np.sum(win_a & ~win_b)),
        "net": int(np.sum(win_b) - np.sum(win_a)),
        "delta_ba": float((delta_mat.sum(0) / n_mat.sum(0)).mean()),
        "ci95": [float(q) for q in np.quantile(deltas, [0.025, 0.975])],
    }


def apply_prompt_centering_oracle(x: np.ndarray, prompts: np.ndarray) -> np.ndarray:
    """Diagnostic-only: subtract per-prompt mean WITHIN the given slice (never crosses train/val)."""
    out = x.copy()
    for p in np.unique(prompts):
        mask = prompts == p
        out[mask] = out[mask] - out[mask].mean(axis=0, keepdims=True)
    return out


def apply_train_global_centering(x_tr: np.ndarray, x_va: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Deployable: fit global mean on outer-train only and subtract from train and val."""
    mu = x_tr.mean(axis=0, keepdims=True)
    return x_tr - mu, x_va - mu


def select_c_nested(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    p_tr: np.ndarray,
    k: int,
    c_grid: list[float] = C_GRID,
    center_mode: str = "none",
) -> tuple[float, list[dict]]:
    """Inner 3-fold GroupKFold on outer-training prompts only.

    Primary: inner pooled BA (higher better).
    Tie-break: lower log-loss, then smaller C (stronger regularization).
    """
    candidates = []
    inner_gkf = GroupKFold(3)
    splits = list(inner_gkf.split(x_tr, y_tr, p_tr))
    for c_val in c_grid:
        oof = np.full((len(y_tr), k), np.nan, dtype=np.float64)
        max_iter = 0
        for itr, iva in splits:
            xi_tr, xi_va = x_tr[itr], x_tr[iva]
            if center_mode == "oracle_prompt":
                xi_tr = apply_prompt_centering_oracle(xi_tr, p_tr[itr])
                xi_va = apply_prompt_centering_oracle(xi_va, p_tr[iva])
            elif center_mode == "train_global":
                xi_tr, xi_va = apply_train_global_centering(xi_tr, xi_va)
            probs, n_iter = fit_predict_fixed(xi_tr, y_tr[itr], xi_va, k, c_val)
            oof[iva] = probs
            max_iter = max(max_iter, n_iter)
        require(np.isfinite(oof).all(), "incomplete inner OOF")
        m = compute_metrics(y_tr, oof, k=k)
        candidates.append({
            "c": float(c_val),
            "inner_ba": m["ba"],
            "inner_nll": m["nll"],
            "max_iter": max_iter,
        })
    # Sort by: BA desc, NLL asc, C asc (stronger reg)
    best = max(candidates, key=lambda r: (round(r["inner_ba"], 12), -round(r["inner_nll"], 12), -r["c"]))
    return best["c"], candidates


def run_arm(
    x: np.ndarray,
    y: np.ndarray,
    prompts: np.ndarray,
    folds: np.ndarray,
    k: int,
    c_fixed: float | None = None,
    center_mode: str = "none",
) -> tuple[np.ndarray, dict]:
    t0 = time.monotonic()
    oof = np.full((len(y), k), np.nan, dtype=np.float64)
    chosen_c = []
    outer_iters = []
    inner_records = []
    for i in range(5):
        va = folds == i
        tr = ~va
        require(set(prompts[tr]).isdisjoint(set(prompts[va])), "outer prompt leakage")
        x_tr, x_va = x[tr], x[va]
        if c_fixed is not None:
            c_val = float(c_fixed)
            inner_records.append([])
        else:
            c_val, recs = select_c_nested(x_tr, y[tr], prompts[tr], k, center_mode=center_mode)
            inner_records.append(recs)
        if center_mode == "oracle_prompt":
            x_tr = apply_prompt_centering_oracle(x_tr, prompts[tr])
            x_va = apply_prompt_centering_oracle(x_va, prompts[va])
        elif center_mode == "train_global":
            x_tr, x_va = apply_train_global_centering(x_tr, x_va)
        probs, n_iter = fit_predict_fixed(x_tr, y[tr], x_va, k, c_val)
        oof[va] = probs
        chosen_c.append(c_val)
        outer_iters.append(n_iter)
    require(np.isfinite(oof).all() and np.allclose(oof.sum(1), 1.0, atol=1e-5), "invalid outer OOF")
    runtime = round(time.monotonic() - t0, 2)
    return oof, {
        "chosen_c": chosen_c,
        "outer_iters": outer_iters,
        "inner_grid": inner_records,
        "runtime_sec": runtime,
        "metrics": compute_metrics(y, oof, k=k),
        "fold_ba": [compute_metrics(y[folds == i], oof[folds == i], k=k)["ba"] for i in range(5)],
    }


def length_quartiles_fold_local(lengths: np.ndarray, folds: np.ndarray) -> np.ndarray:
    """Assign Q1..Q4 using thresholds computed ONLY on each outer fold's training rows."""
    q = np.empty(len(lengths), dtype=int)
    for i in range(5):
        va = folds == i
        tr_lens = lengths[~va]
        q25, q50, q75 = np.quantile(tr_lens, [0.25, 0.50, 0.75])
        va_lens = lengths[va]
        q[va] = np.digitize(va_lens, [q25, q50, q75], right=False)  # 0,1,2,3 -> Q1..Q4
    return q


def analyze_length_slices(
    y: np.ndarray,
    folds: np.ndarray,
    lengths: np.ndarray,
    probs_map: dict[str, np.ndarray],
    baseline_name: str,
    candidate_name: str,
) -> dict:
    q = length_quartiles_fold_local(lengths, folds)
    base = probs_map[baseline_name]
    cand = probs_map[candidate_name]
    out = {}
    for qi, label in enumerate(("Q1_shortest", "Q2", "Q3", "Q4_longest")):
        mask = q == qi
        mb = compute_metrics(y[mask], base[mask], k=base.shape[1])
        mc = compute_metrics(y[mask], cand[mask], k=cand.shape[1])
        wb = base[mask].argmax(1) == y[mask]
        wc = cand[mask].argmax(1) == y[mask]
        out[label] = {
            "n": int(mask.sum()),
            "class_support": mc["class_support"],
            "baseline": mb,
            "candidate": mc,
            "rescues": int(np.sum(wc & ~wb)),
            "regressions": int(np.sum(wb & ~wc)),
            "net": int(np.sum(wc) - np.sum(wb)),
            "delta_ba": float(mc["ba"] - mb["ba"]),
            "delta_acc": float(mc["acc"] - mb["acc"]),
        }
    return out


def analyze_hard_families(y: np.ndarray, probs: np.ndarray, labels: np.ndarray) -> dict:
    idx_map = {str(lbl): i for i, lbl in enumerate(labels)}
    preds = probs.argmax(1)
    ranks = 1 + np.argmax(np.argsort(-probs, axis=1, kind="stable") == y[:, None], axis=1)
    # Per-class recall/precision/pred_freq
    per_class = {}
    for i, lbl in enumerate(labels):
        t_mask = y == i
        p_mask = preds == i
        tp = int(np.sum(t_mask & p_mask))
        recall = float(tp / max(1, int(t_mask.sum())))
        prec = float(tp / max(1, int(p_mask.sum())))
        top_p = np.take_along_axis(probs[t_mask], np.full((int(t_mask.sum()), 1), i), axis=1).ravel()
        other_max = np.max(np.delete(probs[t_mask], i, axis=1), axis=1)
        per_class[str(lbl)] = {
            "support": int(t_mask.sum()),
            "pred_count": int(p_mask.sum()),
            "recall": recall,
            "precision": prec,
            "mean_true_rank": float(np.mean(ranks[t_mask])),
            "mean_margin": float(np.mean(top_p - other_max)),
        }

    pairs_out = {}
    for a_name, b_name in HARD_PAIRS:
        if a_name not in idx_map or b_name not in idx_map:
            continue
        ia, ib = idx_map[a_name], idx_map[b_name]
        mask = (y == ia) | (y == ib)
        # 1. Full 18-class cross-errors (truth a pred b, or truth b pred a)
        cross_a_to_b = int(np.sum((y == ia) & (preds == ib)))
        cross_b_to_a = int(np.sum((y == ib) & (preds == ia)))
        # 2. Conditional pairwise accuracy
        cond_correct = int(np.sum(((y == ia) & (probs[:, ia] >= probs[:, ib])) | ((y == ib) & (probs[:, ib] > probs[:, ia]))))
        # 3. Top-2 / Top-3 candidate coverage
        top2 = float(np.mean(ranks[mask] <= 2))
        top3 = float(np.mean(ranks[mask] <= 3))
        # 4. Family-level recall (predicted inside {a, b})
        in_fam = (preds[mask] == ia) | (preds[mask] == ib)
        correct_in_fam = preds[mask] == y[mask]
        pairs_out[f"{a_name}__vs__{b_name}"] = {
            "n": int(mask.sum()),
            "cross_errors": cross_a_to_b + cross_b_to_a,
            "a_to_b": cross_a_to_b,
            "b_to_a": cross_b_to_a,
            "cond_pairwise_acc": float(cond_correct / max(1, int(mask.sum()))),
            "top2_recall": top2,
            "top3_recall": top3,
            "family_recall": float(np.mean(in_fam)),
            "errors_within_family": int(np.sum(in_fam & ~correct_in_fam)),
            "errors_outside_family": int(np.sum(~in_fam)),
        }

    triple_out = None
    if all(nm in idx_map for nm in HARD_TRIPLE):
        ids = [idx_map[nm] for nm in HARD_TRIPLE]
        mask = np.isin(y, ids)
        in_fam = np.isin(preds[mask], ids)
        correct = preds[mask] == y[mask]
        sub_cm = {f"{n1}->{n2}": int(np.sum((y == idx_map[n1]) & (preds == idx_map[n2])))
                  for n1 in HARD_TRIPLE for n2 in HARD_TRIPLE if n1 != n2}
        triple_out = {
            "classes": list(HARD_TRIPLE),
            "n": int(mask.sum()),
            "ba_exact_within_18": float(np.mean([(preds[y == idx_map[nm]] == idx_map[nm]).mean() for nm in HARD_TRIPLE])),
            "family_recall": float(np.mean(in_fam)),
            "top2_recall": float(np.mean(ranks[mask] <= 2)),
            "top3_recall": float(np.mean(ranks[mask] <= 3)),
            "errors_within_family": int(np.sum(in_fam & ~correct)),
            "errors_outside_family": int(np.sum(~in_fam)),
            "cross_matrix": sub_cm,
        }

    return {"per_class": per_class, "pairs": pairs_out, "fable_glm_triple": triple_out}


def complementarity(y: np.ndarray, p_a: np.ndarray, p_b: np.ndarray) -> dict:
    wa = p_a.argmax(1) == y
    wb = p_b.argmax(1) == y
    return {
        "both_correct": int(np.sum(wa & wb)),
        "both_wrong": int(np.sum(~wa & ~wb)),
        "a_only": int(np.sum(wa & ~wb)),
        "b_only": int(np.sum(~wa & wb)),
        "oracle_union_acc": float(np.mean(wa | wb)),
        "deployable_delta_acc": float(np.mean(wb) - np.mean(wa)),
    }


def self_test() -> None:
    rng = np.random.default_rng(7)
    n_prompts = 90
    k = 18
    d = pd.DataFrame({
        "id": [f"r{i:04d}" for i in range(n_prompts * k)],
        "prompt_id": np.repeat([f"p{i:03d}" for i in range(n_prompts)], k),
        "model": np.tile([f"m{i:02d}" for i in range(k)], n_prompts),
        "text": ["a" * int(rng.integers(20, 400)) for _ in range(n_prompts * k)],
    }).iloc[:-1].copy()
    f = split_folds(d)
    labels, y = np.unique(d.model.to_numpy(dtype=str), return_inverse=True)
    prompts = d.prompt_id.to_numpy(dtype=str)
    lengths = d.text.str.len().to_numpy()
    feats = rng.normal(size=(len(d), 2, 16)).astype(np.float32)
    feats /= np.linalg.norm(feats, axis=-1, keepdims=True)
    # Inject modest signal into Layer 18 only
    for i in range(len(d)):
        feats[i, 0, y[i] % 16] += 0.6

    # Nested selection test + outer label leakage test
    p_mid, info_mid = run_arm(feats[:, 0], y, prompts, f, k, c_fixed=None, center_mode="none")
    y_leak = y.copy()
    y_leak[f == 0] = (y_leak[f == 0] + 1) % k
    p_leak, _ = run_arm(feats[:, 0], y_leak, prompts, f, k, c_fixed=None, center_mode="none")
    require(np.allclose(p_mid[f == 0], p_leak[f == 0], atol=1e-6), "outer-val label leakage in nested CV")

    # Oracle prompt centering must not touch train vs val groups
    x_tr_c = apply_prompt_centering_oracle(feats[f != 0, 0], prompts[f != 0])
    x_va_c = apply_prompt_centering_oracle(feats[f == 0, 0], prompts[f == 0])
    require(np.allclose(x_va_c[prompts[f == 0] == prompts[f == 0][0]].mean(0), 0.0, atol=1e-5), "oracle center failed")
    require(x_tr_c.shape[0] == int(np.sum(f != 0)), "shape mismatch")

    # Length quartile threshold isolation
    q = length_quartiles_fold_local(lengths, f)
    require(set(np.unique(q)).issubset({0, 1, 2, 3}), "bad quartiles")

    # Paired bootstrap & complementarity
    p_last, _ = run_arm(feats[:, 1], y, prompts, f, k, c_fixed=10.0)
    pb = paired_prompt_bootstrap(y, prompts, p_last, p_mid, n_draws=200)
    require(pb["valid_draws"] > 0 and len(pb["ci95"]) == 2, "bad bootstrap")
    comp = complementarity(y, p_last, p_mid)
    require(comp["both_correct"] + comp["both_wrong"] + comp["a_only"] + comp["b_only"] == len(y), "comp sum mismatch")
    require(info_mid["metrics"]["n"] == len(y), "bad arm metric count")
    # Hard family schema test with real names
    fake_labels = np.array(
        ["gemini-3.7-flash", "gemini-3.8-flash", "claude-fable-5", "glm-5.3", "glm-5.3-flash", "gpt-5.6-luna", "gpt-5.6-terra"]
        + [f"other-{i}" for i in range(11)]
    )
    hf = analyze_hard_families(y, p_mid, fake_labels)
    require(len(hf["pairs"]) == 4 and hf["fable_glm_triple"] is not None, "hard family schema failed")
    print("NTL64 self-test PASSED: nested CV isolation, centering separation, fold-local quartiles, bootstrap, hard families.")


def main() -> None:
    if sys.argv[1:] == ["--self-test"]:
        self_test()
        return

    train_path, feat_path, oof63_path, out_path = map(Path, sys.argv[1:])
    require(not out_path.exists(), "output already exists")
    require(sha256_file(train_path) == TRAIN_SHA256, "train SHA256 mismatch")
    require(feat_path.stat().st_size == CACHE_BYTES, "feature cache size mismatch")
    require(sha256_file(feat_path) == CACHE_SHA256, "feature cache SHA256 mismatch")

    d = pd.read_csv(train_path).sort_values("id").reset_index(drop=True)
    f = split_folds(d)
    rows_digest = "\n".join(f"{r.id},{r.prompt_id},{r.model},{i}" for r, i in zip(d.itertuples(), f))
    require(hashlib.sha256(rows_digest.encode()).hexdigest() == SPLIT_SHA256, "split drift")

    ids = d.id.to_numpy(dtype=str)
    prompts = d.prompt_id.to_numpy(dtype=str)
    lengths = d.text.str.len().to_numpy(dtype=int)
    labels, y = np.unique(d.model.to_numpy(dtype=str), return_inverse=True)
    k = len(labels)
    require(k == 18 and len(d) == 2699, "unexpected dataset shape")

    with np.load(feat_path, allow_pickle=False) as src:
        require(str(src["spec"].item()) == EXPECTED_SPEC, "cache spec mismatch")
        require(np.array_equal(src["id"], ids) and np.array_equal(src["fold"], f), "cache ID/fold mismatch")
        features = src["features"].astype(np.float64)
    require(features.shape == (len(d), 2, 2560) and np.isfinite(features).all(), "bad cache features")
    require(np.allclose(np.linalg.norm(features, axis=-1), 1.0, atol=1e-4), "cache vectors not L2-normalized")

    x_mid = features[:, 0, :]
    x_last = features[:, 1, :]
    x_concat = features.reshape(len(d), -1)

    t_start = time.monotonic()
    # Stage 1: Exact reproduction of NTL63 fixed C=10
    repro_last, repro_last_info = run_arm(x_last, y, prompts, f, k, c_fixed=10.0)
    repro_concat, repro_concat_info = run_arm(x_concat, y, prompts, f, k, c_fixed=10.0)

    with np.load(oof63_path, allow_pickle=False) as prev:
        require(np.array_equal(prev["id"], ids) and np.array_equal(prev["truth"], y), "NTL63 OOF ID/label mismatch")
        prev_last = prev["last"]
        prev_multi = prev["multi"]
    repro_check = {
        "last_max_abs_diff": float(np.max(np.abs(repro_last - prev_last))),
        "concat_max_abs_diff": float(np.max(np.abs(repro_concat - prev_multi))),
        "last_top1_exact_match": bool(np.array_equal(repro_last.argmax(1), prev_last.argmax(1))),
        "concat_top1_exact_match": bool(np.array_equal(repro_concat.argmax(1), prev_multi.argmax(1))),
        "last_ba_diff": float(repro_last_info["metrics"]["ba"] - compute_metrics(y, prev_last, k)["ba"]),
        "concat_ba_diff": float(repro_concat_info["metrics"]["ba"] - compute_metrics(y, prev_multi, k)["ba"]),
    }

    # Stage 2: Fair nested regularization comparison (no outer-val selection)
    p_last, info_last = run_arm(x_last, y, prompts, f, k, c_fixed=None, center_mode="none")
    p_mid, info_mid = run_arm(x_mid, y, prompts, f, k, c_fixed=None, center_mode="none")
    p_concat, info_concat = run_arm(x_concat, y, prompts, f, k, c_fixed=None, center_mode="none")

    # Stage 3: Prompt centering (strictly separated: deployable train_global vs diagnostic oracle_prompt)
    p_mid_tg, info_mid_tg = run_arm(x_mid, y, prompts, f, k, c_fixed=None, center_mode="train_global")
    p_concat_tg, info_concat_tg = run_arm(x_concat, y, prompts, f, k, c_fixed=None, center_mode="train_global")
    p_mid_oracle, info_mid_oracle = run_arm(x_mid, y, prompts, f, k, c_fixed=None, center_mode="oracle_prompt")
    p_concat_oracle, info_concat_oracle = run_arm(x_concat, y, prompts, f, k, c_fixed=None, center_mode="oracle_prompt")

    probs_map = {
        "last": p_last,
        "mid": p_mid,
        "concat": p_concat,
        "mid_train_global": p_mid_tg,
        "concat_train_global": p_concat_tg,
        "mid_oracle_prompt": p_mid_oracle,
        "concat_oracle_prompt": p_concat_oracle,
    }

    # Paired bootstrap comparisons
    paired = {
        "mid_vs_last": paired_prompt_bootstrap(y, prompts, p_last, p_mid),
        "concat_vs_mid": paired_prompt_bootstrap(y, prompts, p_mid, p_concat),
        "concat_vs_last": paired_prompt_bootstrap(y, prompts, p_last, p_concat),
        "mid_tg_vs_mid": paired_prompt_bootstrap(y, prompts, p_mid, p_mid_tg),
        "concat_tg_vs_concat": paired_prompt_bootstrap(y, prompts, p_concat, p_concat_tg),
        "mid_oracle_vs_mid": paired_prompt_bootstrap(y, prompts, p_mid, p_mid_oracle),
        "concat_oracle_vs_concat": paired_prompt_bootstrap(y, prompts, p_concat, p_concat_oracle),
    }

    # Stage 4: Length quartile slices (fold-local thresholds from train only)
    length_slices = {
        "concat_vs_mid": analyze_length_slices(y, f, lengths, probs_map, "mid", "concat"),
        "mid_vs_last": analyze_length_slices(y, f, lengths, probs_map, "last", "mid"),
        "mid_oracle_vs_mid": analyze_length_slices(y, f, lengths, probs_map, "mid", "mid_oracle_prompt"),
        "concat_oracle_vs_concat": analyze_length_slices(y, f, lengths, probs_map, "concat", "concat_oracle_prompt"),
    }

    # Stage 5: Hard family analysis
    hard_families = {
        name: analyze_hard_families(y, arr, labels)
        for name, arr in (("last", p_last), ("mid", p_mid), ("concat", p_concat),
                          ("mid_oracle_prompt", p_mid_oracle), ("concat_oracle_prompt", p_concat_oracle))
    }

    # Stage 6: Complementarity
    comp = {
        "mid_vs_last": complementarity(y, p_last, p_mid),
        "concat_vs_mid": complementarity(y, p_mid, p_concat),
        "concat_vs_last": complementarity(y, p_last, p_concat),
    }

    total_sec = round(time.monotonic() - t_start, 2)
    report = {
        "reproduction_c10": repro_check,
        "arms": {
            "last": info_last,
            "mid": info_mid,
            "concat": info_concat,
            "mid_train_global": info_mid_tg,
            "concat_train_global": info_concat_tg,
            "mid_oracle_prompt": info_mid_oracle,
            "concat_oracle_prompt": info_concat_oracle,
        },
        "paired_bootstrap": paired,
        "length_slices": length_slices,
        "hard_families": hard_families,
        "complementarity": comp,
        "total_seconds": total_sec,
        "c_grid": C_GRID,
        "bootstrap_draws": BOOTSTRAP_DRAWS,
        "bootstrap_seed": BOOTSTRAP_SEED,
    }

    with out_path.open("xb") as handle:
        np.savez_compressed(
            handle,
            id=ids,
            prompt=prompts,
            labels=labels,
            truth=y,
            fold=f,
            lengths=lengths,
            last=p_last,
            mid=p_mid,
            concat=p_concat,
            mid_train_global=p_mid_tg,
            concat_train_global=p_concat_tg,
            mid_oracle_prompt=p_mid_oracle,
            concat_oracle_prompt=p_concat_oracle,
            last_cm=confusion_matrix(y, p_last.argmax(1)),
            mid_cm=confusion_matrix(y, p_mid.argmax(1)),
            concat_cm=confusion_matrix(y, p_concat.argmax(1)),
            report_json=json.dumps(report),
        )
    # Compact stdout summary without row-level data
    compact = {
        "repro_c10": repro_check,
        "metrics": {k_arm: {kk: v["metrics"][kk] for kk in ("ba", "nll", "topk")} | {"chosen_c": v["chosen_c"], "fold_ba": v["fold_ba"], "runtime_sec": v["runtime_sec"]}
                    for k_arm, v in report["arms"].items()},
        "paired": paired,
        "complementarity": comp,
        "total_seconds": total_sec,
        "out_bytes": int(out_path.stat().st_size),
        "out_sha256": sha256_file(out_path),
    }
    print("NTL64_RESULT " + json.dumps(compact), flush=True)
    # Print compact length and hard-family JSON on separate tagged lines for easy log parsing
    print("NTL64_LENGTH " + json.dumps(length_slices), flush=True)
    print("NTL64_FAMILIES " + json.dumps({k_arm: {"pairs": v["pairs"], "fable_glm_triple": v["fable_glm_triple"]}
                                          for k_arm, v in hard_families.items()}), flush=True)


if __name__ == "__main__":
    main()

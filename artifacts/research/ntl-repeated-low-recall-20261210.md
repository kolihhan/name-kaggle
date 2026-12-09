# Repeated low recall across two measured 18-class NTL diagnostics · 2026-12-10 MYT

This is **a new recomputation of existing class summaries**, not a new fit, inference run, clean validation result or public score. It asks which labels are difficult across two substantially different classifiers. It does not audit archived branches.

**Inputs.** Reference-conditioned model joint arm on the spent official TRAIN fold 0 (540 passages, 30 per label), [authenticated run #46707955946](https://github.com/kolihhan/name-kaggle/actions/runs/46707955946), field `candidate_vs_C0_CE.recall`. Independently implemented OLMo2 native reader on a publisher-declared spent panel (252 passages, 14 per label; served identities not independently attested), [authenticated run #47337089514](https://github.com/kolihhan/name-kaggle/actions/runs/47337089514), field `recall`. These are different panels; no paired cross-run differences are estimated.

**Method.** Parse all 18 recalls from each run log, flag recall <25% in both, and convert the exact fractions back to integer counts using the per-class denominators. The threshold is descriptive and not a prospective performance gate.

| Label | Reference-joint correct | OLMo2 correct |
|---|---:|---:|
| glm-5.3 | 5/30 | 3/14 |
| gpt-5.6-sol | 2/30 | 2/14 |
| gpt-5.6-terra | 1/30 | 3/14 |

The aggregate logs lack aligned per-passage error and confusion traces. These counts narrow the next question, but do not identify which passages fail, what the substitute labels are, or whether the strongest Kaggle system has the same weakness.

**Decision.** Do not rerun the frozen reference recipe: its same-text true labels vs shuffled reference labels yielded .34074 vs .05370; the joint head scored .33704 vs plain CE .34815 (42 rescues, 48 regressions; paired group CI for delta −.05 to +.0278). The label-dependent signal did not translate into net gain. No comparable independent observations from the current highest-scoring Kaggle system are available. Next admissible test: with frozen same-row predictions and independently verified labels, compare within-family confusions versus cross-family errors for GLM-5.3 and GPT-5.6 Sol/Terra, and stratify by a fixed text factor only if the required row traces exist. Without these, do not claim a confirmed mechanism, train a champion patch, or run another low-strength verifier. No competition data, passage IDs, weights, or logs exported.

## 2026-12-01 owner approval — controlled NTL training reopened (current; supersedes conflicting historical wording)

The owner explicitly answered "yes" to replacing the blanket NO NEW TRAINING restriction with evidence-driven, budget-bounded controlled training. **For new Name That LLM research only, NO NEW TRAINING is RETIRED as an absolute restriction.** This also resolves the conflict between the Nov17/Nov19 RULES.md approval and older README/EVALUATION_POLICY wording. Historical frozen contracts and their stop decisions are not rewritten.

- Allowed: new supervised heads, task-specific identity encoders, adapter/LoRA or fine-tuning experiments, using official TRAIN only in permitted isolated development environments, or lawfully admitted external training sources. CPU and previously authorized Colab T4 routes may be used; no paid API/compute, unapproved data transfers, or unlimited Kaggle development GPU permission inferred.
- Before each experiment: freeze hypothesis, matched control, exact admissible data, prompt-group/source isolation, actual optimizer/exposure and compute cap, and stopping criterion. Prefer a strong, adequately trained control rather than repeated under-exposed pilots. Release any allocated remote accelerator and report actual cost and measured results.
- Research may proceed on historically spent, prompt-disjoint DEV folds without a pristine external panel; never describe these as independent evidence. Source rights, provider terms, no hidden labels/test training, no raw competition data or credentials in public logs/repo, and frozen historical fold rules remain binding.
- This approval does NOT authorize new official submissions or promote a model without the applicable frozen evidence/score gate. No Public-LB tuning. Preserve .730 attributed public reproduction (#59044358); Private unknown; last authenticated Kaggle GPU 21.41h. Gemma and all other projects' restrictions are unchanged.

---

# Future Candidate Evaluation Policy

> **2026-11-13 prospective score-reference update (no change to frozen evaluation rules).** Official account champion is now **0.683**, Kaggle code submission **58295802** (COMPLETE), verified [read-only receipt #43440969485](https://github.com/kolihhan/name-kaggle/actions/runs/43440969485). The 0.679 reference below is historical as of its Nov 11 addendum; all same-row 18-label, source-transfer, no Public-LB tuning and no-new-training boundaries remain in force. [Exact source and result](artifacts/candidates/areeb8-prefit-only-20261113/OFFICIAL_SCORE.md).

Status: **FROZEN**

Effective: 2026-11-01

## Current benchmark and validation interpretation — 2026-11-11 (prospective addendum)

This is a **dated prospective governance addendum**, not a rewrite of the frozen November 1 Phase 7, Phase 15 or Phase 19 science. It addresses a previously incompatible reference statement: the "Phase 7 champion" below is a **historical competition champion as of 2026-11-01**; it must not be represented as the current account-wide best.

### Three different score/evidence categories

| Purpose | Current reference | Inference allowed |
| --- | --- | --- |
| **Current best authenticated Kaggle Public BA on our account** | **0.679**, submission **58210835**, `COMPLETE` | Valid scored external-source **attributed reproduction**, not original research or Private BA |
| Historical own Phase7-vs-Phase15 OOF experiment | Phase7 **0.370052** grouped OOF / **0.369** Public; Phase15 **0.405322** grouped OOF / **0.357** Public | Both OOF datasets have been adaptively inspected; useful historic warning, not unseen current holdout |
| Fresh full 18-model, same-row independent transfer versus 0.679 | **NOT ESTABLISHED** as of 2026-11-11 | **BLOCKED** from model-quality promotion until a clean benchmark has passed the evidence gate |

Current provenance: [official 0.679](artifacts/candidates/public-ozertuu-0683-guarded-repro/OFFICIAL_SCORE_20261111.md), [data eligibility and spent-cohort matrix](artifacts/research/ntl-18class-independent-validation-gate-20261111.md), [Kimi matched-pair negative-gate result](artifacts/research/ntl-kimi-protocol80/RESULT.md).

### Prospective handling of model families (no comparison without shared rows)

**Fitted/learning candidates:** The historical permanent 5-fold prompt-grouped OOF requirements below **still apply** for reproducibility and leakage control, alongside a predeclared genuinely separate transfer check. OOF on the same 2,699 known rows is development evidence; it is **not** an honest accuracy estimate for the hidden test merely because folds were held out.

**Frozen public/pretrained/inference-only candidates:** A pretrained ensemble may not have retrainable components or accessible honest OOF artifacts; **do not manufacture OOF by comparing its Kaggle Public BA with Phase7 grouped OOF or by evaluating a fitted model on its training rows**. For such a candidate, record historical OOF as `N/A: unverifiable for this frozen source` and **block research promotion** unless all 18 truth classes are covered on a newly admitted independent same-row benchmark against the hash-pinned 0.679 champion, with predeclared transfer and error diagnostics. This `N/A` is a **transparency exception for comparison reporting, not a shortcut to promotion**.

These two paths keep the original fold-isolation intent intact while avoiding an impossible or dishonest assertion of comparable OOF across unrelated, third-party fitted systems.

### Anti-overfitting release rule

- **Currently spent/diagnostic only:** 2,699 official train rows with permanent/shadow folds, 347 reviewed external texts (12/18 true classes), 80 Kimi high/off matched pairs, the old official Public scores, and any individually inspected performance slices. Another seed/split/reweight of these data is *not* new validation.
- **Current research gate:** use [18-class holdout readiness checklist](artifacts/research/ntl-18class-independent-validation-gate-20261111.md) to verify original provenance, served versions, request/protocol parity, prompt/source disjointness including upstream datasets, 18-label truth support and sample-size precision. A collection with "18 labels" alone is **not** automatically an independent benchmark.
- **Submission gate:** until a new, materially different candidate with a frozen inference rule has passed that gate and the applicable OOF/transfer constraints, **no new model training, source-weight tuning, blind GPU pilots or competition submissions**. The user's explicit `NO NEW TRAINING` boundary remains in force. An official Public improvement alone never overrides this process.
- **Negative decisions are binding within their scope:** LoRA24 Stage1 A1 on the 347 rows: **24 rescues, 66 regressions**, rejected as a global replacement; Kimi 80-pair protocol test: high-minus-off +23.75 pp, exact p **0.010973563** > the prespecified 0.01 evidence gate, **not a causal or promotable outcome**. Do not selectively relax these thresholds or hide negative controls.
- **Operational guard:** new GitHub Actions/workflow files and bulky progress logs do **not** substitute for research. Prefer a small auditable report and update the top of `NOW.md`. Preserve historical logs without repeatedly appending contradictory "current" champions.

---

This policy governs new competition candidates after the Phase 19 validation diagnostic and the domain-separability audit. It is a model-selection policy, not a new modeling phase.

## Why this policy exists

The project has consumed the same 2,699 official training rows through many sequential experiments. Phase 19 showed that Phase 15's local advantage over Phase 7 survives three alternate prompt-group assignments, so one permanent fold mapping is not sufficient to explain the Public-LB collapse. At the same time, those alternate assignments reuse the same official rows and are now spent diagnostics.

The practical risk is therefore broader than one bad fold map: a candidate can become increasingly optimized for the distribution represented by the official training set while still failing to transfer to the hidden competition distribution.

The policy must prevent two opposite mistakes:

1. treating the permanent grouped OOF score as a hidden-test oracle; and
2. manufacturing fake validation freshness by repeatedly generating more splits of the same 2,699 rows.

## Frozen reference state

- Competition champion: **Phase 7 gated specialist**.
- Phase 7 OOF balanced accuracy: `0.3700521998508576`.
- Phase 7 Public LB: `0.369`.
- Phase 7 submission ref: `57838845`.
- Phase 15 is not the champion despite OOF `0.4053218990802883`; its Public LB is `0.357`.
- Phase 19 shadows A/B/C are **spent diagnostic folds**.
- The Kaggle Public leaderboard is external evidence only, not a tuning target.

## 1. Freeze the candidate before evaluating it

Every new candidate must have a written contract committed before its competition-facing result is observed.

The contract must state:

- the hypothesis and why it is materially different from a rejected route;
- exact training data and provenance;
- exact model / representation / routing / ensemble rule;
- which parameters are fixed versus trainable;
- official-data fold isolation rules;
- the primary metric and required diagnostic outputs;
- the predeclared transfer / robustness check;
- the stop condition if the candidate fails.

Do not begin with a broad sweep and call the winner the candidate. Hyperparameter, threshold, source-weight, label-subset, routing, or blend searches on consumed validation evidence are not permitted.

A failed candidate may lead to a new candidate only when the hypothesis or mechanism materially changes. A cosmetic retune is not a new experiment.

## 2. Official grouped OOF remains required, but is not sufficient

For historical comparability, continue to report the permanent prompt-grouped 5-fold OOF balanced accuracy.

Requirements:

- no random row split;
- every `prompt_id` remains entirely inside one fold;
- every stage that learns from official text or labels must respect the fold boundary;
- official validation rows must not affect feature fitting, adaptation, routing, calibration, threshold selection, or model selection for that fold;
- preserve all OOF predictions so error overlap and per-class behavior can be inspected.

The permanent OOF score is a **comparison coordinate**, not the sole promotion oracle.

Do not create more alternate prompt-group salts merely because a result is surprising. Phase 19 already tested fold-assignment sensitivity for the critical Phase7/Phase15 case. Additional re-splitting of the same rows does not create a new hidden distribution.

## 3. Every candidate needs one predeclared transfer check

Before running the candidate, choose the smallest transfer / robustness check that matches its failure mode. It must test something other than merely reassigning the same official rows.

Acceptable examples include:

- a source-level or corpus-level holdout when the candidate depends on external data;
- a leave-source-out diagnostic for representation learning;
- an external pre-competition evaluation corpus that was not used to fit the candidate, when labels and provenance make the comparison meaningful;
- for a complementary model, fixed honest-OOF disagreement / conditional-correctness analysis against Phase 7 plus a predeclared ensemble rule;
- a predeclared ablation that removes the suspected shortcut or external component and tests whether the claimed mechanism survives.

The check must be selected before seeing the candidate result. It is evidence about transfer risk, not a substitute hidden leaderboard.

The following do **not** count as independent transfer evidence by themselves:

- another salt over the same 2,699 official rows;
- bootstrap intervals over the same OOF predictions;
- post-hoc per-class slices chosen because they look favorable;
- a domain classifier or threshold designed after seeing the candidate result;
- Kaggle Public LB score.

## 4. Rules for external-data and two-stage candidates

External data is not automatically good or bad. Phase 7 transferred; Phase 15 did not.

For any candidate using external data:

- freeze exact source membership before evaluation;
- record provenance, competition timing, license / terms status, and answer-overlap checks;
- do not admit or remove sources based on the candidate's OOF result;
- report per-class recall so gains caused by covered labels and losses on uncovered labels remain visible;
- predeclare at least one source/domain robustness check appropriate to the candidate.

For two-stage representation learning, a preferred honest structure is:

1. learn a representation from admissible public external data without using official validation rows;
2. inside each official fold, fit any official-data adaptation / classifier only on that fold's training partition;
3. evaluate on untouched official validation prompt groups.

If a stage updates parameters from official text, it is fold-local unless the contract explicitly proves why seeing validation text cannot leak competition-facing information.

## 5. Rules for complementary models and ensembles

A candidate does not need to beat Phase 7 as a standalone model if its purpose is complementary error correction.

Before examining candidate OOF results, freeze the combination rule. Examples: fixed equal-score averaging, a fixed structural gate, or another deterministic rule justified by the candidate mechanism.

Required reporting:

- candidate standalone balanced accuracy;
- Phase 7 balanced accuracy on the same OOF rows;
- ensemble / routed balanced accuracy under the frozen rule;
- disagreement rate;
- `Phase7 only correct` and `candidate only correct` counts;
- per-class recall deltas;
- whether the improvement is concentrated in a narrow external-coverage subset while other labels degrade.

Do not search blend weights, thresholds, gates, class subsets, or routing rules after seeing OOF predictions.

## 6. Promotion gate

A candidate may become a **Kaggle submission candidate** only when all of the following hold:

1. its contract was frozen before the evaluated result;
2. grouped OOF is leakage-safe and reproducible;
3. the candidate has a predeclared transfer / robustness check beyond merely making another split of the official rows;
4. its claimed mechanism is supported by the required diagnostics rather than only one aggregate OOF number;
5. any ensemble or gate was fixed before candidate OOF inspection;
6. data provenance / competition-rule questions are resolved sufficiently for submission;
7. submission preflight passes without using Public LB feedback to alter the model.

A higher permanent OOF score alone is **not** enough for promotion.

## 7. Kaggle Public LB consumption rule

For a promoted candidate, one clean Kaggle submission may be used as an external transfer check after local evaluation is frozen and archived.

After the Public score is observed:

- record it as evidence;
- do not tune thresholds, weights, sources, model parameters, routing, or label subsets toward that score;
- a poor Public result rejects that candidate unless an independently demonstrated implementation / submission bug explains the failure;
- any follow-up model change must start as a materially new frozen candidate contract.

Infrastructure-only resubmission is allowed only when the defect is demonstrated independently of leaderboard score and the intended model predictions were not actually submitted.

## 8. What is permanently spent

Do not present these as unseen evidence for future candidates:

- the permanent Phase 1 grouped fold mapping;
- Phase 19 shadow A;
- Phase 19 shadow B;
- Phase 19 shadow C;
- the observed Phase 7 and Phase 15 Public scores;
- post-result diagnostics already used to explain Phase 15.

They remain valid historical evidence and regression references.

## 9. Current stop list

Until a materially new candidate is frozen under this policy, do not:

- retune or rescue Phase 15;
- reopen Phase 10–12 post-hoc gates;
- reopen Phase 17 balancing;
- use the contaminated Phase 16 final public neural checkpoints as honest OOF models;
- run blind hyperparameter sweeps on the permanent folds;
- mint new prompt-group splits just to obtain a more favorable validation view;
- use Public LB as a model-selection loop;
- submit another model to Kaggle.

## Next authorized step

Brainstorm **one** materially different modeling direction under this policy. Do not open its implementation phase until its candidate contract states the mechanism, fold isolation, transfer check, and fixed promotion evidence.
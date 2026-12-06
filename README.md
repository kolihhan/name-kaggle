> **2026-12-06 — consolidated repository:** `main` contains the current research lineage. Begin with [BRANCH_INDEX.md](BRANCH_INDEX.md), [RULES.md](RULES.md), and [NOW.md](NOW.md). Historical workflows are archived outside the executable workflow directory; see the index. The dated records below remain historical; use the latest authenticated evidence. No new experiment or submission was authorized by the merge.

---

## 2026-12-01 owner approval — controlled NTL training reopened (current; supersedes conflicting historical wording)

The owner explicitly answered "yes" to replacing the blanket NO NEW TRAINING restriction with evidence-driven, budget-bounded controlled training. **For new Name That LLM research only, NO NEW TRAINING is RETIRED as an absolute restriction.** This also resolves the conflict between the Nov17/Nov19 RULES.md approval and older README/EVALUATION_POLICY wording. Historical frozen contracts and their stop decisions are not rewritten.

- Allowed: new supervised heads, task-specific identity encoders, adapter/LoRA or fine-tuning experiments, using official TRAIN only in permitted isolated development environments, or lawfully admitted external training sources. CPU and previously authorized Colab T4 routes may be used; no paid API/compute, unapproved data transfers, or unlimited Kaggle development GPU permission inferred.
- Before each experiment: freeze hypothesis, matched control, exact admissible data, prompt-group/source isolation, actual optimizer/exposure and compute cap, and stopping criterion. Prefer a strong, adequately trained control rather than repeated under-exposed pilots. Release any allocated remote accelerator and report actual cost and measured results.
- Research may proceed on historically spent, prompt-disjoint DEV folds without a pristine external panel; never describe these as independent evidence. Source rights, provider terms, no hidden labels/test training, no raw competition data or credentials in public logs/repo, and frozen historical fold rules remain binding.
- This approval does NOT authorize new official submissions or promote a model without the applicable frozen evidence/score gate. No Public-LB tuning. Preserve .730 attributed public reproduction (#59044358); Private unknown; last authenticated Kaggle GPU 21.41h. Gemma and all other projects' restrictions are unchanged.

---

## 2026-11-13 22:24 MYT — VERIFIED NEW AUTHENTICATED NAME THAT LLM CHAMPION 0.683 (official ref 58295802)

- **FACT — Kaggle Name That LLM official submission ref 58295802 is SubmissionStatus.COMPLETE with authenticated Public Balanced Accuracy 0.683.** Verified by [exact official read-only ledger #43440969485](https://github.com/kolihhan/name-kaggle/actions/runs/43440969485) at 2026-11-13 14:24 UTC. Previous authenticated own best 0.679 (refs 58210835, 58233227). **Actual improvement +0.004 BA (+0.4 percentage points)**. Private BA remains unknown.
- Frozen source: public areebbb/0-684-i-m-better original SHA 5d053f49005df0b2511e07bfb154faf53f22bca130761ac4a17b61aa5939cb00; own inference-only modification SHA 178587738bf3474e78a7701d78254455192a0d16c97815075fa2560e3b695902. Exact private kernel kolihhan/ntl-areeb8-prefit-only-nov13 v1; removed constant 3-row shortcut and prohibited supervised fitting. Real GPU and official submission workflow [#43363342756](https://github.com/kolihhan/name-kaggle/actions/runs/43363342756) SUCCESS. This is an attributed public-source reproduction with no-new-training inference corrections, not a claim of a newly trained attribution method.
- The dated 0.679 BEST claims below are historical, superseded by official 0.683. **DO NOT** duplicate Kaggle ref 58295802 or tune mixture weights, thresholds, model sources or label gates against Public BA. No per-row hidden errors, per-class recalls, independent 18-class transfer, or Kaggle Private score is known.
- Next score milestone 0.700 needs +0.017 BA (1.7 percentage points) beyond 0.683. Prior [mechanism study](artifacts/research/ntl-0700-bottleneck-mechanism-study-20261112.md) suggests within-provider exact-sibling confusion under source/protocol shift, but spent 12-label evidence cannot be used as fresh transfer. Freeze any materially new candidate before independently comparing it with the champion on the same full-18 rows, provenance and runtime checked; no new training under current user constraint.
- Gemma 4 submission 58294231 independently remains official PENDING as of 2026-11-13 14:24 UTC ([exact read-only #43440958380](https://github.com/kolihhan/gemma-4-kaggle/actions/runs/43440958380)); own best scored Gemma is 0.18 (ref 58183466).

---
## 2026-11-12 19:12 MYT — NTL #58268344 FAILED hidden rerun; genuine full-path smoke underway

- **FACT: official Kaggle submission #58268344 is `COMPLETE` with blank Public and Private scores and the explicit error**: `Your notebook hit an unhandled error while rerunning your code. Note that the hidden dataset can be larger/smaller/different than the public dataset`. Authenticated [exact entry diagnostic Action 43206823389](https://github.com/kolihhan/name-kaggle/actions/runs/43206823389) and [ledger Action 43206560337](https://github.com/kolihhan/name-kaggle/actions/runs/43206560337). **A successful official API receipt is not a valid scored result.** Current verified best remains **0.679** (#58210835).
- **FACT: preview was a false-confidence shortcut.** The exact existing own Native Notebook has `preview = emit_known_preview(DATA,None,OUTPUT)`, `assert len(frame) == 3` inside the special preview function, and three `if not preview:` real-inference branches; original private `COMPLETE`/parquet output did **not** exercise full-model inference. The specific hidden-run exception remains **UNKNOWN**; do not claim this shortcut itself was the exception. See exact static code audit [Action 43206823389](https://github.com/kolihhan/name-kaggle/actions/runs/43206823389).
- **EXECUTING: one genuine private Kaggle GPU 3-row full-path smoke**, [Action 43207179461](https://github.com/kolihhan/name-kaggle/actions/runs/43207179461), from the exact already-submitted own Notebook with **only one code change**: disable `emit_known_preview` shortcut, force `preview=False`. All three guards against new supervised Gaussian fitting, Atlas training and `--train-final` are preserved. No new competition submission, no training and no modifications to #58268344. CPU/frozen-source/quota gate passed; GPU run launched; result not yet terminal at last inspection.
- **DECISION GATE:** Inspect genuine full-inference private smoke terminal and allowlisted failure evidence before editing a candidate or using another official submission slot. Do not resubmit the failed unchanged Notebook. Preserve distinct source provenance and no-new-training boundary.

---

# Name That LLM — Kaggle

## 2026-11-12 — New native pretrained NTL one-shot submission actively executing

- **Real frozen candidate built:** published [shakshamkarkiii native ensemble](https://www.kaggle.com/code/shakshamkarkiii/ntl-native-ensemble) exact Notebook SHA256 `2b04b4d7ccdeeaef6ed62a52e24ee6f6f1702a50143c740a6d0a3bbce90e6920`. The implementation pins exact original source + 21 data / 8 kernel / 6 pretrained model mounts. Supervised Gaussian `gauss.fit`, Atlas training and `--train-final` are fail-closed, with the three guard sites verified by source-preflight job `131071659089` at [Action 43185542895](https://github.com/kolihhan/name-kaggle/actions/runs/43185542895). This is an **attributed public-source reproduction**, not independent modeling innovation.
- **Execution checkpoint:** the Action's one-shot `submit` job `131071765979` is still running as of the latest authenticated check. Exact own Kaggle private Notebook slug `kolihhan/ntl-native-frozen-nov12-one-shot` was **not registered yet** at the last read-only status [Action 43186588830](https://github.com/kolihhan/name-kaggle/actions/runs/43186588830) (the owned kernel listing has 129 existing entries); the official owned ledger has **NO NEW REF for this candidate**. Do not claim a new submission until an actual numeric contest receipt appears. Never re-push/resubmit over an active or already-created version.
- **Latest validated official Public BA remains 0.679** (#58210835); MGT (#58233227) tied at 0.679. User requested a new official NTL submission and accepted the inference-only risk; whether the new published ensemble can improve transfer has not been established. Source contract: [native-frozen-nov12](artifacts/candidates/native-frozen-nov12-guarded/CONTRACT.md). No new training authorized.

---


## 2026-11-12 13:34 MYT — runtime failure verified; no justified new submission

- **DONE — authenticated Public best remains 0.679:** baseline `58210835`; MGT `58233227` is now **COMPLETE, 0.679**, delta **0.000**. WeMM `58244483` is COMPLETE **with hidden runtime error and no score**. Lightning `58167751` remains PENDING. [Fresh account evidence](https://github.com/kolihhan/name-kaggle/actions/runs/43149001011).
- **FAILED — real-path v3:** private `ntl-wemm-q14-cuda-bootstrap-smoke-v3` is ERROR; Q14 bootstrap reports CUDA unavailable before model load; no submission output. Code SHA `72430e7d613a870276c1d36238993e5ab496299a2fa2dd13e4846219e921a306`. Lazy initialization alone did not repair it. [Recovered runtime evidence](https://github.com/kolihhan/name-kaggle/actions/runs/43162254900).
- **DONE — preview defect corrected in builder, CPU-tested only:** generated notebooks now bypass the known-answer fixture and enter the real ensemble branch. Three regression tests pass, including synthetic 1/3/64-row control flow, string/list notebook source, source-drift rejection and preservation of other cells. This is **not model inference, scale validation or a completed GPU repair**. Existing submitted notebooks are unchanged.
- **NOT EXECUTED — new submission / GPU / training:** no candidate passes both real full-model preflight and numerical expected-advantage gates. WeMM has no measured same-row gain or complementary-error evidence against 0.679. MGT tied; do not retune or repeat it.
- **DONE — resources checked:** GPU balance 12.74h at 11:33 MYT; NTL submission allowance 5 at 13:34 MYT. This session used **2 new read-only Actions, 0 Kaggle GPU runs, 0 submissions, 0 training**. Raw private source/logs remained ephemeral; only derived facts were emitted.
- **UNKNOWN — CUDA root cause:** static import/environment analysis found no direct module-level CUDA-mask assignment; it did not exclude indirect environment, interpreter/build or device-mapping failure. Cheapest discriminating runtime check is parent vs exact Q14 child CUDA visibility/build/mapping **before weight loading**, followed by the same full pipeline only if that check passes. Do not spend a full run without an advantage case.

The dated sections below are retained history; this entry supersedes their pending-state claims.

---

## 2026-11-12 — WeMM official hidden rerun FAILED; no new score

**Verified from Kaggle's own detailed submission record:** WeMM ref `58244483` is `COMPLETE` **with a hidden Notebook unhandled exception and NO Public Score**. The original 3-row preview took an exact-fixture shortcut and never ran the actual model ensemble. Full paginated asset metadata confirms Qwen and WeMM native directories exist; the actual exception remains unobserved. A **private, no-submission, no-training full-path 3-row smoke** `kolihhan/ntl-wemm-fullpath-3row-smoke-v1` version 1 was created with a one-hour GPU cap and initial state `QUEUED`. Do not claim it passed before checking its actual terminal status and logs. Existing best valid official Public BA stays **0.679** (`58210835`); MGT `58233227` and Lightning `58167751` were still `PENDING` at the last authenticated check. [Full failure analysis and run IDs](artifacts/research/ntl-wemm-hidden-rerun-failure-20261112.md).

New **114-test matched-prompt sibling audit** is [here](artifacts/research/ntl-sibling-signals-paired114-20261112.md); purely descriptive, not a candidate/score. No Kaggle competition submission or model training occurred in this research follow-through.

---

## NEW official submission — MGT-v1 `58233227` (score pending)

**Authenticated Kaggle acceptance:** `58233227` submitted at **2026-11-11 09:44:14 UTC**, status **`PENDING`**, no publicScore yet, verified by [Kaggle ledger and private Notebook snapshot #42998099464](https://github.com/kolihhan/name-kaggle/actions/runs/42998099464). Private Notebook `kolihhan/ntl-margin-gated-transport-v1` preview **COMPLETE**; this does **not** prove hidden inference complete.

This is an **exploratory, no-new-training inference change**, not a second copy of the same champion and not a new pretrained model: one continuous, label-agnostic confidence gate shrinks the existing Sinkhorn category-prior correction on high-margin rows, retaining original pretrained weights, all source inputs and three hard no-training guards. Strict synthetic and source-hash preflight succeeded. The user expressly authorized one new official submission despite the missing independent full-18 held-out benchmark. [Frozen algorithm contract](https://github.com/kolihhan/name-kaggle/blob/research/attribution-bottleneck-review-20261106/artifacts/candidates/margin-gated-transport-v1/CONTRACT.md) · [Exact submission report](https://github.com/kolihhan/name-kaggle/blob/research/attribution-bottleneck-review-20261106/artifacts/candidates/margin-gated-transport-v1/SUBMISSION_20261111.md).

**Best VERIFIED Public BA remains 0.679** (`58210835`). Do not infer new MGT-v1 Public BA, Private BA or generalization until Kaggle publishes them. Do not retune or resubmit MGT-v1 based on the Public leaderboard.

---

## Current validated Kaggle Champion — 0.679 (2026-11-11)

| Field | Authenticated value |
|---|---|
| Our official best Public Balanced Accuracy | **0.679** |
| Competition submission | **`58210835`** |
| Official status | **COMPLETE**; Private Score not yet available |
| Previous verified Public best | 0.668 (`58022340`, `58045266`) |
| Improvement | **+0.011** absolute BA / **+1.1 percentage points** |
| Exact official evidence | [GitHub Actions #42874538415, attempt 2](https://github.com/kolihhan/name-kaggle/actions/runs/42874538415) |
| Candidate lineage | Attributed inference-only reproduction of Ozertuu's publicly titled "0.683" solution; **not our independent scientific invention** |
| Historical second pending candidate | `58167751` still PENDING at latest official check |

[Full reproducibility, source SHA and ledger evidence](artifacts/candidates/public-ozertuu-0683-guarded-repro/OFFICIAL_SCORE_20261111.md). This is an **our-account Public LB result**, not independent proof of hidden Private LB transfer. Do not interpret the author's 0.683 title as our score, or tune to close that gap. Existing `NO NEW TRAINING` boundary remains active.

---

## Current research decision — independent evaluation gate (2026-11-11)

**Latest nine-source evidence (2026-11-11):** [authenticated read-only scan #42993607587](https://github.com/kolihhan/name-kaggle/actions/runs/42993607587) qualified **0/9 public candidates** for a new, unseen, source/served-model-qualified 18-label holdout. `prvsiyan` has 18-label 300-prompt blocks but is a **direct incumbent input**; `lxdlxdlxd` has strong per-call provenance but only **13/18** labels; `crtproduction` merged 18-class source's latest file/version metadata remains unverified. [Detailed matrix](https://github.com/kolihhan/name-kaggle/blob/research/attribution-bottleneck-review-20261106/artifacts/research/ntl-18class-independent-validation-gate-20261111.md) and [Issue #1](https://github.com/kolihhan/name-kaggle/issues/1). No new GPU, training or competition submission.

**Research promotion status: BLOCKED, not failed as a scored model.** The existing 0.679 champion is a verified Kaggle **Public** result but is an **attributed external reproduction**. No admissible, still-unseen, protocol-documented **18-label** same-row independent benchmark has been established against this champion. Historical OOF and previously inspected external datasets do not become fresh by being re-split.

Most recent finished Kimi control (80 matched high/off pairs, 160 examples): **52.50% vs 28.75% Kimi recall**, paired difference **+23.75 pp**, exact McNemar **p = 0.010973563**; the **prespecified requirement p < 0.01 was not met**. This is exploratory evidence of generation-channel sensitivity, **not causal attribution, a new model, or a competition score**. [Exact result and unchanged decision rule](artifacts/research/ntl-kimi-protocol80/RESULT.md).

Next work is strictly **data/provenance qualification**, not another micro-experiment, source-weight patch, GPU training or Kaggle submission. [18-label evidence readiness audit](artifacts/research/ntl-18class-independent-validation-gate-20261111.md) · [Updated evaluation-policy interpretation](EVALUATION_POLICY.md) · [Single actionable data-gate issue #1](https://github.com/kolihhan/name-kaggle/issues/1). Current **NO NEW TRAINING** restriction remains binding.

---

Working repository for the Kaggle competition **Name That LLM**: identify which of 18 language models generated each passage.

Competition: https://www.kaggle.com/competitions/name-that-llm

## Project mission and operating model — competitive research, not a copying or auditing treadmill (2026-11-10)

### North star — FOUR required outcomes

1. **Competitiveness:** improve **our own actual official Kaggle result** beyond the latest verified 0.679 Kaggle account record, while distinguishing external reproductions from independent scientific progress, without targeting the observed Public leaderboard through adaptive patches. Protect against private-distribution collapse.
2. **Technical strength:** create and substantiate a materially different **model-attribution representation, inference mechanism or decision architecture**. Reproducing a publicly stronger notebook, changing blend weights or adding audit workflows alone is not an original advance.
3. **End-to-end delivery:** research question → falsifiable mechanism → exact runnable implementation → genuinely meaningful full-stack and transfer checks → frozen Kaggle Notebook → accepted official submission ID → terminal score / failure decision.
4. **Resource discipline:** no further user-funded repeated model training or unnecessary GPU use; prioritize existing public/pretrained and prefit assets, existing outputs, bounded CPU checks, and the competition's inference environment. The user's standing **NO NEW TRAINING** authorization boundary remains in force; new neural training, supervised readout fitting, or calibration fitting are prohibited until they explicitly authorize otherwise. A strong hypothesis is not permission to train.

The goal is **real competitive results AND independently justified technique**, not activity volume. Winning by reproducing someone else's code is useful as a benchmark or fallback, **not** the research result.

### What the task actually is

- Predict exact generator among 18 models across six providers. Balanced accuracy is mean per-label recall, so success on large easy provider families cannot hide poor sibling recall.
- Hidden test prompts are unseen; test rows per model and per prompt are not promised to match the almost-full 18-model groups in train.
- The observed source/domain shift and within-provider sibling ambiguity are **candidate bottleneck hypotheses**, not fully proven causal explanations.
- The Kaggle Code Competition reruns an internet-disabled Notebook on ~4k hidden passages, max 9h CPU/GPU, requiring submission.parquet (id, model).
- Public LB is only about 40% of the hidden test; the remaining ~60% determines Private standings. Do not treat Public score, local OOF, or a notebook title as proof of private transfer.

### Four linked components

| Component | Function | Required evidence |
|---|---|---|
| **Champion** | Exact pinned strongest *our-account terminal* submission, with external-source attribution where applicable. | Official ID, terminal score, full asset/code provenance. |
| **Failure diagnosis** | Determine which sibling pairs/source shifts the champion fails on, and which apparent improvements are merely prompt-group shortcuts. | SAME-ROW comparison of honest held-out predictions, class/pair errors, source holdout and prompt-subset stress. No extrapolation from unavailable logits. |
| **Mechanism research** | Pursue ONE new source of **conditional information beyond the champion**, preferably prompt-robust sibling evidence or genuinely independent representations, not post-hoc threshold/weight tuning. | Explicit hypothesis, null/negative control, what would falsify it, frozen inference rule, paired rescue-vs-regression counts, predeclared transfer gate. |
| **Production-quality Kaggle delivery** | Package only a promoted candidate as a completely runnable offline Notebook and evaluate it once. | Full-stack integration test, stable frozen code/assets, one valid Parquet, one unique official submission, terminal score and close decision. |

A copied high-scoring notebook can improve the Champion, but **is not a substitute** for the mechanism-research component.

### MPCF research bet — evaluated, rejected for current frozen representation

The **Matched-Prompt Contrastive Fingerprinting** proposal uses reference answers by two exact models for the same prompt to subtract shared prompt variation. It requires no hidden-test prompt groups, but **does require** provenance-audited, paired, externally labeled references. Original pure inference primitive: [scripts/matched_panel_evidence.py](scripts/matched_panel_evidence.py).

**Real result, not a breakthrough:** [MPCF frozen one-shot experiment](artifacts/research/mpcf-inference-only/RESULT.md) completed on external SWEeper short-text source with a deterministic char-hash encoder, matched vs prompt-shuffled vs unpaired-prototype controls. Across all three 196/199/200-pair public cohorts, the true-paired method **lost to both controls** on prompt-heldout binary BA. E.g. Luna/Sol: matched **0.5763**, shuffled **0.5847**, unpaired **0.7627**. **REJECT** the exact tested method, not all possible pretrained semantic encoders. No full 18-class/strong-anchor testing or Kaggle promotion is supported.

**More consequential finding:** a simple reference-median answer-length baseline achieved **0.9492** binary BA for Luna/Sol and **0.8292** for Sol/Terra on the same software-repair source. That suggests strong collection-protocol / response-budget confounding risk or model-intrinsic length preference; current source metadata does NOT distinguish these causes. The public dataset declares `License(s): other` and provenance is not a proof of unrestricted redistribution. No raw responses are copied into this repository.

**New bottleneck to resolve before architecture escalation:** crossed **generator identity × generation channel** evidence, with same model+prompt across documented settings and sibling model comparison under identical settings. If those reference cells are unavailable, stop at **BLOCKED_BY_IDENTIFIABILITY**, not threshold tuning or a made-up "novel model fingerprint". See current [NOW.md](NOW.md) for status and the frozen [Research Doctrine](RESEARCH_DOCTRINE.md).

### Reference-derived anti-shortcut gate: xiewenwei29, 本队踩坑记录

The public Notebook xiewenwei29/name-that-llm (read-only public Kaggle source pulled and inspected on 2026-11-10, audit workflow 42774976150) states:

- Its nearly complete train prompts (149 groups with 18 rows, one with 17) make one-to-one assignment methods look unusually attractive.
- In its **SVC-only** local stress experiment simulating 1–8 rows per prompt, argmax BA was **0.4658 ± 0.0147** versus Hungarian postprocess BA **0.4556 ± 0.0144**. The full-prompt **different condition** showed 0.5742 with postprocessing. These numbers must not be compared as one controlled test across conditions.
- The report attributes dense cluster mergers to prompt estimation and explicitly warns its SVC-only evidence **does not prove** the residual adjustment helps the full ensemble. It discloses TF-IDF previously fit before CV split in an old exploratory result and an unrun public Quick Save with incomplete pretrained assets.

**Mandatory consequence:** no hidden assumption of one answer per model per prompt, no promotion from complete-prompt OOF, no standalone-component result advertised as whole-system gain, no leaking full-data preprocessing into OOF, and no claimed submission success based on Quick Save or unmounted assets. Exact hidden prompt grouping is unknown.

### Execution plan — one active innovative candidate, not infinite phases

**P0: Close the real Kaggle score.** For official submission **58167751** (Lightning public 0.681 reproduction), continue **read-only** ledger verification until terminal. Last authenticated Nov 10 15:23 MYT: Kaggle Notebook v2 COMPLETE, entry PENDING, Public Score blank. Report the actual score, not upstream author's 0.681.

**P1: Identify genuine incremental information.** Start from our frozen champion and already-computed research results. Audit which **same-row** intermediate outputs survive (OOF predictions/logits, subgroup correctness, external source pairs); explicitly distinguish available artifacts from vanished temporary runner caches. Form one global bottleneck claim and a serious counter-hypothesis. Candidate direction: **uncertainty-targeted within-provider attribution based on an independently informative frozen representation** — only if its conditional error-correction signal can actually be demonstrated. Do not recycle rejected prompt centring, Short-TRACE, CDA, DeTeCtive/LUSR, or brittle Hungarian rules with cosmetic changes.

**P2: Prove it before committing GPU resources.** Use existing score/prediction artifacts and cheap independent CPU contrasts where possible. Require aligned champion-vs-new component disagreements, per-label rescue/regression, prompt-disjoint and **partial-prompt / source-shift** robustness, matched control (e.g., shuffled candidate evidence), and full-stack not standalone uplift. Pre-register the comparison and stop rule. If no aligned artifacts exist, state the evidence gap; authorize at most one justified **frozen inference-only** extraction after a cost review, not repetitive training or fictitious numbers.

**P3: Engineer a different capability, not another arbitrary blend.** Freeze a rule/mechanism prior to using held-out outcomes: specify when it can override champion, why the evidence is causally or conditionally distinct, and an abstain/fallback invariant. Package with exact public weights, offline install/dependencies, 9h budget, complete hidden schema and reproducible source hashes. If independent evidence fails, CLOSE the lane, even if a Public title elsewhere looks promising.

**P4: One official submission and decision.** Submit the scientific candidate exactly once when all gates pass; confirm actual ID and terminal score. A win updates Champion; a loss is evidence against that frozen candidate, not a reason to tweak coefficients using Public LB. Record external reproduction vs original technique separately.

### Operating contract

- Existing EVALUATION_POLICY.md and RESEARCH_DOCTRINE.md remain binding; repeatedly reused 2,699-row OOF folds and shadow folds are spent *diagnostics*, not fresh holdouts.
- Keep one active hypothesis/contract, one set of executable code, one source of truth for official results and status, and ONE next action. Reuse scripts/CI; do not multiply job-specific workflows or status reports.
- No new training; no repeated GPU pilots; no extrapolated gains, fabricated ranks/scores, hidden-label assumptions, or local LB tuning.
- Reproducing a genuinely stronger full pretrained public solution is allowed as a **separately labeled competitive fallback**, not the research strategy and not an original contribution.
- Preserve data security and Kaggle participation rules. The repository is public by user choice but historical competition-data exposure remains unresolved; no new official data/credentials/private outputs in Git.
- Active branch research/attribution-bottleneck-review-20261106 contains the live ledger (NOW.md); default main may be stale and must not silently supersede it.

**Stop conditions:** no admissible distinct evidence → report why; no mechanism-level full-stack improvement → reject; Kaggle unsupported/inaccessible assets → block; submission terminal → score and close. **Passing CI, writing research plans, or creating more workflows do not count as competitive progress.**

---

## Current state

### Phase 1 — frozen validation contract

- Official training data: **2,699 rows / 150 prompts / 18 models**.
- Validation: deterministic **5-fold `GroupKFold(prompt_id)`**.
- Prompt overlap between train and validation: **0 in every fold**.
- Metric: **balanced accuracy**.
- Best Phase 1 classical baseline: char TF-IDF (1–5) + balanced LinearSVC, OOF **0.31930**.
- Permanent fold fingerprint: `bf6f47bfaeebdf817a1f7972b54deabbe5e54fb087c77753b6361970d0c9ee0d`.

### Phase 2 — external data

The audited 2,503-row GPT/Gemini source improved the weak sparse baseline:

| Experiment | Balanced accuracy | Δ |
|---|---:|---:|
| Official only | 0.31929 | — |
| Official + 2,503 external | **0.34116** | **+0.02187** |
| Official + balanced 1,120-row slice | 0.33597 | +0.01668 |

This was an admission signal for representation-matched testing, not proof that the source helps every model.

### Phase 3 — frozen ModernBERT gate

| Condition | Balanced accuracy | Δ |
|---|---:|---:|
| Official only frozen ModernBERT | **0.30224** | — |
| Frozen ModernBERT + 2,503 external | **0.29041** | **-0.01183** |

**Decision:** the external source fails the encoder-stage admission gate.

### Phase 4 — official-only trainable ModernBERT

| Model / representation | OOF balanced accuracy |
|---|---:|
| Phase 1 char TF-IDF | **0.31930** |
| Phase 3 frozen ModernBERT | **0.30224** |
| Phase 4 trainable ModernBERT | **0.25781** |

**Decision:** reject this full-fine-tuning recipe. Do not respond with a blind hyperparameter sweep.

### Phase 5 — official-only style multiview

| View | OOF balanced accuracy |
|---|---:|
| Char TF-IDF + LogisticRegression | 0.32967 |
| Word TF-IDF + LogisticRegression | 0.28669 |
| Numeric style + LogisticRegression | 0.29008 |
| Equal geometric-mean blend | **0.34821** |

The blend improved Phase 1 by **+0.02891**.

### Phase 5b — canonical official-only strong sparse anchor

A single fold-local feature union was evaluated with no external data:

- char TF-IDF 1–5
- word TF-IDF 1–2
- boundary-char TF-IDF 3–5
- punctuation-aware TF-IDF
- deterministic style features at weight `0.2`
- balanced `LinearSVC(C=1.5)`

| Model | OOF balanced accuracy | Δ vs Phase 1 |
|---|---:|---:|
| Phase 5 equal LR blend | 0.34821 | +0.02891 |
| **Phase 5b strong sparse anchor** | **0.36709** | **+0.04779** |

Fold scores: `0.38333 / 0.34444 / 0.37593 / 0.38148 / 0.35032`.

**Decision:** keep **0.36709** as the canonical official-only base anchor.

Do not tune toward the independently observed public `0.37560` as if it were a same-fold target. That public result used `StratifiedGroupKFold(shuffle=True, random_state=42)` with a different fold mapping; this repo keeps its permanent `GroupKFold(prompt_id)` mapping unchanged.

### Phase 6 — strong sparse + audited external

The exact Phase 5b model was retrained with all 2,503 audited GPT/Gemini external rows added to every official training partition. Validation remained untouched official rows only.

| Condition | OOF balanced accuracy | Δ vs Phase 5b |
|---|---:|---:|
| Official-only Phase 5b | **0.36709** | — |
| Phase 6 + 2,503 external | 0.35967 | **-0.00742** |

The result is asymmetric:

- externally covered 8-label mean recall: `0.40833 → 0.50917` (**+0.10083**)
- uncovered 10-label mean recall: `0.33409 → 0.24008` (**-0.09402**)

**Decision:** reject global external augmentation for the strong-sparse path. The corpus contains useful specialist signal for represented GPT/Gemini classes, but global inclusion hurts uncovered classes enough to reduce balanced accuracy.

### Phase 7 — gated 8-class external specialist

Phase 7 isolates the same audited external corpus in a separate 8-class specialist. The official-only Phase 5b anchor makes the covered-vs-uncovered decision first; the specialist may replace the exact label only when the anchor already predicts one of the 8 externally covered GPT/Gemini labels. No threshold or blend weight is tuned.

| Condition | OOF balanced accuracy | Δ vs Phase 5b |
|---|---:|---:|
| Reproduced Phase 5b anchor | **0.367089** | — |
| **Phase 7 gated specialist** | **0.370052** | **+0.002963** |

The structural gate behaved as intended:

- covered 8-label mean recall: `0.40833 → 0.41500` (**+0.00667**)
- uncovered 10-label mean recall: `0.33409 → 0.33409` (**0.00000**)
- all 10 uncovered per-model recall deltas: exactly **0**
- anchor predicted uncovered on 1,470 rows; all 1,470 remained untouched
- specialist changed 454 rows, correcting 110 anchor mistakes while breaking 102 anchor-correct rows: net **+8** correct rows

**Decision:** promote Phase 7 under the frozen contract. **0.3700521999 is the current best CPU OOF system**, while Phase 5b remains the canonical official-only base anchor.

Do not tune the gate, covered-label set, external sample count, class weights, or SVC C on these permanent folds. The gain is valid but modest; the next useful experiment must add genuinely different information or representation.

See:

- `artifacts/phase7/CONTRACT.md`
- `artifacts/phase7/gated_specialist.json`
- `artifacts/phase7/RESULT.md`

### Phase 8 — conservative external coverage audit

The previously targeted `maniceet/name-that-llm-openrouter-openai-generations` source was tested through both anonymous and authenticated Kaggle routes and returned HTTP 403. It remains access-blocked, not merely parser-blocked.

A public replacement corpus, `olegzholobov/name-that-llm-response-corpus`, was audited instead. Its frozen archive covers all 18 labels. The short view contains 24,025 mechanically clean response cells with zero exact or normalized-text overlap against the official 2,699 training answers.

A conservative provenance rule was frozen before any model run:

1. source rows are 100% license-known;
2. source rows are 100% output-terms-clear;
3. source rows have 100% exact prompt provenance;
4. the retained source/prompt bank is independently evidenced as public before the competition opened on 2026-10-14;
5. only labels not covered by the Phase 7 specialist are retained.

That produced **2,921 unique responses** across five labels:

| Label | Rows |
|---|---:|
| claude-opus-4-6 | 1,934 |
| glm-5.3 | 200 |
| glm-5.3-flash | 284 |
| kimi-k3 | 317 |
| qwen3.8-max | 186 |

Official train does not expose prompt text, so accidental prompt identity between these public pre-competition prompts and hidden official prompt groups cannot be mathematically ruled out. The defensible statement is narrower: the retained sources/prompt banks predate competition launch and their answer texts have zero exact/normalized overlap with official training answers.

**Decision:** Phase 8 is a reusable provenance/data-audit result, not a promoted model.

See `artifacts/phase8/PHASE8.md` and `artifacts/phase8/response_corpus_audit.json`.

### Phase 9 — pre-competition five-class gated specialist

Phase 9 tested the 2,921-row Phase 8 candidate exactly once under a frozen contract. It stacked a five-class specialist on top of the reproduced **Phase 7 final OOF**. The second gate could only change predictions already inside these five labels:

- `claude-opus-4-6`
- `glm-5.3`
- `glm-5.3-flash`
- `kimi-k3`
- `qwen3.8-max`

No threshold, class-weight, `C`, feature, label-set, row-selection, or gate sweep was performed after seeing the result.

| Condition | OOF balanced accuracy | Δ vs Phase 7 |
|---|---:|---:|
| Reproduced Phase 7 | **0.3700521999** | — |
| Phase 9 gated specialist | 0.3659781258 | **-0.0040740741** |

The safety invariants held:

- all 13 labels outside the five-class specialist retained exactly the same recall;
- Phase 7 predictions outside the gate were never changed;
- 2,699 OOF rows / 2,699 unique IDs / zero nulls;
- gate changed 182 rows, rescuing 27 mistakes and breaking 38 correct Phase 7 predictions: net **-11** correct rows.

Per-label recall delta inside the gate:

- `claude-opus-4-6`: `-0.0200`
- `glm-5.3`: `-0.0267`
- `glm-5.3-flash`: `-0.0133`
- `kimi-k3`: `+0.0200`
- `qwen3.8-max`: `-0.0333`

**Decision: REJECT Phase 9.** Clean, pre-competition external data did not transfer strongly enough under this five-class sparse specialist. Do not rescue this route with post-hoc tuning on the permanent folds. **Phase 7 remains the current best system at 0.3700521999.**

See:

- `artifacts/phase9/CONTRACT.md`
- `artifacts/phase9/precompetition_specialist.json`
- `artifacts/phase9/RESULT.md`

## Canonical workflow

```text
EVALUATION_POLICY.md      Frozen future candidate-selection / transfer rules
data/                     Official competition data and audited external snapshots
scripts/                  Reproducible audit / fold / experiment code
artifacts/phase1/         Frozen validation audit and baseline evidence
artifacts/phase2/         External-data reconnaissance and ablations
artifacts/phase3/         Frozen encoder contract, result, and decision
artifacts/phase4/         Trainable encoder contract, result, and decision
artifacts/phase5/         Style/multiview contract, result, and decision
artifacts/phase5b/        Canonical official-only strong sparse anchor
artifacts/phase6/         Global strong-sparse external transfer rejection
artifacts/phase7/         Current best gated external-specialist CPU system
artifacts/phase8/         External provenance and coverage audit
artifacts/phase9/         Rejected pre-competition five-class specialist
.github/workflows/        Execution wrappers plus historical diagnostics
```

Key scripts:

- `scripts/bootstrap_data.sh` — restore official competition data.
- `scripts/make_folds.py` — recreate the permanent grouped folds.
- `scripts/audit_gpt_gemini_external.py` — reproduce the 2,503-row external audit.
- `scripts/run_external_ablation.py` — reproduce Phase 2.
- `scripts/run_frozen_encoder_ablation.py` — reproduce Phase 3.
- `scripts/train_modernbert_cv.py` — reproduce Phase 4.
- `scripts/run_style_baseline.py` — reproduce Phase 5.
- `scripts/run_strong_sparse_anchor.py` — reproduce Phase 5b.
- `scripts/run_strong_sparse_external.py` — reproduce Phase 6.
- `scripts/run_gated_specialist.py` — reproduce Phase 7.
- `scripts/phase8_audit_response_corpus.py` — reproduce the Phase 8 response-corpus audit.
- `scripts/run_phase9_precompetition_specialist.py` — reproduce the frozen Phase 9 negative experiment.

## Validation contract

Do **not** use a random row split. Rows sharing a `prompt_id` must stay in the same fold.

The permanent prompt-grouped 5-fold OOF remains required for historical comparability, but after repeated adaptive use it is **not the sole future promotion oracle**. Phase 19's three alternate assignments are also spent diagnostics; repeatedly minting more splits of the same 2,699 rows does not create a new hidden distribution.

All new candidate selection is governed by `EVALUATION_POLICY.md`: freeze the candidate before evaluation, preserve fold isolation, require one predeclared transfer/robustness check beyond re-splitting official rows, and never use Kaggle Public LB as a tuning loop.

External data is admitted stage by stage. An uplift under one representation or weak baseline does not automatically authorize the same source elsewhere.

## Next experiment

Keep Phase 7 frozen at **0.3700521999**. Phase 9 showed that simply adding a second sparse specialist for the newly audited Claude/GLM/Kimi/Qwen data is not enough.

Do **not** respond by tuning Phase 9's threshold, class subset, SVC C, external sample weights, or gate on the permanent folds.

The next experiment should require a genuinely different source of information, for example:

1. new trustworthy data for the still-uncovered weak labels (`claude-fable-5`, `claude-opus-4-8`, `claude-opus-5`, `claude-sonnet-5`, `gemini-3.7-flash`); or
2. a materially different representation/model family with complementary OOF errors, frozen and evaluated under `EVALUATION_POLICY.md`.

The blocked Maniceet source stays out until its Kaggle access state changes and its raw rows can be audited directly.

## Data attribution

The competition Data page lists the official dataset under **CC BY-SA 4.0**. See `data/README.md` for source and attribution. External source attribution and provenance are recorded in `artifacts/phase2/` and `artifacts/phase8/`.

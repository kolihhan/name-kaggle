> **Dot V3 · 2026-12-20 MYT：** [CONTEXT.md](CONTEXT.md) 是本轮执行入口。原单必要只读核验每轮最多一次，取代旧每日 monitor 上限；不放宽免费、凭据、数据、并发、许可、正式提交或最终排名审批。历史门槛及已验证结果保留。

> 2026-12-20 · Dot 先读 [CONTEXT.md](CONTEXT.md) 顶部和 [STATUS.md](STATUS.md) 当前项。旧队列按实测终态关闭。保留授权、免费额度、隐私、审批与排程。

## 2026-12-14｜当前所有者授权：免费私有 GPU 与正式提交

本节取代仓库、历史记录和旧调度里与 GPU、逐次审批和提交门槛冲突的条款。历史结果原样保留。

- 可自行用已确认的 Kaggle 免费 GPU 周额度发起 private run，不需逐次审批；免费额度或费用无法确认就不启动。仅使用仓库自有 GitHub Actions；Kaggle token 只在受信 workflow 内使用，不读取、打印或复制 secrets。禁止付费、Codex、外发竞赛数据或手动接触隐藏数据。
- 每场每个 MYT 日最多一次常规正式提交。精确同一版本的非提交 private run 必须端到端成功，输出格式合法、用时在比赛上限内，并满足许可证和官方比赛规则。提交前在活跃分支 `STATUS.md` 写明改了什么、预期什么、什么结果就放弃；没有改动的首个 baseline 如实写「无改动」。有本地同样本对照就附上，没有不挡提交，也不冒称提分。
- 达标后可直接正式提交并追到官方结果；先核当日配额和已有回执。启动或提交状态不明时不重发。公开发帖和选择最终计入排名的 submission 仍需所有者确认。

NTL 以已归属的 0.730 为竞争参考，后续候选只改一处；这不等于每次必须提供本地同样本对照。

---

## 2026-12-02 — owner continuation: component reuse, independent system design

Following the explicit proposal to allow lawful public task-specific weights without copying the champion system, the owner said "gogo". Treat this as approval of component-level reuse (including separately admissible public weights also used by a public high-scoring solution), not approval of a full champion fork, champion-specific patch, borrowing champion predictions for training, or official submission. This narrowly supersedes the previous blanket exclusion of champion-shared weights, but does not waive asset license, upstream data/protocol provenance, no paid compute, independent evaluation, or submission authorization. Attribute every reused component and distinguish independently implemented orchestration/fusion from independently trained weights. Official-train exposure by a prefit checkpoint invalidates using the same rows for clean OOF claims; require fold-specific evidence or holdout not seen by components. Do not spend GPU on a weak isolated prototype. First build a coherent complete full18 design using individually qualified high-strength components. No further generic .37-level research.

---

## 2026-12-02 owner correction — competition-first research

Owner explicitly rejected continuing experiments around .37 local BA: "我们捣鼓再怎么样好 也才 0.37 不要浪费时间". Target >=.760 official performance remains unchanged. Stop weak official-only small-model/feature/loss/backbone/scaling studies as a primary lane. A study with an academically interesting incremental gain is not sufficient justification for compute. First identify the mechanisms and training evidence that put independent systems in the competitive score range; prioritize a complete standalone system, not a champion patch. Existing public .730 remains a benchmark only. Public-code research may inspect high-performing designs and verify new independent task-specific assets; no executing borrowed champion code or using its predictions/weights, no unverified external training, no paid compute, no new official submission without specific approval. No invented equivalence between local and Public BA. A new expensive experiment must have a concrete competitive-strength justification, realistic full-system compute budget, and admissible assets. If none exist, state the real blocking constraint rather than resume .37-level experiments.

---

## 2026-12-02 owner decision — independent model research, no champion patches

Owner explicitly stated: "0.73 is champion but maybe not the best , we no patch ok? we build we research" and confirmed "yes" to the independent research principles. This is the prospective active research direction. Preserve previous evidence and all frozen historical contracts.

- Public .730 (#59044358, attributed reproduction) is a competitive reference, NOT the architecture to modify, an optimization target for thresholds, or a mandatory dependency. No champion-specific error specialists, gates, masks, reranking, blending or other patches to that system. Do not build on its predictions or tune against its errors.
- Build an independently designed attribution system from admissible data, pretrained backbones and original trainable representations/objectives. Self-designed ensembles are permitted when justified as a coherent independent architecture, not patches to borrowed champions. Target >=.760 official performance; private unknown.
- Research model mechanisms (generation style, token-level evidence, same-family identity, cross-prompt identity transfer), not endless loss/feature tweaks or leaderboard fitting. Use meaningful matched controls and sufficiently trained models. A compute-limited screen may reject its exact recipe but cannot establish a model-family ceiling or substitute for adequate training.
- Do not run small-model pilots merely to create activity or underexpose large backbones because of a short session limit. Before full training, budget the intended complete exposure and validation, including safe private checkpoint/resume if permitted. If budget cannot support the planned test, state the limitation rather than silently shrinking the science. No new paid compute or Kaggle development GPU authorization; prior data-security, provenance, grouped isolation, independent-evidence and explicit submission boundaries remain.
- Champion comparison, where honest same-row data are available, is a benchmark only, not a dependency of the independent research design. Existing .730 and earlier submissions remain unchanged. Research can proceed without fitting to champion outputs or creating another external dataset hunt.

---

## 2026-12-01 owner approval — controlled NTL training reopened (current; supersedes conflicting historical wording)

The owner explicitly answered "yes" to replacing the blanket NO NEW TRAINING restriction with evidence-driven, budget-bounded controlled training. **For new Name That LLM research only, NO NEW TRAINING is RETIRED as an absolute restriction.** This also resolves the conflict between the Nov17/Nov19 RULES.md approval and older README/EVALUATION_POLICY wording. Historical frozen contracts and their stop decisions are not rewritten.

- Allowed: new supervised heads, task-specific identity encoders, adapter/LoRA or fine-tuning experiments, using official TRAIN only in permitted isolated development environments, or lawfully admitted external training sources. CPU and previously authorized Colab T4 routes may be used; no paid API/compute, unapproved data transfers, or unlimited Kaggle development GPU permission inferred.
- Before each experiment: freeze hypothesis, matched control, exact admissible data, prompt-group/source isolation, actual optimizer/exposure and compute cap, and stopping criterion. Prefer a strong, adequately trained control rather than repeated under-exposed pilots. Release any allocated remote accelerator and report actual cost and measured results.
- Research may proceed on historically spent, prompt-disjoint DEV folds without a pristine external panel; never describe these as independent evidence. Source rights, provider terms, no hidden labels/test training, no raw competition data or credentials in public logs/repo, and frozen historical fold rules remain binding.
- This approval does NOT authorize new official submissions or promote a model without the applicable frozen evidence/score gate. No Public-LB tuning. Preserve .730 attributed public reproduction (#59044358); Private unknown; last authenticated Kaggle GPU 21.41h. Gemma and all other projects' restrictions are unchanged.

---

## 2026-11-19 owner clarification — separate research permission from promotion evidence

**Do not block NTL research, training, mechanistic CPU/GPU work or a hypothesis-driven one-shot submission solely because a previously unseen 18-class same-row evaluation panel is absent.** That instruction was incorrectly imposed by a previous assistant, and is superseded for new prospective work by the actual 2026-11-17 owner-authorized local sanity-only candidate gate and NTL training exception recorded below. This correction does not rewrite already completed experiments or their frozen stop rules.

- **Research START:** use the existing official TRAIN 2,699 / 150 prompts for fresh, strictly prompt-group-disjoint mechanism diagnostics, or lawfully admissible external corpora with honest source attribution. Reused examples are DEV evidence, not independent generalization. Model-class changes and authorized NTL training are permitted; don't declare "no GPU/training" as a blanket research policy. Colab GPU training from admissible external data was authorized; new Kaggle exploratory development GPU remains restricted separately.
- **Research DECIDE:** require a clear hypothesis vs competing explanation, a strong frozen control in the *same* evaluation domain whenever technically available, measurable rescues/regressions, runtime, and declared kill condition. Low-sample tests can falsify a mechanism without certifying 18-way hidden BA. No invented 0.702 OOF and no repeated spent-fold tuning.
- **Candidate SCORE:** after frozen source/one-variable contract, 18-legal-label output, 9h runtime feasibility, verified current Kaggle quota, no active scorer, provenance and source rights, a defensible one-shot official candidate may be attempted under the owner-approved 2026-11-17 sanity-only gate. Independent clean 18-label validation remains valuable for confidence/claims but **is not an absolute prerequisite to a tightly bounded one-shot scoring bet**. Respect the existing seven-day exploratory-PROBE cadence and no Public-LB hyperparameter loop.
- **Promotion / MEDAL CLAIM:** score superiority requires an authenticated COMPLETE official Kaggle receipt; generalization explanation needs appropriate independent source/prompt evidence. Green CI or historically reused OOF never substitutes for this.

**Execution priority:** stop re-running 18-label dataset hunts and typography exposure counts as ends in themselves. Operate on the exact scored 0.702 architecture, pick a *mechanism with a realistic direct impact on its final decisions* (or a substantially different model class), and run the smallest authorized discriminating experiment. Do not open another low-power TF-IDF/formatting specialist purely to create an experiment count.

---

# RULES — Name That LLM (checked 2026-11-16)
Source precedence: current Kaggle [overview](https://www.kaggle.com/competitions/name-that-llm/overview/description), [data](https://www.kaggle.com/competitions/name-that-llm/data), [rules](https://www.kaggle.com/competitions/name-that-llm/rules) > third-party summaries. Frozen `EVALUATION_POLICY.md` still governs scientific selection. This file is a compliance inventory, NOT confirmation of personal eligibility or any submission authorization.

## Verified from Kaggle overview/data
- Metric: 18-class **balanced accuracy** (macro per-class recall). Train: 2,699 rows, 150 `prompt_id` groups; held-out test prompts are unseen. Labels must be one of the exact 18 names in overview.
- **Code competition**: notebook re-executed without internet; CPU <=9h, GPU <=9h. Output `/kaggle/working/submission.parquet` with one `id,model` pair per test ID.
- Freely and publicly available external data, including pretrained models, are permitted in notebook; verify individual license, attribution, source identity and lineage. No non-public data or leaked test labels.
- Deadline (overview): 2027-01-13 23:59 UTC; entry deadline 2027-01-06 UTC, subject to updates.

## Verification still needed from full official Rules text / authenticated competition page
- Daily official submission quota: secondary community sources report **5/day**, but full official Rules page did not render to our crawler. Treat as **UNVERIFIED**, not authorization. Verify against authenticated Kaggle account before any submission.
- Final-submission slots: secondary sources report 2. **UNVERIFIED** from official Rules text.
- Paid API / paid external generation: **NOT AUTOMATICALLY PERMITTED**. Competition overview permits *freely and publicly available* data/models; offline scoring prohibits internet API calls. Whether paid API-generated training examples or tools satisfy the competition-specific Reasonableness Standard requires confirmation of current official Rules/host guidance and reproducibility/license. Until confirmed, **do not use paid APIs/data**.
- No private team code sharing or publication of raw competition data; follow existing `PUBLIC_VISIBILITY.md` restrictions. Confirm current precise Kaggle public code-sharing wording before publication.

## Research operating gates — owner update 2026-11-17 (prospective)
- **Owner-authorized local candidate gate is sanity-only**: real inference does not crash, `id,model` format/legal labels are correct, runtime/compute budget is within limits, and baseline prediction consistency is verified when adapting a frozen candidate. Local statistics or independent 18-label transfer are **not required to authorize one hypothesis-driven official submission**; official Kaggle scored results are the only score improvement evidence. The earlier frozen `EVALUATION_POLICY.md` scientific-promotion requirement remains a caution, not an additional pre-submission gate for new post-2026-11-17 candidates; historical experiment contracts are not rewritten.
- Predeclare **mechanism, numerical expected Public BA change, and kill condition** before each submission. Change one main decision variable at a time, use one candidate submission per mechanism, do not run adaptive Public-LB tuning or duplicate failed methods.
- **Development GPU is forbidden**, except the owner's expressly authorized **one-off NTL Lightning 0.691 Oleg216 diagnostic** (single run, <=90 min, no restart, no training). GPU used by an **official Kaggle scoring rerun** is allowed. No paid API or new supervised fitting. When development diagnostic produces no genuine comparable 18-class final scores, abort without consuming the one-off run.
- Validate official account-specific submission allowance immediately before every submission, **reserve at least one daily submission slot**, and avoid overwriting existing champion kernel/version. Until authenticated, daily allowance remains unverified rather than an assumed 5.
- In the approved Oleg diagnostic: preserve identical 216-row GSQ batch/inputs and source, require first five predictions match the frozen reference, require >=99% complete-row argmax agreement, save checkpoint output progressively if feasible, and use 80% graceful shutdown. Diagnostic-only confidence gate is AUROC >=0.65 on correctness from top1-top2 final-score softmax margin. Below 0.65, stop this calibration/aggregation lane; this is not a proof that all alternative mechanisms are invalid.
- Oleg216 is a previously spent, narrow sensitive-topic external cohort. Its descriptive diagnostic, any repeated-k-fold local check and the official 1,200 historical train sample must **not** be represented as independent hidden generalization. Never use uniform test-class balancing: hidden-test class balance is not guaranteed.
- Preserve the authenticated Public reference **0.691, #58375806** unless a later account-scored official receipt supersedes it. Keep all existing anti-leakage, source license, attribution and hidden-label protections.

## 2026-11-17 owner approval — narrow new NTL training exception (prospective)

- The owner answered **"go"** immediately after an explicit request to permit **new NTL model training using public data and Colab** to improve real Kaggle Public BA above 0.691. This explicitly lifts `NO NEW TRAINING` for **NTL only**, prospectively, for openly licensed/admissible external data on an authorized **Colab T4** or bounded **GitHub Actions CPU** run. It does **not** retroactively validate previously disallowed training.
- The former general development GPU restriction remains in force for **Kaggle private GPU exploratory notebooks**. NTL's new allowance is specifically **Colab GPU training** and CPU provenance/preflight. Do not silently switch to paid Hugging Face GPU or unapproved paid APIs; the free Hugging Face account's L4 was previously HTTP 402. The spent Oleg216 single-GPU diagnostic lane remains **closed**. Gemma's independent prohibitions remain unchanged.
- Train only from lawfully accessible, source-attributed external passages; exclude official competition test, nonpublic hidden labels and unverified commercial generations. Keep public repo free of raw competition passages, API credentials or source dataset republishing. Enforce per-source rights, exact model-label evidence, disjoint prompts/collection channel holdout; report missing or unauditable identities.
- **Required before score-facing promotion:** frozen protocol, source-disjoint validation, per-class 18-label BA when available, honest compared control, and plausible 9h offline submission. One mechanism-driven official candidate may be scored under existing account quota and no adaptive Public-LB tuning; a green training Action or higher in-domain validation score alone is never improvement.
- This updates only the prohibition of training and permitted Colab/CPU execution. Existing frozen historical experiment outcomes, scientific contamination warnings, score ledger and other rules remain binding.

## 2026-11-18 operational guard — measure effects before training or submission

- For any future model experiment, **before execution** record: (1) evaluable independent `n` and label/prompt-group count, (2) minimum detectable paired BA effect with explicit discordance and clustering assumptions, and (3) expected causal improvement **in the same evaluation domain**. If expected < MDE, skip that accuracy experiment; narrow it to a deterministic data integrity check if useful. An old small Oleg delta or an external cross-source BA must never be compared numerically with the incumbent Public 0.691.
- Existing official folds are genuine `GroupKFold(prompt_id)`: 2,699 responses / 150 groups, but they are **historically adaptively consumed** and Phase 15 external fit may share upstream generators/prompts. [Real read-only audit](artifacts/research/ntl-ruler-2699-prompt-oof-reliability-20261118.md): zero literal train/validation prompt collisions or exact text duplicates. This does **not** prove absence of semantic/lineage contamination.
- **Do not fabricate incumbent Lightning OOF** from inference of a prefit public checkpoint over old `train.csv`; fold-specific, genuinely out-of-sample retrained modules or independently sourced holdout are required. A simulated “same-fold 4-model ranking” is not a benchmark. Reused official CV and scraped external labels are not independent evidence.
- Public LB is valid but noisy official feedback, **not forbidden**. Limit exploratory non-promoted `PROBE` submissions to **one per seven-day period**, each uniquely SHA-pinned, one variable and preregistered interpretation; don't adapt thresholds using its result. This internal rate cap does not prohibit independently justified scored candidates. Recheck account quota before submitting.
- Never equate a green CI, notebook build, external semantic BA, model logits availability or a PENDING submission to official score improvement. As of this update **no new NTL Kaggle submission** and official incumbent remains 0.691.


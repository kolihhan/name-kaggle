# NTL current status
Updated 2026-12-14 22:00 MYT.

- Current run: none verified; active ref `main`, sourced from BRANCH_INDEX.md. No new official submission in this handoff.
- Competitive anchor: .730 public, Pablodiegoo V29 attributed reproduction, Kaggle #59044358 / Actions #46163588414 attempt 2. It is not an independent paired evaluation.
- Latest evidence: [Halo author report](https://sangramrout-ministral3-name-that-llm-writeup.static.hf.space/index.html) 327→330/540, 36 rescues and 33 regressions. Different data and baseline, not a submission candidate.
- Candidate screen (no experiment): [Qasminumber v5](https://www.kaggle.com/code/qasminumber/name-that-llm-v5/input) bundles several separately sourced checkpoints and a community pool. The notebook license does not establish checkpoint/input provenance or a competitive official score. Reject importing the bundle wholesale. A permitted component would remain eligible without a local paired result; do not run an unverified input stack.
- 22:00 decision (author report, no own experiment): [PiKa919 published lineage](https://github.com/PiKa919/kaggle-name-that-llm) reports v20 public 0.661; v21 is retracted. Do not port its full stack or treat it as evidence for a candidate above .730.
- Next: pick one legitimate single-change candidate against the .730 competitive reference; run private end-to-end. Include a lawful same-sample comparison if available; do not claim proxy improvement beats .730.
- Formal gate: same-version private non-submission pass, valid format, within time limit, license and rules cleared. Write change, expectation and stop condition first. Attach local matched results if available, not mandatory. Check MYT daily usage (maximum one); final leaderboard selection stays with owner.
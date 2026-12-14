# NTL｜当前证据与提交状态（2026-12-14 MYT）

Start at [BRANCH_INDEX](BRANCH_INDEX.md) for the live research HEAD, and use [RULES](RULES.md) for the admission and submission gates.

| Evidence | Verified result | Decision |
| --- | --- | --- |
| [Official receipt #59044358](https://github.com/kolihhan/name-kaggle/actions/runs/46163588414/attempts/2) | **0.730 Public BA**, attributed Pablodiegoo V29 reproduction; private result and best independent score unknown | Competitive anchor, not an architecture to patch or a certified independent result. |
| [Zhurunda cached OOF V46](https://www.kaggle.com/datasets/zhurunda/name-that-llm-5fold-midlayer-qlora-oofs/versions/46) | TF-IDF 1,300/2,699 correct (accuracy 0.48154) on labeled train rows; the two adapter exports lack row IDs and fold assignments | Do not use the reported blend as a reproduced result or a comparison against 0.730. |
| [Cosmorin audited sample V2](https://www.kaggle.com/datasets/cosmorin/name-that-llm-audited-external-response-sample/versions/2) | 180 examples, 18 labels, 10 nominal groups; **0** groups with exactly the same full request across all 18 | Not an independently sourced, matched external panel. |
| [Linetpatriciah archive](https://www.kaggle.com/datasets/linetpatriciah/name-that-llm), checked 12:30 MYT | Its `train.csv` has **2,699/2,699** identical labeled rows, byte-for-byte match to the existing official train copy. SHA-256 `40a22ce8d88c5f46feb4637a099db815bef5f713ffe53e89dbe1b7b21de77707`. Other files were not executed or used. | **Reject as independent evidence**; a newer upload date does not mean new examples. |

**13:00 MYT — candidate checkpoint, not runnable as an attribution comparison.** [Prvsiyan ModernBERT-large residual reader V2](https://www.kaggle.com/datasets/prvsiyan/ntl-modernbert-large-residual-reader/versions/2) lists CC BY-SA 4.0 and a 1.58 GB safetensors file. The pinned `config.json` SHA-256 `f59a24f201568d611431172130894b1471350d59d896039ab124a7843860399e` contains 18 generic `LABEL_n` names, **0/18 exact label names**; the five-file list does not include a class-order manifest, fold IDs or per-row predictions. The publisher's .5802 versus .5226 on official fold 0 is useful as a lead, not independently verified or comparable to .730. Do not guess alphabetical order. Recover the original training class map and fixed fold IDs before downloading the weights for a comparison.

**13:30 MYT — alternative has class order but not held-out weights.** [C0nn1e two-stage ModernBERT V1](https://www.kaggle.com/datasets/c0nn1e/ntl-modernbert-large-two-stage/versions/1) includes `meta.json` with all 18 official classes in order, but marks these exact released weights `fold: full`, `train_rows: 2699`. Only one weight file is listed. Author-reported five-fold .590 is from a separate training setup; cannot evaluate the released full checkpoint on those same train rows as out-of-fold evidence. Do not borrow its class order for the unrelated Prvsiyan V2 checkpoint.

**Next decision:** Admit a lawful component only with traceable labels and overlap/fold evidence; use the same rows and settings to compare with a strong control before claiming a gain. Do not reopen these sources without materially different evidence or do more weak-proxy feature sweeps. No new experiment or formal submission in this check.

Historical: [0.691 Lightning result and prior November status](https://github.com/kolihhan/name-kaggle/blob/1754f837bdaf1eb29b1f61651510a0da616a9fa9/RESULTS.md); [earlier runs and attribution](NOW.md).

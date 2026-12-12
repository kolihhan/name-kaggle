# CPU punctuation augmentation

Frozen commit 868d9b1. Following run 21632, test whether adding one Unicode-punctuation-stripped copy per training row recovers shifted BA by at least .025 while losing at most .01 clean BA. Same classifier and paired evaluation rows. `timeout 90 python scripts/ntl_dev_punctuation_augmentation.py data/train.csv`, input SHA256 40a22ce8d88c5f46feb4637a099db815bef5f713ffe53e89dbe1b7b21de77707.

Local CPU run 72241 exited 0 in 22.123 seconds. Fit on 2,160 original rows for A and 4,320 original-plus-transformed rows for B. The fifth historical GroupKFold fold contains 539 rows, 30 prompts and all 18 labels, with no prompt overlap with training or the previous four evaluation/discovery folds in this series.

Original BA .318774 to .303959 (−.014815), 7 rescues / 15 regressions. Shifted BA .292848 to .290996 (−.001852), 14 rescues / 15 regressions. STOP on both frozen criteria. Historical DEV only, with one fit per arm. All five folds have now been used for discovery or evaluation in this series.

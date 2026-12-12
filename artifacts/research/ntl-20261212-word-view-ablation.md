# Matched CPU word-view ablation

Canonical main 96535df5c9c2c2e5de2aeff87a9e3bb908dd2cc5. Archived length counts lack confidence, so use the alternative single-factor test: remove only word n-grams, retaining identical char features, SVC settings, and historical GroupKFold fold 2. Frozen code 3ed8c27. Keep if BA gain >=.025, paired prompt bootstrap lower bound >0 and A/A agrees.

Local CPU session 58407, `timeout 120 python scripts/ntl_dev_word_view_ablation.py`. Official TRAIN SHA256 40a22ce8d88c5f46feb4637a099db815bef5f713ffe53e89dbe1b7b21de77707. 2,159 fit rows; 540 eval rows across 30 disjoint prompt groups and 18 labels. Ten actual A fits, with zero prediction disagreements. A .309259, B .287037, paired delta −.022222, 2,000 prompt bootstrap draws CI95 [−.042593, −.001852], 21 rescues and 33 regressions. 63.466 s. STOP dropping the word feature view for this proxy. Historically reused DEV and no new official score.

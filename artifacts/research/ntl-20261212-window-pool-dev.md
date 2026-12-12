# CPU window-pooling DEV screen

Canonical main 96535df5c9c2c2e5de2aeff87a9e3bb908dd2cc5. Frozen code ede0da1a6b0af3e30f1e3807e08a13470cee8699. Historic official .691 was submission 58375806, recorded in RULES and NOW. No exact runnable Lightning CPU comparison was available for this run. The local A is a fresh char and word TF-IDF LinearSVC proxy.

Reproduce with scikit-learn 1.8.0 and existing authorized official TRAIN file with SHA256 40a22ce8d88c5f46feb4637a099db815bef5f713ffe53e89dbe1b7b21de77707:

    python scripts/ntl_dev_window_pool_screen.py data/train.csv --explore
    timeout 150 python scripts/ntl_dev_window_pool_screen.py data/train.csv

Exploration fold: 540 rows, 30 prompts, BA .285185, 148/222 long and 238/318 short errors. Time 5.357 s. Hypothesis: combining full-text and boundary-window margins reduces long-text errors. B replaces long-row score with half full plus one-quarter each from head and tail 80 words. Freeze keep at BA gain >=.025 and above A/A variation.

Actual local CPU session 57635: 540 rows, 30 different prompt groups, 18 labels, training 1,619 rows from 90 groups with both exploration and evaluation groups removed. A/B .26851852/.26851852, six rescues and six regressions, 216 eligible long rows, 42.358 s. Ten actual fits including primary A, with nine comparisons returning zero BA delta and zero row disagreement on fixed seed and environment. This measures repeatability, not sampling uncertainty. STOP. Historically used official TRAIN makes this a DEV mechanism screen. No official or independent score, GPU, paid work, or submission.

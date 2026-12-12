# CPU sibling refit DEV screen

Discovery-only fit (local session 28858) on the first GroupKFold evaluation fold: GPT→GPT 72, Gemini→Gemini 56, Claude→Claude 45 wrong labels. Hypothesis: fitting the same TF-IDF/LinearSVC only on the baseline-selected family reduces sibling errors. Exact intervention leaves the selected family unchanged. Frozen keep threshold +.025 BA.

Local session 57933 ran `timeout 60 python scripts/ntl_dev_sibling_screen.py data/train.csv` at code commit 9fb0aa3 with train SHA256 40a22ce8d88c5f46feb4637a099db815bef5f713ffe53e89dbe1b7b21de77707. 1,079 fit rows exclude discovery, the previous window evaluation and the new evaluation prompts. New evaluation: 540 rows / 30 prompts / 18 labels. A .248148, B .255556, delta +.007407, 15 rescues, 11 regressions, 4.991 seconds. STOP. One fit per arm here without a new A/A estimate. The historically used official TRAIN folds support DEV diagnostics. No official score or submission.

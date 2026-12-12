# CPU DEV prefix-80 diagnostic

Exact Lightning baseline: notebook `kolihhan/lightning-0-694-authentic-no-fit-inference/2`, score receipt #58375806, code SHA256 cae1074e9cea0b3c5f03e221b93e622858c4cbd8183309ba0a9a02e0ee73558c. Its local CPU execution bundle and an eligible same-row external panel were unavailable. See [verified lineage run](https://github.com/kolihhan/name-kaggle/actions/runs/44221042287).

Frozen proxy commit 06be83f. Run `timeout 60 python scripts/ntl_dev_prefix80.py data/train.csv`, input SHA256 40a22ce8d88c5f46feb4637a099db815bef5f713ffe53e89dbe1b7b21de77707. Same single fitted TF-IDF/SVC on full text and first 80 words, evaluated on exactly the same >100-word rows of previously used fold 4. Frozen gate: loss >=.03 BA with at least 40% of the net BA loss in one family.

Local CPU session 60943 exited 0 in 5.960 seconds. 2,159 training rows; 272 evaluation rows, 30 prompt groups, 18 labels. Full BA .394569, prefix BA .322148, drop .072421, 20 rescues and 36 regressions. Family loss contributions: Claude .0255505, GPT .0138659, Kimi .0138889, GLM .0075415, Gemini .0069444, Qwen .0046296. Largest share Claude, 35.28%. STOP on concentration gate. No word-window follow-on fit, independent generalization claim, or submission.

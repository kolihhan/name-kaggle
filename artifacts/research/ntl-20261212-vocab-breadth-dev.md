# Equal-size prompt breadth vocabulary DEV screen

Frozen code e40990b. `timeout 60 python scripts/ntl_dev_vocab_breadth.py`. Official TRAIN SHA256 40a22ce8d88c5f46feb4637a099db815bef5f713ffe53e89dbe1b7b21de77707. Same char view and SVC, 10,000 word unigrams/bigrams each, minimum two training documents, lexical tie-break. Rank by training document count in A or distinct training prompt count in B. Keep only at +.025 BA and positive lower paired prompt bootstrap bound.

Local CPU run 30020 exited 0, 11.406 s, 2,159 fit rows and 540 evaluation rows across 30 disjoint prompt groups and 18 classes. Both vocabularies contained 10,000 terms with 7,470 shared. A .309259, B .303704, delta −.005556, grouped 95% interval [−.025926, +.014815], 12 rescues and 15 regressions. STOP. Reused historical fold 2; no independent or competition score and no vocabulary terms or data rows exported.

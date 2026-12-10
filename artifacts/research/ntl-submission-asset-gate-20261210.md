# NTL submission asset gate — 2026-12-10 UTC / 2026-12-11 MYT

**Decision:** No-go on a new submission from either inspected release. Keep the already-scored attributed reproduction as a reference, not as a new or original candidate. No model inference, training, official submission, or GPU was performed in this review.

## DeBERTa expert v4

- [Exact snapshot](https://huggingface.co/HLDKNotFound/name-that-llm-expert1-deberta-v4/tree/9eb1afbd65c3e1a2cbdc91c799ce2cf1188110df). Configuration contains the 18 target classes. Model license and a verifiable grouped evaluation lineage were not found.
- The author reports .48295 holdout BA. Class recalls for GLM-5.3, GPT-5.6 Sol, and GPT-5.6 Terra are .1142, .3094, and .1181 respectively. Exact class recalls rounded as displayed; order here matches the labels named.
- Frozen calculation: if all three true classes reached recall 1 and all other class recalls were unchanged, the same holdout would reach approximately `.48295 + (3 - .1142 - .3094 - .1181)/18 = .61952`. A previous release gives .50738→.63008 under the analogous three-class bound. Different validation lineages are not established to be comparable.
- This is an arithmetic ceiling for fixing only three classes on an author-reported holdout, not model execution, a cross-version paired result, Kaggle BA, or a universal ceiling for DeBERTa. Do not invest in a three-class patch on this release as the standalone candidate.

## Portable External GSQ v1

- Actual [version-1 metadata](https://www.kaggle.com/api/v1/datasets/download/siyueweiguang/name-that-llm-portable-external-gsq-v1/metadata.json?datasetVersionNumber=1) and [version-1 README](https://www.kaggle.com/api/v1/datasets/download/siyueweiguang/name-that-llm-portable-external-gsq-v1/README.md?datasetVersionNumber=1) served successfully. This is a fitted package, not simply a list of candidate corpora.
- Its source-count map sums to 119,899 fit rows from 46 buckets, including 2,064 `local/` or `own_gen` rows. 7,548 are attributed to the [Maniceet source](https://www.kaggle.com/maniceet/name-that-llm-openrouter-openai-generations); that author's description documents use of paid generation APIs and incomplete served-model metadata in some upstream records. That does not establish illegality, but a compilation-level MIT declaration does not clear upstream rights/model identity or current competition-use requirements.
- The published archive contains joblib artifacts. No model files were loaded or executed. No per-source rights ledger, safe model export, or authentic standalone score for the exact v1 package was located. Do not mix its documented DEV probabilities into runtime input.
- Reopen only with source-by-source contest-use and identity evidence for the fitted data (or a refit retaining only cleared inputs), a safely loadable exact artifact, and credible standalone evidence. Compare on fixed, same-row grouped inputs where available. Use a real, offline run to check all 18 legal labels, required `submission.parquet`, and the 9-hour limit before proposing any approval for a new entry.

Reference: [.730 attributed Pablodiegoo v29 reproduction](https://github.com/kolihhan/name-kaggle/actions/runs/46163588414/attempts/2); own recorded .711. These are historical, not scores from this review.

# NTL P0-P3 Strong-Backbone Contrastive Ablation Contract (2026-12-22)

Status: PREREGISTERED (no GPU run launched by this file)
Reference: `NTL51` 2x2 prompt/label rectangle batching, `NTL53` contrastive objective unit tests.
Evidence note: Official TRAIN 2,699 rows / 150 prompts on permanent `GroupKFold(5, prompt_id)` are adaptively spent DEV evidence, NOT fresh independent holdout.

## Fixed controls across all arms
- Backbone: single strong pretrained encoder (e.g., `Qwen3-4B-Base` LoRA), single-passage inference only (no inference-time prompt grouping or oracle centering).
- Batching: identical `NTL51` 2x2 prompt/label rectangle schedule (min 99.9074% paired anchors, worst padded-token ratio 1.3475x).
- Splits, seed, optimizer, LR schedule, `max_len=512`, and exposure epochs fixed across P0-P3.
- Do not patch the `.730` reference system.

## Arms (single variable: loss)
| Priority | Arm | Loss change vs P0 | Question |
| --- | --- | --- | --- |
| P0 | CE | Standard 18-class cross-entropy | True baseline and error distribution on strong backbone |
| P1 | CE + SupCon | `+ lambda_sup * cross-prompt SupCon` (`A1 <-> B1`) | Does cross-prompt identity stabilize? |
| P2 | CE + Pairwise HN | `+ lambda_hn * same-prompt pairwise/margin loss` (`A1 <-> A2` on confused siblings: `gemini-3.7/3.8-flash`, `claude-fable-5/glm-5.3`, `gpt-5.6-luna/terra`, `claude-fable-5/glm-5.3-flash`) | Does true pairwise penalty separate close siblings (distinct from class reweighting)? |
| P3 | CE + Both | SupCon + Pairwise HN (run only if P1 or P2 beats P0) | Are the two mechanisms complementary? |

## Required metrics
- 18-class Macro BA
- Pairwise accuracy on the 4 confused sibling pairs
- Top-2 recall
- `logit(correct) - logit(top_confused)` mean and quantiles
- Rescue / Harm / Net corrections vs P0 and `other_classes_net_delta`

## Budget & stop criteria
- First measure 1-fold P0 wall-time `T` under free Kaggle GPU quota (last observed 1,706.61 min, resets Dec 26 08:00 MYT; paid scaling off). Proceed to 4-arm single-fold ablation only if `4 * T` fits inside the free daily budget without session truncation.
- STOP P1/P2 if Macro BA does not improve over P0, or if both sibling Pairwise Accuracy and logit margin fail to improve. Do not run P3 unless P1 or P2 clears P0.

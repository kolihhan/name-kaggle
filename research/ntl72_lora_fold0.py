"""NTL72 Controlled Fold-0 Matched-Depth LoRA Pilot (Qwen3-4B-Base).

Fixes all structural failure modes identified in NTL68-NTL71 in one clean pass:
1. No `output_hidden_states=True`: avoids retaining 37 activation tensors in autograd
   (which defeated gradient checkpointing and caused T4 VRAM pressure).
2. Exact physical truncation for Layer 18 (`arm(18)`): slices `base.layers[:18]` and
   sets `base.norm = nn.Identity()`, which is mathematically identical to
   `full_model(..., output_hidden_states=True).hidden_states[18]` while halving
   VRAM (~4.3 GB vs ~8.0 GB) and doubling speed.
3. FP16-safe numerics on Tesla T4 (sm_75): keeps frozen backbone (including Qwen3
   q_norm/k_norm so SDPA q/k/v dtypes stay matched) in FP16, upcasts trainable LoRA
   adapters, pooling, head, and CE loss to FP32, and runs without GradScaler 128x
   gradient inflation (`scale=1.0`), eliminating Qwen3 deep-layer FP16 overflow.
4. Arm ordering & incremental persistence: runs `arm(18)` first (primary hypothesis,
   2x faster) and saves `/kaggle/working/ntl72_arm18_fold0_private.npz` immediately
   on completion before running `arm(-1)` (Layer 36 control).
5. Worst-case `seq_len=512` preflight forward+backward check before epoch 1 so any
   VRAM or numerical issue surfaces in <15s with full structured diagnostics.
6. Structured `NTL72_ERROR` / `NTL72_PREFLIGHT` / `NTL72_RUNTIME` / `NTL72_EPOCH` /
   `NTL72_RESULT` logging with zero private row text leakage.
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from peft import LoraConfig, get_peft_model
from sklearn.metrics import balanced_accuracy_score, log_loss
from sklearn.model_selection import GroupKFold
from torch import nn
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

START = time.monotonic()
LIMIT_SEC = int(os.environ.get("NTL72_WALL_LIMIT_SEC", str(76 * 60)))
PAIR_TOTAL_BUDGET = float(os.environ.get("PAIR_TOTAL_BUDGET", "1450.0"))
MAX_LENGTH = int(os.environ.get("NTL72_MAX_LENGTH", "512"))
BATCH_SIZE = int(os.environ.get("NTL72_BATCH_SIZE", "2"))
GRAD_ACCUM = int(os.environ.get("NTL72_GRAD_ACCUM", "8"))
EPOCHS = int(os.environ.get("NTL72_EPOCHS", "2"))

ROOT = Path("/kaggle/input")
WORK = Path("/kaggle/working")

TRAIN_SHA256 = "40a22ce8d88c5f46feb4637a099db815bef5f713ffe53e89dbe1b7b21de77707"
SPLIT_SHA256 = "bf6f47bfaeebdf817a1f7972b54deabbe5e54fb087c77753b6361970d0c9ee0d"
SHARD_SHA256 = [
    "4c807e2503d68ae373d508689d00a41f4b33f33c2536da97ab81a20caddc1241",
    "f4707585548b2fc75a6b1d732e8465c62040a8699903c32850781beeb9b27826",
    "c7b1aa8fb672de2e00423c99876926022e50b18d4f0d140670788510a27f9965",
]
GIT_BLOBS = {
    "config.json": "df6b6d9d0d1ce7d1456641adb64a5aefe1c4c9bc",
    "tokenizer.json": "443909a61d429dff23010e5bddd28ff530edda00",
    "vocab.json": "4783fe10ac3adce15ac8f358ef5462739852c569",
    "merges.txt": "31349551d90c7606f325fe0f11bbb8bd5fa0d7c7",
    "model.safetensors.index.json": "4747b0297d3109f14db49886972e3369c9a00b2a",
}
TOK_CFG_SHA256 = "5a7303fcb1a27ede63134a2cbd61d5282c247ca6d769ce4746d4ffa124aedd63"

STAGE = "init"


class BudgetStop(RuntimeError):
    pass


def verify(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def git_blob_sha1(path: Path) -> str:
    b = path.read_bytes()
    return hashlib.sha1(f"blob {len(b)}\0".encode() + b).hexdigest()


def guard() -> None:
    if time.monotonic() - START > LIMIT_SEC:
        raise BudgetStop("hard_wall")


def emit(tag: str, payload: dict[str, Any]) -> None:
    print(f"{tag} {json.dumps(payload, allow_nan=False)}", flush=True)


def prepare_truncated_backbone(base: nn.Module, depth: int) -> nn.Module:
    """Configure backbone for exact depth readout without `output_hidden_states=True`.

    - depth == 18: truncates `base.layers` to `[:18]` and replaces `base.norm` with
      `nn.Identity()`, making `base(...).last_hidden_state` mathematically identical
      to `full_base(..., output_hidden_states=True).hidden_states[18]` (output of
      layer 17 prior to final RMSNorm).
    - depth == -1: keeps all 36 layers and final `base.norm`, reading
      `base(...).last_hidden_state` directly (identical to `hidden_states[-1]`).
    """
    verify(depth in (18, -1), f"unsupported_depth:{depth}")
    if depth == 18:
        base.layers = nn.ModuleList(list(base.layers)[:18])
        if hasattr(base, "norm"):
            base.norm = nn.Identity()
        if hasattr(base, "config"):
            base.config.num_hidden_layers = 18
    return base


def upcast_trainables_fp32(model: nn.Module) -> None:
    """Keep frozen backbone (including Qwen3 q_norm/k_norm) in FP16; upcast trainable LoRA params to FP32."""
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()


def masked_mean_pool_fp32(hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    w = attention_mask.unsqueeze(-1).to(torch.float32)
    return (hidden_states.to(torch.float32) * w).sum(dim=1) / w.sum(dim=1).clamp_min(1.0)


def compute_paired_bootstrap(
    y_true: np.ndarray,
    prompt_ids: np.ndarray,
    probs_control: np.ndarray,
    probs_candidate: np.ndarray,
    n_boot: int = 4000,
    seed: int = 20261223,
) -> dict[str, Any]:
    old = probs_control.argmax(1) == y_true
    new = probs_candidate.argmax(1) == y_true
    groups, gi = np.unique(prompt_ids, return_inverse=True)
    counts = np.zeros((len(groups), 18), dtype=np.float64)
    diff = np.zeros_like(counts)
    np.add.at(counts, (gi, y_true), 1.0)
    np.add.at(diff, (gi, y_true), new.astype(np.float64) - old.astype(np.float64))
    weights = np.random.default_rng(seed).multinomial(
        len(groups), np.ones(len(groups)) / len(groups), n_boot
    )
    den = weights @ counts
    ok = (den > 0).all(1)
    verify(int(ok.sum()) >= int(0.95 * n_boot), "bootstrap_support")
    ci = np.quantile(((weights[ok] @ diff) / den[ok]).mean(1), [0.025, 0.975]).tolist()
    return {
        "ci95": [float(ci[0]), float(ci[1])],
        "rescues": int((new & ~old).sum()),
        "regressions": int((old & ~new).sum()),
    }


def evaluate_probs(y_true: np.ndarray, probs: np.ndarray) -> dict[str, float | int]:
    pred = probs.argmax(1)
    return {
        "ba": float(balanced_accuracy_score(y_true, pred)),
        "nll": float(log_loss(y_true, probs, labels=np.arange(18))),
        "top3": float(np.mean(np.any(np.argsort(-probs, axis=1)[:, :3] == y_true[:, None], axis=1))),
        "coverage": int(len(np.unique(pred))),
        "max_share": float(np.bincount(pred, minlength=18).max() / len(pred)),
    }


def main() -> None:
    global STAGE
    STAGE = "verify_inputs"
    verify(torch.cuda.is_available() and 1 <= torch.cuda.device_count() <= 2, "gpu_count")
    device = torch.device("cuda:0")

    train_candidates = [
        ROOT / "competitions/name-that-llm/train.csv",
        ROOT / "name-that-llm/train.csv",
    ]
    train_paths = [p for p in train_candidates if p.is_file()]
    verify(len(train_paths) == 1, "train_missing")
    train_path = train_paths[0]
    verify(sha256_file(train_path) == TRAIN_SHA256, "train_sha")

    model_roots = [p.parent for p in ROOT.rglob("model-00001-of-00003.safetensors") if p.is_file()]
    verify(len(model_roots) == 1, "unique_model_mount")
    model_root = model_roots[0]
    verify(
        len(list(model_root.glob("*.safetensors"))) == 3 and not list(model_root.glob("adapter*")),
        "base_only",
    )
    for i, expected_sha in enumerate(SHARD_SHA256, 1):
        verify(sha256_file(model_root / f"model-{i:05d}-of-00003.safetensors") == expected_sha, "shard_sha")
    for fname, expected_blob in GIT_BLOBS.items():
        verify(git_blob_sha1(model_root / fname) == expected_blob, f"config_tokenizer_blob:{fname}")
    verify(sha256_file(model_root / "tokenizer_config.json") == TOK_CFG_SHA256, "tokenizer_config_sha256")

    STAGE = "split_and_tokenize"
    df = pd.read_csv(train_path).sort_values("id").reset_index(drop=True)
    verify(
        len(df) == 2699
        and df.id.is_unique
        and not df[["id", "model", "prompt_id", "text"]].isna().any().any(),
        "train_shape",
    )
    folds = np.full(len(df), -1, dtype=np.int64)
    for fold_idx, (tr_idx, va_idx) in enumerate(GroupKFold(5).split(df, df.model, df.prompt_id)):
        verify(set(df.prompt_id.iloc[tr_idx]).isdisjoint(df.prompt_id.iloc[va_idx]), "fold_overlap")
        folds[va_idx] = fold_idx
    split_rows = "\n".join(f"{r.id},{r.prompt_id},{r.model},{f}" for r, f in zip(df.itertuples(), folds))
    verify(hashlib.sha256(split_rows.encode()).hexdigest() == SPLIT_SHA256, "split_digest")

    labels, y = np.unique(df.model.to_numpy(dtype=str), return_inverse=True)
    verify(len(labels) == 18, "label_coverage")
    tr = np.flatnonzero(folds != 0)
    va = np.flatnonzero(folds == 0)
    verify(len(np.unique(y[tr])) == 18 and len(np.unique(y[va])) == 18, "fold_support")

    tok = AutoTokenizer.from_pretrained(model_root, local_files_only=True, trust_remote_code=False)
    tok.padding_side = "right"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    texts = df.text.astype(str).tolist()
    tokens = tok(texts, truncation=True, max_length=MAX_LENGTH, padding=False, add_special_tokens=True)[
        "input_ids"
    ]

    rng = np.random.default_rng(42)
    orders = [rng.permutation(tr) for _ in range(EPOCHS)]
    batches = [list(np.array_split(order, math.ceil(len(order) / BATCH_SIZE))) for order in orders]
    eval_batches = list(np.array_split(va, math.ceil(len(va) / BATCH_SIZE)))
    padded_tokens = sum(len(ids) * max(len(tokens[int(i)]) for i in ids) for bs in batches for ids in bs)
    n_steps = sum(math.ceil(len(bs) / GRAD_ACCUM) for bs in batches)

    emit(
        "NTL72_INPUT",
        {
            "train_n": int(len(tr)),
            "val_n": int(len(va)),
            "epochs": EPOCHS,
            "steps": int(n_steps),
            "max_length": MAX_LENGTH,
            "batch_size": BATCH_SIZE,
            "grad_accum": GRAD_ACCUM,
            "padded_tokens": int(padded_tokens),
            "device_count": int(torch.cuda.device_count()),
            "gpu_name": str(torch.cuda.get_device_name(0)),
            "vram_total_gb": round(torch.cuda.get_device_properties(0).total_memory / (2**30), 2),
        },
    )

    def make_batch(ids: np.ndarray) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b = tok.pad({"input_ids": [tokens[int(i)] for i in ids]}, padding=True, return_tensors="pt")
        return (
            b["input_ids"].to(device, non_blocking=True),
            b["attention_mask"].to(device, non_blocking=True),
            torch.tensor(y[ids], dtype=torch.long, device=device),
        )

    def run_arm(depth: int) -> tuple[np.ndarray, dict[str, Any], str]:
        global STAGE
        STAGE = f"arm_{depth}_load"
        guard()
        started = time.monotonic()
        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)

        base = AutoModel.from_pretrained(
            model_root,
            local_files_only=True,
            trust_remote_code=False,
            use_safetensors=True,
            torch_dtype=torch.float16,
            device_map={"": 0},
        )
        verify(base.config.model_type == "qwen3" and len(base.layers) == 36, "model_arch")
        prepare_truncated_backbone(base, depth)

        target_names = [
            name
            for name, mod in base.named_modules()
            if isinstance(mod, nn.Linear)
            and name.startswith("layers.")
            and int(name.split(".")[1]) < 18
            and name.split(".")[-1]
            in {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
        ]
        verify(len(target_names) == 126, f"target_support:{len(target_names)}")

        base.config.use_cache = False
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model = get_peft_model(
            base,
            LoraConfig(
                r=16,
                lora_alpha=32,
                lora_dropout=0.05,
                bias="none",
                target_modules=target_names,
            ),
        )
        model.enable_input_require_grads()
        upcast_trainables_fp32(model)

        torch.manual_seed(9217)
        head = nn.Linear(base.config.hidden_size, 18, dtype=torch.float32, device=device)
        head_hash = hashlib.sha256(
            head.weight.detach().cpu().numpy().tobytes() + head.bias.detach().cpu().numpy().tobytes()
        ).hexdigest()

        lora_params = [p for p in model.parameters() if p.requires_grad]
        trainable_count = sum(p.numel() for p in lora_params)
        opt = torch.optim.AdamW(
            [{"params": lora_params, "lr": 1e-4}, {"params": head.parameters(), "lr": 5e-4}],
            weight_decay=0.01,
        )
        sched = get_cosine_schedule_with_warmup(opt, int(0.08 * n_steps), n_steps)
        torch.manual_seed(734)
        torch.cuda.manual_seed_all(734)

        def forward(ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
            with torch.autocast("cuda", dtype=torch.float16):
                out = model(input_ids=ids, attention_mask=mask, output_hidden_states=False, use_cache=False)
                hs = out.last_hidden_state
            pooled = masked_mean_pool_fp32(hs, mask)
            return head(pooled)

        # Worst-case seq_len=MAX_LENGTH preflight check (<15s) to catch OOM or NaN immediately
        STAGE = f"arm_{depth}_preflight"
        model.train()
        head.train()
        opt.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats()
        dummy_ids = torch.full((BATCH_SIZE, MAX_LENGTH), int(tok.eos_token_id or 1), dtype=torch.long, device=device)
        dummy_mask = torch.ones((BATCH_SIZE, MAX_LENGTH), dtype=torch.long, device=device)
        dummy_y = torch.zeros(BATCH_SIZE, dtype=torch.long, device=device)
        pre_logits = forward(dummy_ids, dummy_mask)
        pre_loss = nn.functional.cross_entropy(pre_logits, dummy_y)
        verify(bool(torch.isfinite(pre_loss)), "preflight_nonfinite_loss")
        pre_loss.backward()
        all_params = [*lora_params, *head.parameters()]
        verify(all(p.grad is not None for p in all_params), "preflight_missing_grad")
        pre_finite = all(bool(torch.isfinite(p.grad).all()) for p in all_params)
        lora_gn = float(torch.linalg.vector_norm(torch.stack([p.grad.detach().float().norm() for p in lora_params])))
        head_gn = float(head.weight.grad.detach().float().norm())
        verify(pre_finite and lora_gn > 0.0 and head_gn > 0.0, f"preflight_bad_grad:finite={pre_finite}")
        emit(
            "NTL72_PREFLIGHT",
            {
                "depth": depth,
                "active_layers": int(len(base.layers)),
                "peak_gb": round(torch.cuda.max_memory_allocated() / (2**30), 3),
                "loss": round(float(pre_loss.detach()), 4),
                "lora_grad_norm": round(lora_gn, 4),
                "head_grad_norm": round(head_gn, 4),
            },
        )
        opt.zero_grad(set_to_none=True)
        del dummy_ids, dummy_mask, dummy_y, pre_logits, pre_loss
        torch.cuda.empty_cache()

        STAGE = f"arm_{depth}_train"
        torch.cuda.reset_peak_memory_stats()
        updates = 0
        skips = 0
        consec_skips = 0
        seen = 0
        losses: list[float] = []
        step_times: list[float] = []

        for epoch, bs in enumerate(batches):
            for start in range(0, len(bs), GRAD_ACCUM):
                guard()
                group = bs[start : start + GRAD_ACCUM]
                group_n = sum(len(ids) for ids in group)
                t0 = time.monotonic()
                loss_total = 0.0
                for ids in group:
                    x, mask, yy = make_batch(ids)
                    logits = forward(x, mask)
                    loss = nn.functional.cross_entropy(logits, yy, reduction="sum") / group_n
                    verify(bool(torch.isfinite(loss)), "nonfinite_loss")
                    loss.backward()
                    loss_total += float(loss.detach())
                    seen += len(ids)

                verify(all(p.grad is not None for p in all_params), "missing_gradient")
                finite = all(bool(torch.isfinite(p.grad).all()) for p in all_params)
                if not finite:
                    skips += 1
                    consec_skips += 1
                    opt.zero_grad(set_to_none=True)
                    torch.cuda.synchronize()
                    verify(consec_skips < 15, "nonfinite_gradient_persistent")
                    step_times.append(time.monotonic() - t0)
                    losses.append(loss_total)
                    continue

                consec_skips = 0
                if updates == 0:
                    verify(
                        any(bool((p.grad != 0).any()) for p in lora_params)
                        and bool((head.weight.grad != 0).any()),
                        "zero_grad",
                    )
                torch.nn.utils.clip_grad_norm_(all_params, 1.0, error_if_nonfinite=False)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                updates += 1
                step_times.append(time.monotonic() - t0)
                losses.append(loss_total)

                if (updates + skips) == 3:
                    mean_step = float(np.mean(step_times[1:]))
                    proj = 1.15 * mean_step * n_steps + 0.5 * len(eval_batches) + 45.0
                    remaining = LIMIT_SEC - (time.monotonic() - START)
                    emit(
                        "NTL72_RUNTIME",
                        {
                            "depth": depth,
                            "seconds_per_update": round(mean_step, 3),
                            "estimated_arm_seconds": round(proj, 1),
                            "remaining_seconds": round(remaining, 1),
                            "peak_gb": round(torch.cuda.max_memory_allocated() / (2**30), 3),
                            "skips": skips,
                        },
                    )
                    if proj > remaining:
                        raise BudgetStop(f"arm_{depth}_not_feasible")

            emit(
                "NTL72_EPOCH",
                {
                    "depth": depth,
                    "epoch": epoch + 1,
                    "updates": updates,
                    "skips": skips,
                    "loss": round(float(np.mean(losses)), 4),
                    "elapsed_sec": round(time.monotonic() - started, 1),
                },
            )

        verify(updates + skips == n_steps and seen == EPOCHS * len(tr), "exposure_mismatch")

        STAGE = f"arm_{depth}_eval"
        model.eval()
        head.eval()
        all_logits: list[np.ndarray] = []
        with torch.no_grad():
            for ids in eval_batches:
                guard()
                x, m, _ = make_batch(ids)
                z = forward(x, m)
                all_logits.append(z.float().cpu().numpy())

        z_all = np.concatenate(all_logits, axis=0)
        verify(z_all.shape == (len(va), 18) and bool(np.isfinite(z_all).all()), "invalid_predictions")
        probs = torch.softmax(torch.from_numpy(z_all), dim=1).numpy()
        metrics = evaluate_probs(y[va], probs)
        metrics.update(
            {
                "trainable": int(trainable_count),
                "updates": int(updates),
                "skips": int(skips),
                "train_rows": int(seen),
                "seconds": round(time.monotonic() - started, 3),
                "peak_gb": round(torch.cuda.max_memory_allocated() / (2**30), 3),
            }
        )

        # Save per-arm private predictions immediately so completed work is never lost
        if WORK.is_dir():
            np.savez_compressed(
                WORK / f"ntl72_arm{depth}_fold0_private.npz",
                id=df.id.to_numpy(dtype=str)[va],
                truth=y[va],
                probs=probs,
            )

        del model, base, head, opt, sched, lora_params, all_params
        gc.collect()
        torch.cuda.empty_cache()
        return probs, metrics, head_hash

    # Run Layer 18 FIRST (primary hypothesis, 2x faster, half VRAM)
    probs_18, m18, h18 = run_arm(18)
    emit("NTL72_ARM_DONE", {"depth": 18, **m18})

    # Then attempt matched-depth Layer 36 control (-1) within remaining wall budget
    try:
        probs_last, mlast, hlast = run_arm(-1)
        emit("NTL72_ARM_DONE", {"depth": -1, **mlast})
    except BudgetStop as exc:
        report_partial = {
            "status": "partial_arm18_only",
            "reason": str(exc),
            "candidate": m18,
            "elapsed_sec": round(time.monotonic() - START, 3),
            "device_count": int(torch.cuda.device_count()),
            "arm18_passes_gate": bool(
                m18["ba"] > 0.45
                and m18["coverage"] >= 12
                and m18["max_share"] <= 0.40
                and 5 * m18["seconds"] * torch.cuda.device_count() / 60.0 < PAIR_TOTAL_BUDGET
            ),
        }
        emit("NTL72_RESULT", report_partial)
        return

    STAGE = "paired_report"
    verify(
        h18 == hlast
        and m18["trainable"] == mlast["trainable"]
        and (m18["updates"] + m18["skips"]) == (mlast["updates"] + mlast["skips"])
        and m18["train_rows"] == mlast["train_rows"],
        "paired_contract",
    )

    boot = compute_paired_bootstrap(y[va], df.prompt_id.to_numpy()[va], probs_last, probs_18)
    winner = m18 if m18["ba"] > mlast["ba"] else mlast
    delta = float(m18["ba"] - mlast["ba"])
    ci = boot["ci95"]
    est_5fold_winner_min = 5.0 * winner["seconds"] * torch.cuda.device_count() / 60.0
    report = {
        "status": "complete",
        "control": mlast,
        "candidate": m18,
        "delta_ba": delta,
        "ci95": ci,
        "rescues": boot["rescues"],
        "regressions": boot["regressions"],
        "elapsed_sec": round(time.monotonic() - START, 3),
        "device_count": int(torch.cuda.device_count()),
        "est_5fold_winner_gpu_min": round(est_5fold_winner_min, 1),
        "passes": bool(
            winner["ba"] > 0.45
            and winner["coverage"] >= 12
            and winner["max_share"] <= 0.40
            and abs(delta) >= 0.03
            and (ci[0] > 0 or ci[1] < 0)
            and est_5fold_winner_min < PAIR_TOTAL_BUDGET
        ),
    }
    if WORK.is_dir():
        np.savez_compressed(
            WORK / "ntl72_fold0_paired_private.npz",
            id=df.id.to_numpy(dtype=str)[va],
            truth=y[va],
            control=probs_last,
            candidate=probs_18,
        )
    emit("NTL72_RESULT", report)


if __name__ == "__main__":
    try:
        main()
    except BudgetStop as exc:
        emit(
            "NTL72_RESULT",
            {
                "status": "budget_stop",
                "reason": str(exc),
                "stage": STAGE,
                "elapsed_sec": round(time.monotonic() - START, 3),
                "device_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
            },
        )
    except Exception as exc:
        peak_gb = (
            round(torch.cuda.max_memory_allocated() / (2**30), 3) if torch.cuda.is_available() else 0.0
        )
        emit(
            "NTL72_ERROR",
            {
                "type": type(exc).__name__,
                "msg": str(exc)[:300],
                "stage": STAGE,
                "elapsed_sec": round(time.monotonic() - START, 3),
                "peak_gb": peak_gb,
            },
        )
        traceback.print_exc()
        raise

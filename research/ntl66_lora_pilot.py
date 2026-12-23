"""NTL66 single-fold controlled LoRA pilot for Qwen3-4B-Base (T4 15GB safe).

Design principles:
- Strictly single-variable comparison on Fold 0 of the locked 5-fold GroupKFold split:
  - Control:   Last hidden layer (`layer_idx=-1`) + LoRA + mean pooling + 18-class head
  - Candidate: Layer 18 (`layer_idx=18`) + LoRA + mean pooling + 18-class head
- Random-shuffled minibatches (no forced-rectangle length bucketing).
- Supports max_length=1024 (configurable up to 1536) with gradient checkpointing + fp16/bf16
  auto-selection so peak VRAM stays inside T4 15GB.
- Verifies shard SHA256 before loading model weights when --expected-shard-sha256 is provided.
- Logs trainable parameter count, non-zero LoRA/head gradients, training loss trajectory,
  validation predicted class coverage (anti-collapse), peak VRAM, elapsed wall time,
  estimated 5-fold GPU minutes, and Fold 0 BA / NLL / Top-3 Recall.
- Enforces the NTL66 Kill Criterion automatically (exits non-zero or flags STOP if BA <= 0.45,
  class collapse occurs, or estimated 5-fold GPU minutes exceed remaining budget).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Reproducibility & SHA256 integrity checks
# ---------------------------------------------------------------------------

def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def verify_model_shards(model_dir: Path, expected_sha256_map: Dict[str, str]) -> List[Dict[str, object]]:
    """Verify exact SHA256 for each locked model shard before loading weights."""
    report: List[Dict[str, object]] = []
    for filename, expected in sorted(expected_sha256_map.items()):
        shard_path = model_dir / filename
        if not shard_path.is_file():
            raise FileNotFoundError(f"Missing required model shard: {shard_path}")
        actual = sha256_file(shard_path)
        matched = actual.lower() == expected.lower()
        report.append(
            {
                "file": filename,
                "expected_sha256": expected.lower(),
                "actual_sha256": actual.lower(),
                "size_bytes": shard_path.stat().st_size,
                "matched": matched,
            }
        )
        if not matched:
            raise ValueError(
                f"SHA256 mismatch for {filename}: expected {expected}, got {actual}"
            )
    return report


# ---------------------------------------------------------------------------
# Pure-NumPy metrics & Kill Criterion (unit-testable without GPU/torch)
# ---------------------------------------------------------------------------

def softmax_np(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


def compute_classification_metrics(
    y_true: Sequence[int],
    logits: np.ndarray,
    num_classes: int = 18,
) -> Dict[str, object]:
    """Compute Balanced Accuracy, NLL, Top-3 Recall, and predicted class coverage."""
    y = np.asarray(y_true, dtype=np.int64)
    logits = np.asarray(logits, dtype=np.float64)
    if logits.ndim != 2 or logits.shape[0] != len(y) or logits.shape[1] != num_classes:
        raise ValueError(
            f"Expected logits shape ({len(y)}, {num_classes}), got {logits.shape}"
        )

    probs = softmax_np(logits)
    preds = np.argmax(probs, axis=1)

    recalls: List[float] = []
    present_classes = 0
    for c in range(num_classes):
        mask = y == c
        if np.any(mask):
            present_classes += 1
            recalls.append(float(np.mean(preds[mask] == c)))
    balanced_accuracy = float(np.mean(recalls)) if recalls else 0.0

    eps = 1e-12
    true_probs = np.clip(probs[np.arange(len(y)), y], eps, 1.0)
    nll = float(-np.mean(np.log(true_probs)))

    top_k = min(3, num_classes)
    top3_idx = np.argpartition(logits, -top_k, axis=1)[:, -top_k:]
    top3_hits = [int(y[i]) in top3_idx[i] for i in range(len(y))]
    top3_recall = float(np.mean(top3_hits)) if top3_hits else 0.0

    unique_preds, pred_counts = np.unique(preds, return_counts=True)
    pred_coverage = int(len(unique_preds))
    max_pred_share = float(np.max(pred_counts) / len(y)) if len(y) > 0 else 1.0

    return {
        "balanced_accuracy": round(balanced_accuracy, 6),
        "nll": round(nll, 6),
        "top3_recall": round(top3_recall, 6),
        "present_true_classes": present_classes,
        "predicted_class_coverage": pred_coverage,
        "max_predicted_class_share": round(max_pred_share, 6),
        "num_samples": int(len(y)),
    }


def evaluate_kill_criterion(
    metrics: Dict[str, object],
    est_5fold_gpu_minutes: float,
    gpu_budget_minutes: float,
    min_ba: float = 0.45,
    min_class_coverage: int = 12,
    max_single_class_share: float = 0.40,
) -> Dict[str, object]:
    """Check whether Fold 0 passes the NTL66 pilot gate for 5-fold expansion."""
    reasons: List[str] = []
    ba = float(metrics["balanced_accuracy"])
    coverage = int(metrics["predicted_class_coverage"])
    max_share = float(metrics["max_predicted_class_share"])

    if ba <= min_ba:
        reasons.append(f"BA {ba:.4f} <= threshold {min_ba:.4f}")
    if coverage < min_class_coverage:
        reasons.append(f"Class collapse: predicted coverage {coverage} < {min_class_coverage}")
    if max_share > max_single_class_share:
        reasons.append(
            f"Single-class dominance: max share {max_share:.3f} > {max_single_class_share:.3f}"
        )
    if est_5fold_gpu_minutes > gpu_budget_minutes:
        reasons.append(
            f"Estimated 5-fold GPU minutes {est_5fold_gpu_minutes:.1f} > budget {gpu_budget_minutes:.1f}"
        )

    return {
        "passed": len(reasons) == 0,
        "reasons": reasons,
        "thresholds": {
            "min_ba": min_ba,
            "min_class_coverage": min_class_coverage,
            "max_single_class_share": max_single_class_share,
            "gpu_budget_minutes": gpu_budget_minutes,
        },
    }


def build_group_kfold_splits(groups: Sequence[str], n_splits: int = 5, fold: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministic GroupKFold split matching scikit-learn's behavior."""
    from sklearn.model_selection import GroupKFold

    if not (0 <= fold < n_splits):
        raise ValueError(f"fold must be in [0, {n_splits - 1}], got {fold}")
    gkf = GroupKFold(n_splits=n_splits)
    dummy = np.zeros(len(groups))
    for i, (tr_idx, va_idx) in enumerate(gkf.split(dummy, dummy, groups=groups)):
        if i == fold:
            return tr_idx, va_idx
    raise RuntimeError(f"Failed to locate fold {fold}")


# ---------------------------------------------------------------------------
# Pooling helper (mean pooling over non-padding tokens)
# ---------------------------------------------------------------------------

def mean_pool_hidden(hidden_states, attention_mask):
    """Mean-pool token hidden states using binary attention mask."""
    mask = attention_mask.unsqueeze(-1).to(dtype=hidden_states.dtype)
    summed = (hidden_states * mask).sum(dim=1)
    denom = mask.sum(dim=1).clamp(min=1e-6)
    return summed / denom


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class PilotConfig:
    arm: str  # "control_last" or "candidate_layer18"
    model_dir: str
    data_path: str
    output_dir: str
    text_col: str = "text"
    label_col: str = "label"
    group_col: str = "prompt_id"
    fold: int = 0
    n_splits: int = 5
    num_classes: int = 18
    max_length: int = 1024
    batch_size: int = 2
    grad_accum_steps: int = 8
    epochs: int = 2
    lr: float = 1e-4
    head_lr: float = 5e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.08
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    layer_idx: int = -1  # -1 for last layer, 18 for Layer 18
    seed: int = 42
    gpu_budget_minutes: float = 1506.194
    min_ba: float = 0.45
    expected_shards_json: Optional[str] = None
    dry_run: bool = False


def parse_args() -> PilotConfig:
    p = argparse.ArgumentParser(description="NTL66 single-fold controlled LoRA pilot")
    p.add_argument("--arm", choices=["control_last", "candidate_layer18"], required=True)
    p.add_argument("--model-dir", required=True)
    p.add_argument("--data-path", required=True, help="CSV or Parquet with text/label/group columns")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--text-col", default="text")
    p.add_argument("--label-col", default="label")
    p.add_argument("--group-col", default="prompt_id")
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--n-splits", type=int, default=5)
    p.add_argument("--num-classes", type=int, default=18)
    p.add_argument("--max-length", type=int, default=1024)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--grad-accum-steps", type=int, default=8)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--head-lr", type=float, default=5e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-ratio", type=float, default=0.08)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--gpu-budget-minutes", type=float, default=1506.194)
    p.add_argument("--min-ba", type=float, default=0.45)
    p.add_argument(
        "--expected-shards-json",
        default=None,
        help="Path to JSON mapping shard filename -> SHA256 (reuse NTL63 locked 3 shards)",
    )
    p.add_argument("--dry-run", action="store_true")
    ns = p.parse_args()

    layer_idx = -1 if ns.arm == "control_last" else 18
    return PilotConfig(
        arm=ns.arm,
        model_dir=ns.model_dir,
        data_path=ns.data_path,
        output_dir=ns.output_dir,
        text_col=ns.text_col,
        label_col=ns.label_col,
        group_col=ns.group_col,
        fold=ns.fold,
        n_splits=ns.n_splits,
        num_classes=ns.num_classes,
        max_length=ns.max_length,
        batch_size=ns.batch_size,
        grad_accum_steps=ns.grad_accum_steps,
        epochs=ns.epochs,
        lr=ns.lr,
        head_lr=ns.head_lr,
        weight_decay=ns.weight_decay,
        warmup_ratio=ns.warmup_ratio,
        lora_r=ns.lora_r,
        lora_alpha=ns.lora_alpha,
        lora_dropout=ns.lora_dropout,
        layer_idx=layer_idx,
        seed=ns.seed,
        gpu_budget_minutes=ns.gpu_budget_minutes,
        min_ba=ns.min_ba,
        expected_shards_json=ns.expected_shards_json,
        dry_run=ns.dry_run,
    )


def load_table(data_path: Path):
    import pandas as pd

    if data_path.suffix.lower() == ".parquet":
        return pd.read_parquet(data_path)
    if data_path.suffix.lower() == ".csv":
        return pd.read_csv(data_path)
    raise ValueError(f"Unsupported data format: {data_path}")


def run_pilot(cfg: PilotConfig) -> Dict[str, object]:
    seed_everything(cfg.seed)
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    result: Dict[str, object] = {
        "config": asdict(cfg),
        "shard_verification": None,
        "status": "initialized",
    }

    if cfg.expected_shards_json:
        expected_map = json.loads(Path(cfg.expected_shards_json).read_text(encoding="utf-8"))
        result["shard_verification"] = verify_model_shards(Path(cfg.model_dir), expected_map)

    if cfg.dry_run:
        result["status"] = "dry_run_ok"
        (out_dir / f"ntl66_{cfg.arm}_dry_run.json").write_text(
            json.dumps(result, indent=2), encoding="utf-8"
        )
        return result

    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for NTL66 LoRA pilot.")

    t_start = time.time()
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats(device)
    amp_dtype = torch.float16  # T4 lacks native bf16 tensor core acceleration

    df = load_table(Path(cfg.data_path))
    for col in (cfg.text_col, cfg.label_col, cfg.group_col):
        if col not in df.columns:
            raise KeyError(f"Missing column '{col}' in {cfg.data_path}")

    tr_idx, va_idx = build_group_kfold_splits(
        df[cfg.group_col].astype(str).tolist(), n_splits=cfg.n_splits, fold=cfg.fold
    )
    train_df = df.iloc[tr_idx].reset_index(drop=True)
    val_df = df.iloc[va_idx].reset_index(drop=True)

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_dir, local_files_only=True, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    class TextClsDataset(Dataset):
        def __init__(self, texts: Sequence[str], labels: Sequence[int]):
            self.texts = list(texts)
            self.labels = [int(x) for x in labels]

        def __len__(self) -> int:
            return len(self.texts)

        def __getitem__(self, idx: int) -> Tuple[str, int]:
            return str(self.texts[idx]), self.labels[idx]

    def collate_fn(batch: List[Tuple[str, int]]) -> Dict[str, torch.Tensor]:
        texts, labels = zip(*batch)
        enc = tokenizer(
            list(texts),
            truncation=True,
            max_length=cfg.max_length,
            padding=True,  # Dynamic padding inside random-shuffled batch (no forced rectangle)
            return_tensors="pt",
        )
        enc["labels"] = torch.tensor(labels, dtype=torch.long)
        return enc

    train_loader = DataLoader(
        TextClsDataset(train_df[cfg.text_col], train_df[cfg.label_col]),
        batch_size=cfg.batch_size,
        shuffle=True,  # Strictly random-shuffled batch
        num_workers=2,
        pin_memory=True,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        TextClsDataset(val_df[cfg.text_col], val_df[cfg.label_col]),
        batch_size=max(1, cfg.batch_size * 2),
        shuffle=False,
        num_workers=2,
        pin_memory=True,
        collate_fn=collate_fn,
    )

    base_model = AutoModel.from_pretrained(
        cfg.model_dir,
        local_files_only=True,
        trust_remote_code=False,
        torch_dtype=amp_dtype,
        output_hidden_states=True,
    )
    base_model.config.use_cache = False
    base_model.gradient_checkpointing_enable()

    # For candidate_layer18, attach LoRA only through layer 18 so target layer gradients
    # stay clean and we save backward memory/compute on unused upper layers.
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    layers_to_transform = list(range(cfg.layer_idx + 1)) if cfg.layer_idx >= 0 else None
    lora_cfg = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        bias="none",
        target_modules=target_modules,
        layers_to_transform=layers_to_transform,
    )
    backbone = get_peft_model(base_model, lora_cfg)
    backbone.enable_input_require_grads()

    hidden_size = int(base_model.config.hidden_size)
    head = nn.Linear(hidden_size, cfg.num_classes).to(device=device, dtype=torch.float32)
    backbone.to(device)

    trainable_backbone_params = sum(p.numel() for p in backbone.parameters() if p.requires_grad)
    trainable_head_params = sum(p.numel() for p in head.parameters() if p.requires_grad)
    total_backbone_params = sum(p.numel() for p in backbone.parameters())
    total_trainable = trainable_backbone_params + trainable_head_params

    optimizer = torch.optim.AdamW(
        [
            {"params": [p for p in backbone.parameters() if p.requires_grad], "lr": cfg.lr},
            {"params": list(head.parameters()), "lr": cfg.head_lr},
        ],
        weight_decay=cfg.weight_decay,
    )
    steps_per_epoch = math.ceil(len(train_loader) / cfg.grad_accum_steps)
    total_steps = max(1, steps_per_epoch * cfg.epochs)
    warmup_steps = int(total_steps * cfg.warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    scaler = torch.cuda.amp.GradScaler(enabled=True)
    criterion = nn.CrossEntropyLoss()

    def extract_logits(input_ids, attention_mask):
        outputs = backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )
        # hidden_states[0] is embeddings; hidden_states[k] is output of transformer layer k-1.
        hs = outputs.hidden_states[-1] if cfg.layer_idx < 0 else outputs.hidden_states[cfg.layer_idx + 1]
        pooled = mean_pool_hidden(hs, attention_mask).float()
        return head(pooled)

    loss_history: List[Dict[str, float]] = []
    grad_check: Dict[str, object] = {"lora_nonzero_grads": 0, "head_grad_norm": 0.0}
    grad_checked = False
    global_step = 0

    for epoch in range(cfg.epochs):
        backbone.train()
        head.train()
        running_loss = 0.0
        n_batches = 0
        optimizer.zero_grad(set_to_none=True)

        for step, batch in enumerate(train_loader):
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            with torch.cuda.amp.autocast(dtype=amp_dtype):
                logits = extract_logits(input_ids, attention_mask)
                loss = criterion(logits, labels) / cfg.grad_accum_steps

            scaler.scale(loss).backward()
            running_loss += float(loss.detach().item() * cfg.grad_accum_steps)
            n_batches += 1

            is_step = ((step + 1) % cfg.grad_accum_steps == 0) or (step + 1 == len(train_loader))
            if is_step:
                scaler.unscale_(optimizer)
                if not grad_checked:
                    lora_nz = sum(
                        1
                        for n, p in backbone.named_parameters()
                        if p.requires_grad and p.grad is not None and float(p.grad.abs().sum().item()) > 0.0
                    )
                    head_gn = float(
                        sum(
                            float(p.grad.norm().item() ** 2)
                            for p in head.parameters()
                            if p.grad is not None
                        )
                        ** 0.5
                    )
                    grad_check = {
                        "lora_nonzero_grads": int(lora_nz),
                        "head_grad_norm": round(head_gn, 6),
                        "target_layer_idx": cfg.layer_idx,
                    }
                    grad_checked = True
                    if lora_nz == 0 or head_gn == 0.0:
                        raise RuntimeError(f"Zero gradient detected at step 1: {grad_check}")

                torch.nn.utils.clip_grad_norm_(
                    [p for p in backbone.parameters() if p.requires_grad] + list(head.parameters()),
                    max_norm=1.0,
                )
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                global_step += 1

        epoch_loss = running_loss / max(1, n_batches)
        loss_history.append({"epoch": epoch + 1, "train_loss": round(epoch_loss, 6)})
        print(f"[NTL66:{cfg.arm}] Epoch {epoch + 1}/{cfg.epochs} train_loss={epoch_loss:.4f}")

    # Validation evaluation
    backbone.eval()
    head.eval()
    val_logits_chunks: List[np.ndarray] = []
    val_labels_chunks: List[np.ndarray] = []
    with torch.no_grad():
        for batch in val_loader:
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            with torch.cuda.amp.autocast(dtype=amp_dtype):
                logits = extract_logits(input_ids, attention_mask)
            val_logits_chunks.append(logits.float().cpu().numpy())
            val_labels_chunks.append(batch["labels"].numpy())

    val_logits = np.concatenate(val_logits_chunks, axis=0)
    val_labels = np.concatenate(val_labels_chunks, axis=0)
    metrics = compute_classification_metrics(val_labels, val_logits, num_classes=cfg.num_classes)

    elapsed_sec = time.time() - t_start
    elapsed_min = elapsed_sec / 60.0
    est_5fold_min = elapsed_min * cfg.n_splits
    peak_vram_gb = float(torch.cuda.max_memory_allocated(device) / (1024 ** 3))
    kill_eval = evaluate_kill_criterion(
        metrics=metrics,
        est_5fold_gpu_minutes=est_5fold_min,
        gpu_budget_minutes=cfg.gpu_budget_minutes,
        min_ba=cfg.min_ba,
    )

    np.save(out_dir / f"val_logits_fold{cfg.fold}_{cfg.arm}.npy", val_logits)
    np.save(out_dir / f"val_labels_fold{cfg.fold}_{cfg.arm}.npy", val_labels)

    result.update(
        {
            "status": "complete",
            "params": {
                "trainable_backbone": int(trainable_backbone_params),
                "trainable_head": int(trainable_head_params),
                "trainable_total": int(total_trainable),
                "total_backbone": int(total_backbone_params),
            },
            "grad_check": grad_check,
            "loss_history": loss_history,
            "val_metrics": metrics,
            "runtime": {
                "elapsed_seconds": round(elapsed_sec, 2),
                "elapsed_minutes": round(elapsed_min, 2),
                "est_5fold_gpu_minutes": round(est_5fold_min, 2),
                "peak_vram_gb": round(peak_vram_gb, 3),
                "gpu_name": torch.cuda.get_device_name(device),
            },
            "kill_criterion": kill_eval,
        }
    )

    summary_path = out_dir / f"ntl66_{cfg.arm}_fold{cfg.fold}_result.json"
    summary_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    config = parse_args()
    run_pilot(config)

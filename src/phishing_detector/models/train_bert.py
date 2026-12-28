"""Fine-tune BERT exclusively on deduplicated, leak-free train and val splits."""

from __future__ import annotations

import argparse
import json
import os
import random
import socket
import time
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
from torch.utils.data import DataLoader, Dataset, Sampler
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    get_linear_schedule_with_warmup,
)

from phishing_detector.config import load_config
from phishing_detector.evaluation import recall_at_fixed_fpr


class PhishingDataset(Dataset):
    """PyTorch Dataset wrapping pre-tokenized variable-length email encodings."""

    def __init__(self, input_ids: list[list[int]], attention_mask: list[list[int]], labels: list[int]) -> None:
        self.input_ids = input_ids
        self.attention_mask = attention_mask
        self.labels = labels

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "labels": self.labels[idx],
        }

    def __len__(self) -> int:
        return len(self.labels)


class _LengthBucketBatchSampler(Sampler[list[int]]):
    """Group similar-length sequences into batches to cut padding overhead on CPU."""

    def __init__(self, lengths: list[int], batch_size: int, seed: int = 42, shuffle: bool = True) -> None:
        self.lengths = lengths
        self.batch_size = batch_size
        self.seed = seed
        self.shuffle = shuffle
        self._epoch = 0

    def __iter__(self) -> Iterator[list[int]]:
        rng = random.Random(self.seed + self._epoch)
        self._epoch += 1
        indices = list(range(len(self.lengths)))
        if not self.shuffle:
            indices.sort(key=lambda i: self.lengths[i])
            for start in range(0, len(indices), self.batch_size):
                yield indices[start : start + self.batch_size]
            return

        rng.shuffle(indices)
        pool_size = self.batch_size * 32
        batches: list[list[int]] = []
        for pool_start in range(0, len(indices), pool_size):
            pool = indices[pool_start : pool_start + pool_size]
            pool.sort(key=lambda i: self.lengths[i])
            for start in range(0, len(pool), self.batch_size):
                batches.append(pool[start : start + self.batch_size])
        rng.shuffle(batches)
        yield from batches

    def __len__(self) -> int:
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size


def _freeze_bottom_layers(model: torch.nn.Module, num_bottom_layers: int) -> tuple[int, int]:
    """Freeze embedding and bottom N encoder layers to accelerate CPU fine-tuning."""
    if num_bottom_layers <= 0:
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        return trainable, total

    frozen_prefixes = tuple(f".layer.{idx}." for idx in range(num_bottom_layers))
    for name, param in model.named_parameters():
        if ".embeddings." in name or any(prefix in name for prefix in frozen_prefixes):
            param.requires_grad = False

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def _load_pretrained_safe(loader_cls: Any, model_name: str, **kwargs: Any) -> Any:
    """Load from local HuggingFace cache first, falling back to IPv4-forced hub download."""
    try:
        return loader_cls.from_pretrained(model_name, local_files_only=True, **kwargs)
    except OSError:
        pass

    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    orig_getaddrinfo = socket.getaddrinfo

    def _ipv4_getaddrinfo(*args: Any, **inner_kwargs: Any) -> list[Any]:
        return [res for res in orig_getaddrinfo(*args, **inner_kwargs) if res[0] == socket.AF_INET]

    socket.getaddrinfo = _ipv4_getaddrinfo
    try:
        return loader_cls.from_pretrained(model_name, **kwargs)
    finally:
        socket.getaddrinfo = orig_getaddrinfo


def _pretruncate_texts(texts: list[str], max_length: int) -> list[str]:
    """Pre-truncate raw strings so multi-megabyte emails do not stall tokenization."""
    char_cap = max(2048, max_length * 16)
    return [t[:char_cap] if len(t) > char_cap else t for t in texts]


def _sample_balanced(df: pd.DataFrame, sample_size: int | None, seed: int) -> pd.DataFrame:
    if not sample_size or sample_size <= 0 or sample_size >= len(df):
        return df.reset_index(drop=True)
    half = sample_size // 2
    safe_df = df[df["label"] == 0]
    phish_df = df[df["label"] == 1]
    safe_sample = safe_df.sample(n=min(half, len(safe_df)), random_state=seed)
    phish_sample = phish_df.sample(n=min(half, len(phish_df)), random_state=seed)
    return (
        pd.concat([safe_sample, phish_sample])
        .sample(frac=1.0, random_state=seed)
        .reset_index(drop=True)
    )


def _evaluate_loader(
    model: torch.nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    use_amp: bool = False,
) -> dict[str, float]:
    model.eval()
    val_preds: list[int] = []
    val_probs: list[float] = []
    val_targets: list[int] = []
    with torch.inference_mode():
        for batch in val_loader:
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            probs = torch.softmax(outputs.logits.float(), dim=-1)[:, 1].cpu().numpy()
            preds = (probs >= 0.50).astype(int)
            val_probs.extend(probs.tolist())
            val_preds.extend(preds.tolist())
            val_targets.extend(batch["labels"].numpy().tolist())

    y_true = np.asarray(val_targets, dtype=int)
    y_score = np.asarray(val_probs, dtype=np.float64)
    acc = float(accuracy_score(y_true, val_preds))
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, val_preds, average="binary", zero_division=0
    )
    roc_auc = float(roc_auc_score(y_true, y_score)) if len(np.unique(y_true)) > 1 else 1.0
    rec_1pct, _, cal_tau = (
        recall_at_fixed_fpr(y_true, y_score, 0.01)
        if len(np.unique(y_true)) > 1
        else (1.0, 0.0, 0.5)
    )
    return {
        "val_accuracy": acc,
        "val_precision": float(prec),
        "val_recall": float(rec),
        "val_f1": float(f1),
        "val_roc_auc": roc_auc,
        "val_recall_at_1pct_fpr": float(rec_1pct),
        "val_threshold_1pct_fpr": float(cal_tau),
    }


def train_bert(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    processed_dir = Path(cfg.paths.processed_dir)
    train_path = processed_dir / "email_train.csv"
    val_path = processed_dir / "email_val.csv"
    if not train_path.exists() or not val_path.exists():
        raise FileNotFoundError(
            f"Processed leak-free splits not found in '{processed_dir}'. Run preprocessing pipeline first."
        )

    torch.manual_seed(cfg.split.random_state)
    if args.num_threads and args.num_threads > 0:
        torch.set_num_threads(args.num_threads)

    train_df = pd.read_csv(train_path).dropna(subset=["text", "label"])
    val_df = pd.read_csv(val_path).dropna(subset=["text", "label"])

    train_df = _sample_balanced(train_df, args.sample_size, cfg.split.random_state)
    if args.val_sample_size:
        val_df = _sample_balanced(val_df, args.val_sample_size, cfg.split.random_state)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"
    use_amp = bool(use_cuda and not args.no_amp)
    freeze_layers = (
        args.freeze_bottom_layers
        if args.freeze_bottom_layers >= 0
        else (0 if use_cuda else 2)
    )
    tokenizer = _load_pretrained_safe(AutoTokenizer, args.model_name)
    collator = DataCollatorWithPadding(tokenizer=tokenizer, return_tensors="pt")

    train_texts = _pretruncate_texts(train_df["text"].astype(str).tolist(), args.max_length)
    val_texts = _pretruncate_texts(val_df["text"].astype(str).tolist(), args.max_length)

    train_enc = tokenizer(
        train_texts,
        truncation=True,
        padding=False,
        max_length=args.max_length,
    )
    val_enc = tokenizer(
        val_texts,
        truncation=True,
        padding=False,
        max_length=args.max_length,
    )

    train_lengths = [len(ids) for ids in train_enc["input_ids"]]
    val_lengths = [len(ids) for ids in val_enc["input_ids"]]

    train_loader = DataLoader(
        PhishingDataset(
            train_enc["input_ids"],
            train_enc["attention_mask"],
            train_df["label"].astype(int).tolist(),
        ),
        batch_sampler=_LengthBucketBatchSampler(
            train_lengths,
            batch_size=args.batch_size,
            seed=cfg.split.random_state,
            shuffle=True,
        ),
        collate_fn=collator,
        pin_memory=use_cuda,
    )
    val_loader = DataLoader(
        PhishingDataset(
            val_enc["input_ids"],
            val_enc["attention_mask"],
            val_df["label"].astype(int).tolist(),
        ),
        batch_sampler=_LengthBucketBatchSampler(
            val_lengths,
            batch_size=args.batch_size * 2,
            seed=cfg.split.random_state,
            shuffle=False,
        ),
        collate_fn=collator,
        pin_memory=use_cuda,
    )

    model = _load_pretrained_safe(
        AutoModelForSequenceClassification,
        args.model_name,
        num_labels=2,
        id2label={0: "LEGITIMATE", 1: "PHISHING"},
        label2id={"LEGITIMATE": 0, "PHISHING": 1},
    ).to(device)
    trainable_params, total_params = _freeze_bottom_layers(model, freeze_layers)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=0.01,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    total_steps = len(train_loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * 0.1),
        num_training_steps=total_steps,
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    best_score: tuple[float, float, float] = (-1.0, -1.0, -1.0)
    best_metrics: dict[str, Any] = {}
    epochs_without_improvement = 0
    history: list[dict[str, Any]] = []
    start_time = time.time()

    gpu_name = torch.cuda.get_device_name(0) if use_cuda else "cpu"
    print(
        f"Training {args.model_name} on {len(train_df)} train / {len(val_df)} val emails "
        f"(epochs={args.epochs}, batch_size={args.batch_size}, max_length={args.max_length}, "
        f"lr={args.lr}, freeze_bottom_layers={freeze_layers}, "
        f"trainable={trainable_params:,}/{total_params:,}, device={device} [{gpu_name}], amp={use_amp})",
        flush=True,
    )

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()
        model.train()
        total_train_loss = 0.0
        num_batches = len(train_loader)
        for step, batch in enumerate(train_loader, start=1):
            optimizer.zero_grad(set_to_none=True)
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )
                loss = outputs.loss
            if use_amp:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            scheduler.step()
            total_train_loss += loss.item()
            if step % 100 == 0 or step == num_batches:
                elapsed_s = time.time() - epoch_start
                s_per_step = elapsed_s / step
                eta_min = (num_batches - step) * s_per_step / 60.0
                print(
                    f"  [Epoch {epoch}] step {step}/{num_batches} "
                    f"({s_per_step:.3f}s/step, ETA {eta_min:.1f}m) | loss={total_train_loss/step:.4f}",
                    flush=True,
                )

        avg_train_loss = total_train_loss / max(len(train_loader), 1)
        val_metrics = _evaluate_loader(model, val_loader, device, use_amp=use_amp)
        epoch_min = (time.time() - epoch_start) / 60.0
        epoch_record = {
            "epoch": epoch,
            "train_loss": round(avg_train_loss, 6),
            "epoch_minutes": round(epoch_min, 2),
            **{k: round(v, 6) for k, v in val_metrics.items()},
        }
        history.append(epoch_record)

        print(
            f"Epoch {epoch}/{args.epochs} ({epoch_min:.2f}m) | Train Loss: {avg_train_loss:.4f} "
            f"| Val Acc: {val_metrics['val_accuracy']:.4f} | Val F1: {val_metrics['val_f1']:.4f} "
            f"| Val AUC: {val_metrics['val_roc_auc']:.5f} "
            f"| Val Rec@1%FPR: {val_metrics['val_recall_at_1pct_fpr']:.4f}",
            flush=True,
        )

        score = (
            round(val_metrics["val_recall_at_1pct_fpr"], 4),
            round(val_metrics["val_roc_auc"], 6),
            val_metrics["val_f1"],
        )
        if score > best_score:
            best_score = score
            best_metrics = epoch_record
            epochs_without_improvement = 0
            model.save_pretrained(output_dir)
            tokenizer.save_pretrained(output_dir)
        else:
            epochs_without_improvement += 1
            if args.patience > 0 and epochs_without_improvement >= args.patience:
                print(f"Early stopping triggered after epoch {epoch} (patience={args.patience}).")
                break

    elapsed_min = (time.time() - start_time) / 60.0
    summary = {
        "model_name": args.model_name,
        "train_samples": len(train_df),
        "val_samples": len(val_df),
        "epochs_requested": args.epochs,
        "epochs_completed": len(history),
        "batch_size": args.batch_size,
        "max_length": args.max_length,
        "lr": args.lr,
        "device": str(device),
        "gpu_name": gpu_name,
        "amp": use_amp,
        "freeze_bottom_layers": freeze_layers,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "elapsed_minutes": round(elapsed_min, 2),
        "best_epoch": best_metrics,
        "history": history,
    }
    with (output_dir / "training_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(
        f"BERT training complete in {elapsed_min:.2f}m. "
        f"Best Val F1: {best_metrics.get('val_f1', 0.0):.4f}, "
        f"Best Val AUC: {best_metrics.get('val_roc_auc', 0.0):.5f}, "
        f"Best Val Rec@1%FPR: {best_metrics.get('val_recall_at_1pct_fpr', 0.0):.4f}"
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fine-tune BERT on leak-free phishing email splits")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--model_name", type=str, default="distilbert-base-uncased")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--max_length", type=int, default=256)
    parser.add_argument("--sample_size", type=int, default=0)
    parser.add_argument("--val_sample_size", type=int, default=0)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--freeze_bottom_layers", type=int, default=-1)
    parser.add_argument("--no_amp", action="store_true")
    parser.add_argument("--num_threads", type=int, default=0)
    parser.add_argument("--output_dir", type=str, default="artifacts/bert_phishing")
    return parser

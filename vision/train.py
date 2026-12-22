#!/usr/bin/env python3
"""Train GreenWise tomato leaf disease ResNet18 classifier and export all artifacts.

Usage (from the GreenWise project root):
    python vision/train.py
    python vision/train.py --epochs 25 --patience 5 --batch-size 32

Default behaviour:
  * Reads data/split.csv (columns: path,label,split; path relative to GreenWise).
  * Uses ImageNet-pretrained ResNet18 at 224px, batch 32, AMP, weighted CE.
  * Fixed seed 42; early stopping on validation macro-F1 (max 25 epochs).
  * A thermal guard polls the single GPU every second; if temperature >= 90 C or
    cannot be read, training stops and saves last.pt. Re-running the same command
    resumes from last.pt automatically.
  * Optionally evaluates data/external.csv (columns: path,label) as an external test set.
  * Writes weights, metrics, confusion matrix, per-class F1, training curves,
    validation calibration, and the case library under artifacts/vision/.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import subprocess
import sys
import threading
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vision.common import (  # noqa: E402
    CLASS_TO_IDX,
    CLASSES,
    IMG_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    LABELS_ZH,
    SEED,
    TEMPERATURE_INTERVAL_S,
    TEMPERATURE_LIMIT_C,
    atomic_save_image,
    atomic_torch_save,
    atomic_write_json,
    build_imagenet_backbone,
    build_model,
    calibrate_threshold,
    classification_metrics,
    eval_transform,
    expected_calibration_error,
    fit_temperature,
    forward_features,
    load_image_rgb,
    log,
    nll_np,
    normalize_label,
    read_csv_rows,
    reliability_bins,
    resolve_project_path,
    softmax_np,
    train_transform,
)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402


# ---------------------------------------------------------------------------
# Thermal guard
# ---------------------------------------------------------------------------
class ThermalStop(Exception):
    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


class ThermalGuard:
    """Polls the single GPU temperature every second using nvidia-smi."""

    def __init__(self, limit_c: float, interval_s: float, enabled: bool = True, gpu_index: int = 0):
        self.limit_c = float(limit_c)
        self.interval_s = max(0.2, float(interval_s))
        self.enabled = bool(enabled) and torch.cuda.is_available()
        self.gpu_index = int(gpu_index)
        self.stop_event = threading.Event()
        self.reason: str | None = None
        self.last_temp: float | None = None
        self._thread: threading.Thread | None = None

    def _read_temp(self) -> float | None:
        try:
            kwargs = {}
            if os.name == "nt":
                kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            proc = subprocess.run(
                [
                    "nvidia-smi",
                    f"--id={self.gpu_index}",
                    "--query-gpu=temperature.gpu",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=5,
                **kwargs,
            )
            if proc.returncode != 0:
                return None
            lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
            if not lines:
                return None
            value = float(lines[0])
            if not (-50.0 < value < 200.0):
                return None
            return value
        except Exception:
            return None

    def _run(self) -> None:
        while not self.stop_event.is_set():
            temp = self._read_temp()
            if temp is None:
                self.reason = "GPU 温度读取失败"
                self.stop_event.set()
                log(f"[温控] {self.reason}，立即停训")
                return
            self.last_temp = temp
            if temp >= self.limit_c:
                self.reason = f"GPU 温度 {temp:.0f}°C 达到上限 {self.limit_c:.0f}°C"
                self.stop_event.set()
                log(f"[温控] {self.reason}，立即停训")
                return
            self.stop_event.wait(self.interval_s)

    def start(self) -> None:
        if not self.enabled:
            log("[温控] 未检测到 CUDA GPU，温度监控未启用")
            return
        self._thread = threading.Thread(target=self._run, name="thermal-guard", daemon=True)
        self._thread.start()
        log(f"[温控] 已启动: 每 {self.interval_s:g}s 读取一次 GPU 温度，上限 {self.limit_c:.0f}°C")

    @property
    def triggered(self) -> bool:
        return self.stop_event.is_set()

    def check(self) -> None:
        if self.triggered:
            raise ThermalStop(self.reason or "GPU 温控触发")

    def stop(self) -> None:
        self.stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=3)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
class CsvImageDataset(Dataset):
    def __init__(self, items: list[dict], transform):
        self.items = items
        self.transform = transform

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int):
        item = self.items[index]
        try:
            image = load_image_rgb(item["abs_path"], max_side=1024)
        except Exception as exc:
            raise RuntimeError(f"无法读取图片 {item['rel_path']}: {exc}") from exc
        return self.transform(image), item["label_idx"]


def _make_item(rel_path: str, label: str, split: str, lineno: int, source: Path) -> dict:
    try:
        abs_path = resolve_project_path(rel_path, must_exist=True, resolve_symlinks=False)
    except ValueError as exc:
        raise ValueError(f"{source} 第 {lineno} 行 ({rel_path}): {exc}") from exc
    return {
        "abs_path": abs_path,
        "rel_path": abs_path.relative_to(ROOT).as_posix(),
        "label": label,
        "label_idx": CLASS_TO_IDX.get(label, -1),
        "split": split,
        "lineno": lineno,
    }


def load_split_items(csv_path: Path) -> tuple[list[dict], list[dict], list[dict]]:
    if not csv_path.is_file():
        raise FileNotFoundError(f"找不到数据清单 {csv_path}（需要列 path,label,split）")
    rows = read_csv_rows(csv_path, ("path", "label", "split"))
    splits: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    seen: set[tuple[str, str]] = set()
    for row in rows:
        split = row.get("split", "")
        if split not in splits:
            raise ValueError(f"{csv_path} 第 {row['lineno']} 行: split 必须是 train/val/test，得到 {split!r}")
        item = _make_item(row["path"], row["label"], split, row["lineno"], csv_path)
        key = (item["rel_path"], split)
        if key in seen:
            continue
        seen.add(key)
        splits[split].append(item)
    return splits["train"], splits["val"], splits["test"]


def load_external_items(csv_path: Path) -> list[dict]:
    """Read an independent external test CSV with path[,label] columns."""
    if not csv_path.is_file():
        return []
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            raise ValueError(f"{csv_path} 缺少表头")
        fields = [f.strip() for f in reader.fieldnames]
        if "path" not in fields:
            raise ValueError(f"{csv_path} 缺少 path 列")
        has_label = "label" in fields
        items: list[dict] = []
        seen: set[str] = set()
        for lineno, raw in enumerate(reader, start=2):
            row = {str(k).strip(): (v.strip() if isinstance(v, str) else v) for k, v in raw.items() if k is not None}
            rel = (row.get("path") or "").strip()
            if not rel:
                continue
            label_raw = (row.get("label") or "").strip() if has_label else ""
            try:
                label = normalize_label(label_raw) if label_raw else None
            except ValueError as exc:
                raise ValueError(f"{csv_path} 第 {lineno} 行: {exc}") from exc
            item = _make_item(rel, label or "", "external", lineno, csv_path)
            if item["rel_path"] in seen:
                continue
            seen.add(item["rel_path"])
            item["label"] = label
            item["label_idx"] = CLASS_TO_IDX[label] if label is not None else -1
            items.append(item)
    return items


def stratified_val_split(train_items: list[dict], frac: float = 0.15, seed: int = SEED):
    rng = np.random.RandomState(seed)
    by_class: dict[str, list[dict]] = {}
    for item in train_items:
        by_class.setdefault(item["label"], []).append(item)
    new_train: list[dict] = []
    new_val: list[dict] = []
    for label in sorted(by_class):
        group = by_class[label]
        order = rng.permutation(len(group))
        n_val = max(1, int(round(len(group) * frac))) if len(group) >= 2 else 0
        val_positions = set(int(i) for i in order[:n_val])
        for i, item in enumerate(group):
            if i in val_positions:
                copy = dict(item)
                copy["split"] = "val"
                new_val.append(copy)
            else:
                copy = dict(item)
                copy["split"] = "train"
                new_train.append(copy)
    return new_train, new_val


def _worker_init(worker_id: int) -> None:
    seed = (torch.initial_seed() + worker_id) % (2**32)
    np.random.seed(seed)
    random.seed(seed)


def make_loader(items: list[dict], transform, batch_size: int, shuffle: bool, workers: int, pin_memory: bool, persistent: bool = False):
    dataset = CsvImageDataset(items, transform)
    generator = None
    if shuffle:
        generator = torch.Generator()
        generator.manual_seed(SEED)
    kwargs = dict(
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=pin_memory,
        drop_last=False,
        worker_init_fn=_worker_init if workers > 0 else None,
    )
    if workers > 0:
        kwargs["persistent_workers"] = persistent
    if generator is not None:
        kwargs["generator"] = generator
    return DataLoader(dataset, **kwargs)


# ---------------------------------------------------------------------------
# Training / evaluation
# ---------------------------------------------------------------------------
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _autocast(device, enabled: bool):
    return torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=enabled)


def evaluate(model, loader, criterion, device, amp_enabled: bool, thermal: ThermalGuard | None = None) -> dict:
    model.eval()
    total_loss = 0.0
    total = 0
    logits_list: list[torch.Tensor] = []
    labels_list: list[torch.Tensor] = []
    with torch.no_grad():
        for x, y in loader:
            if thermal is not None:
                thermal.check()
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with _autocast(device, amp_enabled):
                logits = model(x)
                valid = y >= 0
                loss = criterion(logits.float()[valid], y[valid]) if valid.any() else None
            logits_list.append(logits.float().cpu())
            labels_list.append(y.cpu())
            if loss is not None:
                n_valid = int(valid.sum().item())
                total_loss += float(loss.item()) * n_valid
                total += n_valid
    if logits_list:
        logits_np = torch.cat(logits_list, dim=0).numpy()
        labels_np = torch.cat(labels_list, dim=0).numpy()
    else:
        logits_np = np.zeros((0, len(CLASSES)), dtype=np.float32)
        labels_np = np.zeros((0,), dtype=np.int64)
    return {
        "logits": logits_np,
        "labels": labels_np,
        "loss": total_loss / total if total else 0.0,
        "n": total,
    }


def metrics_from_logits(logits: np.ndarray, labels: np.ndarray, temperature: float, classes: list[str]) -> tuple[dict, np.ndarray, np.ndarray]:
    if len(labels) == 0:
        probs = np.zeros((0, len(classes)), dtype=np.float64)
        preds = np.zeros((0,), dtype=np.int64)
        return classification_metrics(labels, preds, classes), probs, preds
    probs = softmax_np(logits, temperature)
    preds = probs.argmax(axis=1)
    metrics = classification_metrics(labels, preds, classes)
    metrics["nll"] = round(nll_np(probs, labels), 4)
    metrics["ece"] = round(expected_calibration_error(probs, labels), 4)
    return metrics, probs, preds


def save_last_state(
    path: Path,
    model,
    optimizer,
    scheduler,
    completed_epochs: int,
    best_f1: float,
    best_epoch: int,
    epochs_no_improve: int,
    history: list[dict],
    finished: bool,
    stop_reason: str | None,
    seed: int,
) -> None:
    payload = {
        "epoch": int(completed_epochs),
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "best_f1": float(best_f1),
        "best_epoch": int(best_epoch),
        "epochs_no_improve": int(epochs_no_improve),
        "history": history,
        "finished": bool(finished),
        "stop_reason": stop_reason,
        "classes": CLASSES,
        "img_size": IMG_SIZE,
        "seed": int(seed),
    }
    atomic_torch_save(payload, path)


def save_best_checkpoint(path: Path, model, val_metrics: dict, epoch: int) -> None:
    payload = {
        "arch": "resnet18",
        "classes": CLASSES,
        "img_size": IMG_SIZE,
        "normalize": {"mean": list(IMAGENET_MEAN), "std": list(IMAGENET_STD)},
        "state_dict": model.state_dict(),
        "temperature": 1.0,
        "confidence_threshold": 0.6,
        "best_epoch": int(epoch),
        "val_accuracy": val_metrics.get("accuracy"),
        "val_macro_f1": val_metrics.get("macro_f1"),
    }
    atomic_torch_save(payload, path)


# ---------------------------------------------------------------------------
# Plotting (matplotlib with Agg backend; cache stays inside project)
# ---------------------------------------------------------------------------
def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.grid": True,
            "grid.alpha": 0.3,
        }
    )
    return plt


def plot_confusion_matrix(cm, classes: list[str], path: Path, title: str) -> None:
    plt = _plt()
    cm = np.asarray(cm, dtype=np.int64)
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(classes, fontsize=9)
    threshold = cm.max() / 2.0 if cm.size and cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                str(int(cm[i, j])),
                ha="center",
                va="center",
                fontsize=8,
                color="white" if cm[i, j] > threshold else "black",
            )
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(title)
    ax.grid(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_training_curves(history: list[dict], path: Path) -> None:
    if not history:
        return
    plt = _plt()
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    axes[0].plot(epochs, [h["train_loss"] for h in history], label="train")
    axes[0].plot(epochs, [h["val_loss"] for h in history], label="val")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[1].plot(epochs, [h["val_accuracy"] for h in history], color="tab:green", marker="o", markersize=3)
    axes[1].set_title("Validation Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylim(0.0, 1.02)
    axes[2].plot(epochs, [h["val_macro_f1"] for h in history], color="tab:orange", marker="o", markersize=3)
    axes[2].set_title("Validation Macro-F1")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylim(0.0, 1.02)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_calibration(bins_before: list[dict], bins_after: list[dict], path: Path) -> None:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6, 6))
    for bins, label in ((bins_before, "Before (T=1)"), (bins_after, "After temperature scaling")):
        xs = [b["confidence"] for b in bins if b["confidence"] is not None]
        ys = [b["accuracy"] for b in bins if b["accuracy"] is not None]
        if xs:
            ax.plot(xs, ys, marker="o", markersize=4, label=label)
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Perfect calibration")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("Predicted confidence")
    ax.set_ylabel("Empirical accuracy")
    ax.set_title("Validation Reliability Diagram")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Case library
# ---------------------------------------------------------------------------
def build_case_library(
    model,
    items: list[dict],
    device,
    amp_enabled: bool,
    workers: int,
    batch_size: int,
    thermal: ThermalGuard,
    case_npz: Path,
    case_json: Path,
) -> int:
    model.eval()
    loader = make_loader(items, eval_transform(), max(32, batch_size), shuffle=False, workers=workers, pin_memory=amp_enabled, persistent=False)
    chunks: list[np.ndarray] = []
    seen = 0
    with torch.no_grad():
        for x, _y in loader:
            thermal.check()
            x = x.to(device, non_blocking=True)
            with _autocast(device, amp_enabled):
                feat = forward_features(model, x)
            feat = torch.nn.functional.normalize(feat.float(), dim=1)
            chunks.append(feat.cpu().numpy().astype(np.float16))
            seen += int(x.size(0))
            if seen % (batch_size * 10) < batch_size:
                log(f"[病例库] 已提取特征 {seen}/{len(items)}")
    emb = np.concatenate(chunks, axis=0) if chunks else np.zeros((0, 512), dtype=np.float16)
    case_npz.parent.mkdir(parents=True, exist_ok=True)
    tmp_npz = case_npz.with_name(case_npz.stem + ".tmp.npz")
    np.savez_compressed(
        tmp_npz,
        embeddings=emb,
        paths=np.array([it["rel_path"] for it in items], dtype=str),
        labels=np.array([it["label"] for it in items], dtype=str),
        splits=np.array([it["split"] for it in items], dtype=str),
    )
    os.replace(tmp_npz, case_npz)
    atomic_write_json(
        case_json,
        {
            "count": len(items),
            "classes": CLASSES,
            "splits": sorted({it["split"] for it in items}),
            "embedding_dim": int(emb.shape[1]) if emb.ndim == 2 else 0,
            "normalized": True,
            "source": "data/split.csv",
            "similarity": "cosine similarity clipped to [0,1] on ResNet18 penultimate features",
            "items": [{"path": it["rel_path"], "label": it["label"], "split": it["split"]} for it in items],
        },
    )
    return len(items)


def build_ood_reference(
    train_items: list[dict],
    val_items: list[dict],
    device,
    amp_enabled: bool,
    workers: int,
    batch_size: int,
    thermal: ThermalGuard,
    out_npz: Path,
) -> dict:
    """Build a tomato-likeness reference bank with the ImageNet backbone.

    The worker compares a query's ImageNet embedding against this bank to reject
    cats/dogs/objects/other plants that pass the colour and blur heuristics.
    """
    log("[范围外检测] 构建 ImageNet 番茄参考特征库")
    backbone = build_imagenet_backbone(device)
    backbone.eval()
    rng = np.random.RandomState(SEED)

    def sample(items: list[dict], per_class: int) -> list[dict]:
        by_class: dict[str, list[dict]] = {}
        for item in items:
            by_class.setdefault(item["label"], []).append(item)
        picked: list[dict] = []
        for label in sorted(by_class):
            group = by_class[label]
            order = rng.permutation(len(group))[:per_class]
            picked.extend(group[int(i)] for i in order)
        return picked

    ref_items = sample(train_items, 40)
    val_sample = sample(val_items, 30)

    def embed(items: list[dict]) -> np.ndarray:
        loader = make_loader(items, eval_transform(), max(32, batch_size), shuffle=False, workers=workers, pin_memory=amp_enabled)
        chunks: list[np.ndarray] = []
        with torch.no_grad():
            for x, _y in loader:
                thermal.check()
                x = x.to(device, non_blocking=True)
                with _autocast(device, amp_enabled):
                    feat = forward_features(backbone, x)
                feat = torch.nn.functional.normalize(feat.float(), dim=1)
                chunks.append(feat.cpu().numpy().astype(np.float16))
        return np.concatenate(chunks, axis=0) if chunks else np.zeros((0, 512), dtype=np.float16)

    ref_emb = embed(ref_items)
    val_emb = embed(val_sample)
    if len(val_emb) and len(ref_emb):
        sims = (val_emb.astype(np.float32) @ ref_emb.astype(np.float32).T).max(axis=1)
        val_p01 = float(np.percentile(sims, 1))
        val_min = float(sims.min())
        threshold = round(float(min(0.78, max(0.62, val_p01 - 0.05))), 3)
    else:
        val_p01 = val_min = None
        threshold = 0.75
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_npz.with_name(out_npz.stem + ".tmp.npz")
    np.savez_compressed(
        tmp,
        embeddings=ref_emb,
        threshold=np.array([threshold], dtype=np.float32),
        paths=np.array([it["rel_path"] for it in ref_items], dtype=str),
        labels=np.array([it["label"] for it in ref_items], dtype=str),
    )
    os.replace(tmp, out_npz)
    info = {
        "count": len(ref_items),
        "threshold": threshold,
        "val_p01_similarity": round(val_p01, 4) if val_p01 is not None else None,
        "val_min_similarity": round(val_min, 4) if val_min is not None else None,
        "val_sample_count": len(val_sample),
        "backbone": "ImageNet ResNet18 (penultimate 512-d, cosine)",
    }
    log(
        f"[范围外检测] 参考库 {len(ref_items)} 张，阈值={threshold:.3f}，"
        f"验证集番茄相似度 p01={info['val_p01_similarity']} min={info['val_min_similarity']}"
    )
    return info


# ---------------------------------------------------------------------------
# Final artifacts (calibration, evaluation, plots, case library)
# ---------------------------------------------------------------------------
def finalize(
    args,
    model,
    best_path: Path,
    artifacts_dir: Path,
    val_loader,
    test_items: list[dict],
    external_items: list[dict],
    case_items: list[dict],
    train_items: list[dict],
    criterion,
    completed_epochs: int,
    best_epoch: int,
    early_stopped: bool,
    history: list[dict],
    best_f1: float,
    epochs_no_improve: int,
    class_weights: np.ndarray,
    counts: dict,
    device,
    amp_enabled: bool,
    thermal: ThermalGuard,
) -> None:
    log("[收尾] 加载最佳权重并做验证集校准")
    best_ckpt = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["state_dict"])
    model.eval()

    val_out = evaluate(model, val_loader, criterion, device, amp_enabled, thermal)
    val_logits, val_labels = val_out["logits"], val_out["labels"]
    if len(val_labels) == 0:
        raise RuntimeError("验证集为空，无法校准阈值")
    temperature = fit_temperature(val_logits, val_labels)
    cal = calibrate_threshold(softmax_np(val_logits, temperature), val_labels)
    val_probs = softmax_np(val_logits, temperature)
    ece_before = expected_calibration_error(softmax_np(val_logits, 1.0), val_labels)
    ece_after = expected_calibration_error(val_probs, val_labels)
    val_metrics, _val_probs, _val_preds = metrics_from_logits(val_logits, val_labels, temperature, CLASSES)
    val_metrics["loss"] = round(val_out["loss"], 4)
    calibration = {
        "method": "temperature scaling (validation NLL) + validation confidence threshold",
        "temperature": float(temperature),
        "confidence_threshold": float(cal["confidence_threshold"]),
        "uncertain_rule": "uncertain = confidence < confidence_threshold (or image quality check fails)",
        "val_accuracy": cal["val_accuracy"],
        "val_coverage": cal["val_coverage"],
        "val_selective_accuracy": cal["val_selective_accuracy"],
        "target_accuracy": cal["target_accuracy"],
        "threshold_fallback": bool(cal["fallback"]),
        "ece_before": round(float(ece_before), 4),
        "ece_after": round(float(ece_after), 4),
        "n_bins": 15,
        "reliability_before": reliability_bins(softmax_np(val_logits, 1.0), val_labels, 15),
        "reliability_after": reliability_bins(val_probs, val_labels, 15),
    }
    log(
        f"[校准] T={temperature:.3f}, threshold={cal['confidence_threshold']:.3f}, "
        f"ECE {ece_before:.4f} -> {ece_after:.4f}, val selective acc={cal['val_selective_accuracy']:.4f} @ coverage={cal['val_coverage']:.4f}"
    )

    # Test split evaluation
    test_metrics = None
    test_logits = np.zeros((0, len(CLASSES)), dtype=np.float32)
    test_labels = np.zeros((0,), dtype=np.int64)
    if test_items:
        thermal.check()
        test_loader = make_loader(test_items, eval_transform(), args.batch_size, shuffle=False, workers=args.workers, pin_memory=amp_enabled)
        test_out = evaluate(model, test_loader, criterion, device, amp_enabled, thermal)
        test_logits, test_labels = test_out["logits"], test_out["labels"]
        test_metrics, _tp, _tpred = metrics_from_logits(test_logits, test_labels, temperature, CLASSES)
        test_metrics["loss"] = round(test_out["loss"], 4)
        log(f"[测试集] acc={test_metrics['accuracy']:.4f}, macro_f1={test_metrics['macro_f1']:.4f}, n={test_metrics['n_samples']}")
    else:
        log("[测试集] data/split.csv 中没有 split=test 的样本，跳过测试集评估")

    # External evaluation (optional). data/external.csv may arrive after training
    # started, so retry loading it now if it was empty at launch.
    if not external_items:
        try:
            external_items = load_external_items(Path(args.external))
        except Exception as exc:
            log(f"[外部测试] 重新读取 {args.external} 失败: {exc}")
            external_items = []
        if external_items:
            log(f"[外部测试] 收尾时加载到外部测试集，共 {len(external_items)} 张")
    external_metrics = None
    external_labeled = [it for it in external_items if it.get("label") is not None]
    external_logits = np.zeros((0, len(CLASSES)), dtype=np.float32)
    if external_items:
        thermal.check()
        ext_loader = make_loader(external_items, eval_transform(), args.batch_size, shuffle=False, workers=args.workers, pin_memory=amp_enabled)
        ext_out = evaluate(model, ext_loader, criterion, device, amp_enabled, thermal)
        external_logits = ext_out["logits"]
        if len(external_labeled) == len(external_items) and external_items:
            ext_labels = ext_out["labels"]
            external_metrics, _ep, _epred = metrics_from_logits(external_logits, ext_labels, temperature, CLASSES)
            external_metrics["loss"] = round(ext_out["loss"], 4)
            log(f"[外部测试] acc={external_metrics['accuracy']:.4f}, macro_f1={external_metrics['macro_f1']:.4f}, n={external_metrics['n_samples']}")
        else:
            log(f"[外部测试] 共 {len(external_items)} 张，其中 {len(external_labeled)} 张有标签；仅输出预测清单")
    else:
        log("[外部测试] 未找到 data/external.csv，跳过外部测试")

    # Case library from train+val (keeps test/external out of retrieval references)
    log(f"[病例库] 从 train+val 提取特征，共 {len(case_items)} 张")
    case_count = build_case_library(
        model,
        case_items,
        device,
        amp_enabled,
        args.workers,
        args.batch_size,
        thermal,
        artifacts_dir / "case_library.npz",
        artifacts_dir / "cases.json",
    )

    # Out-of-scope reference bank (ImageNet embeddings of tomato leaves)
    ood_info = build_ood_reference(
        train_items=train_items,
        val_items=list(val_loader.dataset.items),
        device=device,
        amp_enabled=amp_enabled,
        workers=args.workers,
        batch_size=args.batch_size,
        thermal=thermal,
        out_npz=artifacts_dir / "ood_reference.npz",
    )
    calibration["ood_similarity_threshold"] = ood_info["threshold"]
    calibration["ood_reference_count"] = ood_info["count"]
    calibration["ood_val_p01_similarity"] = ood_info["val_p01_similarity"]
    calibration["ood_val_min_similarity"] = ood_info["val_min_similarity"]

    # Update best checkpoint with calibration + metadata
    best_ckpt.update(
        {
            "state_dict": model.state_dict(),
            "temperature": float(temperature),
            "confidence_threshold": float(cal["confidence_threshold"]),
            "ood_similarity_threshold": float(ood_info["threshold"]),
            "calibration": {
                "temperature": float(temperature),
                "confidence_threshold": float(cal["confidence_threshold"]),
                "ece_before": calibration["ece_before"],
                "ece_after": calibration["ece_after"],
                "ood_similarity_threshold": float(ood_info["threshold"]),
            },
            "best_epoch": int(best_epoch),
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
            "test_accuracy": test_metrics["accuracy"] if test_metrics else None,
            "test_macro_f1": test_metrics["macro_f1"] if test_metrics else None,
            "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
    )
    atomic_torch_save(best_ckpt, best_path)

    # Plots
    cm_source = test_metrics if test_metrics is not None else val_metrics
    cm_title = "Confusion Matrix (Test)" if test_metrics is not None else "Confusion Matrix (Validation)"
    plot_confusion_matrix(cm_source["confusion_matrix"], CLASSES, artifacts_dir / "confusion_matrix.png", cm_title)
    if test_metrics is not None:
        plot_confusion_matrix(val_metrics["confusion_matrix"], CLASSES, artifacts_dir / "confusion_matrix_val.png", "Confusion Matrix (Validation)")
    if external_metrics is not None:
        plot_confusion_matrix(external_metrics["confusion_matrix"], CLASSES, artifacts_dir / "confusion_matrix_external.png", "Confusion Matrix (External)")
    plot_training_curves(history, artifacts_dir / "training_curve.png")
    plot_calibration(calibration["reliability_before"], calibration["reliability_after"], artifacts_dir / "calibration_curve.png")

    # Per-class F1 CSV
    per_class_csv = artifacts_dir / "per_class_f1.csv"
    with open(per_class_csv, "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["split", "label", "precision", "recall", "f1", "support"])
        for split_name, m in (("val", val_metrics), ("test", test_metrics), ("external", external_metrics)):
            if not m:
                continue
            for label in CLASSES:
                row = m["per_class"][label]
                writer.writerow([split_name, label, row["precision"], row["recall"], row["f1"], row["support"]])

    # Prediction CSVs
    def write_predictions(filename: str, items: list[dict], logits: np.ndarray) -> None:
        probs = softmax_np(logits, temperature) if len(items) else np.zeros((0, len(CLASSES)))
        preds = probs.argmax(axis=1) if len(items) else np.zeros((0,), dtype=np.int64)
        out_path = artifacts_dir / filename
        with open(out_path, "w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["path", "true_label", "pred_label", "confidence", "uncertain", "correct"])
            for i, item in enumerate(items):
                pred_label = CLASSES[int(preds[i])]
                conf = float(probs[i, int(preds[i])])
                true_label = item.get("label") or ""
                correct = "" if not true_label else str(pred_label == true_label).lower()
                writer.writerow(
                    [
                        item["rel_path"],
                        true_label,
                        pred_label,
                        f"{conf:.4f}",
                        str(conf < cal["confidence_threshold"]).lower(),
                        correct,
                    ]
                )

    if test_items:
        write_predictions("test_predictions.csv", test_items, test_logits)
    if external_items:
        write_predictions("external_predictions.csv", external_items, external_logits)

    # Label map
    atomic_write_json(
        artifacts_dir / "label_map.json",
        {"classes": [{"index": i, "code": c, "zh": LABELS_ZH[c]} for i, c in enumerate(CLASSES)]},
    )
    atomic_write_json(artifacts_dir / "calibration.json", calibration)

    config = {
        "epochs": args.epochs,
        "patience": args.patience,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "optimizer": "AdamW",
        "scheduler": "CosineAnnealingLR",
        "loss": "weighted CrossEntropyLoss",
        "amp": bool(amp_enabled),
        "img_size": IMG_SIZE,
        "seed": args.seed,
        "workers": args.workers,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "torch_version": torch.__version__,
        "temperature_limit_c": args.temp_limit,
        "temperature_interval_s": args.temp_interval,
        "data_csv": str(args.data),
        "external_csv": str(args.external) if Path(args.external).is_file() else None,
        "best_epoch": int(best_epoch),
        "epochs_completed": int(completed_epochs),
        "early_stopped": bool(early_stopped),
    }
    metrics = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": args.seed,
        "config": config,
        "classes": CLASSES,
        "class_weights": {c: round(float(class_weights[i]), 4) for i, c in enumerate(CLASSES)},
        "data_counts": {
            "train": int(counts["train"]),
            "val": int(counts["val"]),
            "test": int(counts["test"]),
            "external": int(len(external_items)),
            "case_library": int(case_count),
            "ood_reference": int(ood_info["count"]),
        },
        "best_epoch": int(best_epoch),
        "best_val_macro_f1": round(float(best_f1), 4),
        "epochs_completed": int(completed_epochs),
        "epochs_without_improvement": int(epochs_no_improve),
        "early_stopped": bool(early_stopped),
        "history": history,
        "val": val_metrics,
        "test": test_metrics,
        "external": external_metrics,
        "calibration": {k: v for k, v in calibration.items() if not k.startswith("reliability_")},
        "artifacts": {
            "best_weights": "artifacts/vision/best.pt",
            "metrics": "artifacts/vision/metrics.json",
            "confusion_matrix": "artifacts/vision/confusion_matrix.png",
            "confusion_matrix_val": "artifacts/vision/confusion_matrix_val.png" if test_metrics is not None else None,
            "per_class_f1": "artifacts/vision/per_class_f1.csv",
            "training_curve": "artifacts/vision/training_curve.png",
            "calibration": "artifacts/vision/calibration.json",
            "calibration_curve": "artifacts/vision/calibration_curve.png",
            "case_library": "artifacts/vision/case_library.npz",
            "cases": "artifacts/vision/cases.json",
            "ood_reference": "artifacts/vision/ood_reference.npz",
            "label_map": "artifacts/vision/label_map.json",
            "test_predictions": "artifacts/vision/test_predictions.csv" if test_items else None,
            "external_predictions": "artifacts/vision/external_predictions.csv" if external_items else None,
        },
    }
    atomic_write_json(artifacts_dir / "metrics.json", metrics)
    log(f"[完成] 最佳轮次={best_epoch}, val_macro_f1={best_f1:.4f}, 产物目录={artifacts_dir}")


# ---------------------------------------------------------------------------
# CLI / main
# ---------------------------------------------------------------------------
def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="GreenWise 番茄叶片病害 ResNet18 训练与评估")
    parser.add_argument("--data", default="data/split.csv", help="数据清单 CSV（相对项目根目录），列 path,label,split")
    parser.add_argument("--external", default="data/external.csv", help="可选外部测试 CSV（相对项目根目录），列 path,label")
    parser.add_argument("--artifacts", default="artifacts/vision", help="产物输出目录（相对项目根目录）")
    parser.add_argument("--epochs", type=int, default=25, help="最大训练轮数（默认 25）")
    parser.add_argument("--patience", type=int, default=5, help="验证 macro-F1 连续不提升多少轮后早停（默认 5）")
    parser.add_argument("--batch-size", type=int, default=32, help="批大小（默认 32）")
    parser.add_argument("--workers", type=int, default=4, help="DataLoader 进程数（默认 4，Windows 可设 0）")
    parser.add_argument("--lr", type=float, default=3e-4, help="AdamW 学习率（默认 3e-4）")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW 权重衰减（默认 1e-4）")
    parser.add_argument("--seed", type=int, default=SEED, help="随机种子（默认 42）")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"], help="训练设备（默认自动）")
    parser.add_argument("--temp-limit", type=float, default=TEMPERATURE_LIMIT_C, help="GPU 温度上限 °C（默认 90）")
    parser.add_argument("--temp-interval", type=float, default=TEMPERATURE_INTERVAL_S, help="GPU 温度采样间隔秒（默认 1）")
    parser.add_argument("--no-temp-monitor", action="store_true", help="禁用 GPU 温度监控（仅建议 CPU 调试）")
    parser.add_argument("--fresh", action="store_true", help="忽略 last.pt，从头开始训练")
    return parser.parse_args(argv)


def _resolve_cli_path(value: str) -> Path:
    p = Path(value)
    return p if p.is_absolute() else (ROOT / p)


def pick_device(name: str):
    if name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("指定了 --device cuda，但当前环境没有可用 GPU")
        return torch.device("cuda")
    if name == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main(argv=None) -> int:
    args = parse_args(argv)
    artifacts_dir = _resolve_cli_path(args.artifacts)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    data_csv = _resolve_cli_path(args.data)
    external_csv = _resolve_cli_path(args.external)
    args.data = str(data_csv)
    args.external = str(external_csv)

    set_seed(args.seed)
    device = pick_device(args.device)
    amp_enabled = device.type == "cuda"
    log(f"设备={device}" + (f" ({torch.cuda.get_device_name(0)})" if amp_enabled else "") + f", AMP={amp_enabled}, seed={args.seed}")

    # Data
    log(f"[数据] 读取 {data_csv} ...")
    train_items, val_items, test_items = load_split_items(data_csv)
    if not train_items:
        raise ValueError("训练集为空，请检查 data/split.csv")
    train_present = {it["label"] for it in train_items}
    missing_train = [c for c in CLASSES if c not in train_present]
    if missing_train:
        raise ValueError(
            f"训练集缺少类别 {missing_train}（train 仅含 {sorted(train_present)}）；"
            "请检查 data/split.csv 是否按 10 类正确划分"
        )
    if not val_items:
        log("[数据] split=val 为空，按 15% 分层从训练集划出验证集")
        train_items, val_items = stratified_val_split(train_items, frac=0.15, seed=args.seed)
    for _name, _items in (("val", val_items), ("test", test_items)):
        _missing = [c for c in CLASSES if c not in {it["label"] for it in _items}]
        if _items and _missing:
            log(f"[数据] 警告: {_name} 缺少类别 {_missing}")
    external_items = load_external_items(external_csv)
    if not external_items:
        log("[数据] 启动时未发现外部测试集 data/external.csv，将在收尾时重试")
    counts = {"train": len(train_items), "val": len(val_items), "test": len(test_items)}
    log(f"[数据] train={counts['train']}, val={counts['val']}, test={counts['test']}, external={len(external_items)}")
    if test_items:
        seen_paths = {it["rel_path"] for it in train_items + val_items}
        overlap = [it["rel_path"] for it in test_items if it["rel_path"] in seen_paths]
        if overlap:
            log(f"[数据] 警告: test 与 train/val 有 {len(overlap)} 个重复路径，请检查 split.csv")

    class_counts = np.zeros(len(CLASSES), dtype=np.int64)
    for item in train_items:
        class_counts[item["label_idx"]] += 1
    missing_classes = [CLASSES[i] for i in range(len(CLASSES)) if class_counts[i] == 0]
    if missing_classes:
        log(f"[数据] 警告: 训练集缺少类别 {missing_classes}，其类别权重设为 0")
    total_train = int(class_counts.sum())
    class_weights = np.zeros(len(CLASSES), dtype=np.float64)
    for i in range(len(CLASSES)):
        if class_counts[i] > 0:
            class_weights[i] = total_train / (len(CLASSES) * class_counts[i])
    log("[加权] " + ", ".join(f"{c}={class_weights[i]:.3f}" for i, c in enumerate(CLASSES)))

    # Model / loaders / optimizer
    try:
        model = build_model(len(CLASSES), pretrained=True)
    except Exception as exc:
        raise RuntimeError(
            f"加载 ImageNet 预训练 ResNet18 失败（缓存目录 {os.environ.get('TORCH_HOME')}）: {exc}"
        ) from exc
    model.to(device)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(class_weights, dtype=torch.float32, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs), eta_min=args.lr * 0.01)
    scaler = torch.amp.GradScaler("cuda" if device.type == "cuda" else "cpu", enabled=amp_enabled)

    train_loader = make_loader(train_items, train_transform(), args.batch_size, shuffle=True, workers=args.workers, pin_memory=amp_enabled, persistent=args.workers > 0)
    val_loader = make_loader(val_items, eval_transform(), args.batch_size, shuffle=False, workers=args.workers, pin_memory=amp_enabled, persistent=args.workers > 0)

    best_path = artifacts_dir / "best.pt"
    last_path = artifacts_dir / "last.pt"

    start_epoch = 0
    best_f1 = -1.0
    best_epoch = 0
    epochs_no_improve = 0
    history: list[dict] = []
    training_finished = False
    if last_path.is_file() and not args.fresh:
        try:
            resume = torch.load(last_path, map_location=device, weights_only=False)
            model.load_state_dict(resume["model"])
            optimizer.load_state_dict(resume["optimizer"])
            scheduler.load_state_dict(resume["scheduler"])
            start_epoch = int(resume.get("epoch", 0))
            best_f1 = float(resume.get("best_f1", -1.0))
            best_epoch = int(resume.get("best_epoch", 0))
            epochs_no_improve = int(resume.get("epochs_no_improve", 0))
            history = list(resume.get("history", []))
            training_finished = bool(resume.get("finished", False))
            if training_finished and not best_path.is_file():
                log("[续训] 发现已完成标记但缺少 best.pt，改为从头训练")
                training_finished = False
                start_epoch = 0
                best_f1 = -1.0
                best_epoch = 0
                epochs_no_improve = 0
                history = []
                model = build_model(len(CLASSES), pretrained=True).to(device)
                optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs), eta_min=args.lr * 0.01)
                scaler = torch.amp.GradScaler("cuda" if device.type == "cuda" else "cpu", enabled=amp_enabled)
            else:
                log(
                    f"[续训] 从 {last_path} 恢复: start_epoch={start_epoch}, best_f1={best_f1:.4f}, "
                    f"finished={training_finished}, 上次停止原因={resume.get('stop_reason')}"
                )
        except Exception as exc:
            log(f"[续训] 读取 {last_path} 失败，忽略并从头训练: {exc}")
            start_epoch, best_f1, best_epoch, epochs_no_improve, history, training_finished = 0, -1.0, 0, 0, [], False

    thermal = ThermalGuard(args.temp_limit, args.temp_interval, enabled=not args.no_temp_monitor)
    thermal.start()
    completed_epochs = start_epoch
    early_stopped = False
    try:
        if not training_finished:
            for epoch in range(start_epoch, args.epochs):
                thermal.check()
                epoch_start = time.time()
                model.train()
                running_loss = 0.0
                seen = 0
                log(f"===== Epoch {epoch + 1}/{args.epochs} 开始 (lr={optimizer.param_groups[0]['lr']:.2e}) =====")
                for step, (x, y) in enumerate(train_loader):
                    thermal.check()
                    x = x.to(device, non_blocking=True)
                    y = y.to(device, non_blocking=True)
                    optimizer.zero_grad(set_to_none=True)
                    with _autocast(device, amp_enabled):
                        logits = model(x)
                        loss = criterion(logits.float(), y)
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                    running_loss += float(loss.item()) * int(y.size(0))
                    seen += int(y.size(0))
                    if (step + 1) % 50 == 0:
                        log(
                            f"  epoch {epoch + 1} step {step + 1}/{len(train_loader)} "
                            f"loss={running_loss / max(1, seen):.4f} temp={thermal.last_temp if thermal.last_temp is not None else 'n/a'}"
                        )
                thermal.check()
                train_loss = running_loss / max(1, seen)
                val_out = evaluate(model, val_loader, criterion, device, amp_enabled, thermal)
                val_probs = softmax_np(val_out["logits"], 1.0)
                val_preds = val_probs.argmax(axis=1) if len(val_out["labels"]) else np.zeros((0,), dtype=np.int64)
                val_metrics = classification_metrics(val_out["labels"], val_preds, CLASSES)
                scheduler.step()
                epoch_seconds = time.time() - epoch_start
                record = {
                    "epoch": epoch + 1,
                    "train_loss": round(train_loss, 4),
                    "val_loss": round(val_out["loss"], 4),
                    "val_accuracy": val_metrics["accuracy"],
                    "val_macro_f1": val_metrics["macro_f1"],
                    "lr": optimizer.param_groups[0]["lr"],
                    "epoch_seconds": round(epoch_seconds, 1),
                    "gpu_temp_c": thermal.last_temp,
                }
                history.append(record)
                improved = val_metrics["macro_f1"] > best_f1 + 1e-4
                if improved:
                    best_f1 = float(val_metrics["macro_f1"])
                    best_epoch = epoch + 1
                    epochs_no_improve = 0
                    save_best_checkpoint(best_path, model, val_metrics, best_epoch)
                else:
                    epochs_no_improve += 1
                completed_epochs = epoch + 1
                save_last_state(
                    last_path,
                    model,
                    optimizer,
                    scheduler,
                    completed_epochs,
                    best_f1,
                    best_epoch,
                    epochs_no_improve,
                    history,
                    finished=False,
                    stop_reason=None,
                    seed=args.seed,
                )
                log(
                    f"Epoch {epoch + 1}/{args.epochs} 完成: train_loss={train_loss:.4f} val_loss={val_out['loss']:.4f} "
                    f"val_acc={val_metrics['accuracy']:.4f} val_f1={val_metrics['macro_f1']:.4f} "
                    f"best_f1={best_f1:.4f}@{best_epoch} no_improve={epochs_no_improve} "
                    f"temp={thermal.last_temp if thermal.last_temp is not None else 'n/a'} time={epoch_seconds:.1f}s"
                )
                if epochs_no_improve >= args.patience:
                    early_stopped = True
                    log(f"[早停] 验证 macro-F1 连续 {args.patience} 轮未提升（最佳 {best_f1:.4f} @ epoch {best_epoch}）")
                    break
        else:
            log("[续训] 训练阶段已完成，直接重新生成评估与校准产物")

        # Training phase is complete: persist a finished marker so a stop during
        # finalization does not repeat training on the next run.
        save_last_state(
            last_path,
            model,
            optimizer,
            scheduler,
            completed_epochs,
            best_f1,
            best_epoch,
            epochs_no_improve,
            history,
            finished=True,
            stop_reason=None,
            seed=args.seed,
        )
        if not best_path.is_file():
            raise RuntimeError("未找到最佳权重 best.pt，无法生成评估产物")

        case_items = train_items + val_items
        finalize(
            args,
            model,
            best_path,
            artifacts_dir,
            val_loader,
            test_items,
            external_items,
            case_items,
            train_items,
            criterion,
            completed_epochs,
            best_epoch,
            early_stopped,
            history,
            best_f1,
            epochs_no_improve,
            class_weights,
            counts,
            device,
            amp_enabled,
            thermal,
        )
        try:
            last_path.unlink(missing_ok=True)
        except Exception:
            pass
        return 0
    except ThermalStop as exc:
        save_last_state(
            last_path,
            model,
            optimizer,
            scheduler,
            completed_epochs,
            best_f1,
            best_epoch,
            epochs_no_improve,
            history,
            finished=training_finished,
            stop_reason=str(exc),
            seed=args.seed,
        )
        log(f"[温控停训] {exc}；已保存 {last_path}。重新运行同一命令将自动续训。")
        return 0
    except KeyboardInterrupt:
        save_last_state(
            last_path,
            model,
            optimizer,
            scheduler,
            completed_epochs,
            best_f1,
            best_epoch,
            epochs_no_improve,
            history,
            finished=training_finished,
            stop_reason="KeyboardInterrupt",
            seed=args.seed,
        )
        log(f"[中断] 已保存 {last_path}，重新运行同一命令将自动续训。")
        return 130
    finally:
        thermal.stop()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        log(f"[错误] {exc}\n{traceback.format_exc()}")
        raise SystemExit(1)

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
import hashlib
import json
import os
import random
import shutil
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
    write_artifact_manifest,
    build_imagenet_backbone,
    build_model,
    calibrate_threshold,
    classification_metrics,
    eval_transform,
    expected_calibration_error,
    fit_temperature,
    forward_features,
    load_classes_json,
    load_image_rgb,
    log,
    nll_np,
    normalize_label,
    read_csv_rows,
    rel_to_root,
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


def _make_item(
    rel_path: str,
    label: str,
    split: str,
    lineno: int,
    source: Path,
    class_to_idx: dict[str, int] | None = None,
) -> dict:
    try:
        abs_path = resolve_project_path(rel_path, must_exist=True, resolve_symlinks=False)
    except ValueError as exc:
        raise ValueError(f"{source} 第 {lineno} 行 ({rel_path}): {exc}") from exc
    idx_map = CLASS_TO_IDX if class_to_idx is None else class_to_idx
    return {
        "abs_path": abs_path,
        "rel_path": abs_path.relative_to(ROOT).as_posix(),
        "label": label,
        "label_idx": idx_map.get(label, -1),
        "split": split,
        "lineno": lineno,
    }


def load_split_items(
    csv_path: Path,
    classes: list[str] | None = None,
    allowed_splits: tuple[str, ...] = ("train", "val", "test"),
) -> tuple[list[dict], list[dict], list[dict]]:
    if not csv_path.is_file():
        raise FileNotFoundError(f"找不到数据清单 {csv_path}（需要列 path,label,split）")
    rows = read_csv_rows(csv_path, ("path", "label", "split"), classes=classes)
    class_to_idx = CLASS_TO_IDX if classes is None else {name: i for i, name in enumerate(classes)}
    splits: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    allowed = set(allowed_splits)
    seen: set[tuple[str, str]] = set()
    for row in rows:
        split = row.get("split", "")
        if split not in splits:
            raise ValueError(f"{csv_path} 第 {row['lineno']} 行: split 必须是 train/val/test，得到 {split!r}")
        if split not in allowed:
            continue
        item = _make_item(row["path"], row["label"], split, row["lineno"], csv_path, class_to_idx)
        key = (item["rel_path"], split)
        if key in seen:
            continue
        seen.add(key)
        splits[split].append(item)
    return splits["train"], splits["val"], splits["test"]


def load_external_items(csv_path: Path, classes: list[str] | None = None) -> list[dict]:
    """Read an independent external test CSV with path[,label] columns."""
    class_to_idx = CLASS_TO_IDX if classes is None else {name: i for i, name in enumerate(classes)}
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
                label = normalize_label(label_raw, classes=classes) if label_raw else None
            except ValueError as exc:
                raise ValueError(f"{csv_path} 第 {lineno} 行: {exc}") from exc
            item = _make_item(rel, label or "", "external", lineno, csv_path, class_to_idx)
            if item["rel_path"] in seen:
                continue
            seen.add(item["rel_path"])
            item["label"] = label
            item["label_idx"] = class_to_idx[label] if label is not None else -1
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


def make_loader(items: list[dict], transform, batch_size: int, shuffle: bool, workers: int, pin_memory: bool, persistent: bool = False, seed: int = SEED):
    dataset = CsvImageDataset(items, transform)
    generator = None
    if shuffle:
        generator = torch.Generator()
        generator.manual_seed(seed)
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


def evaluate(
    model,
    loader,
    criterion,
    device,
    amp_enabled: bool,
    thermal: ThermalGuard | None = None,
    num_classes: int | None = None,
) -> dict:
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
        n_classes = len(CLASSES) if num_classes is None else int(num_classes)
        logits_np = np.zeros((0, n_classes), dtype=np.float32)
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


def capture_rng_state() -> dict:
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: dict | None) -> None:
    if not isinstance(state, dict):
        return
    try:
        if "python" in state:
            random.setstate(state["python"])
        if "numpy" in state:
            np.random.set_state(state["numpy"])
        if "torch" in state:
            torch_state = state["torch"]
            torch.set_rng_state(torch_state.cpu() if hasattr(torch_state, "cpu") else torch_state)
        if "cuda" in state and torch.cuda.is_available():
            cuda_states = [s.cpu() if hasattr(s, "cpu") else s for s in state["cuda"]]
            torch.cuda.set_rng_state_all(cuda_states)
    except Exception as exc:
        log(f"[续训] 恢复随机状态失败，使用当前随机状态: {exc}")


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
    classes: list[str] | None = None,
    scaler=None,
    training_complete: bool | None = None,
    backbone: str = "resnet18",
) -> None:
    payload = {
        "architecture": backbone,
        "epoch": int(completed_epochs),
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "rng_state": capture_rng_state(),
        "best_f1": float(best_f1),
        "best_epoch": int(best_epoch),
        "epochs_no_improve": int(epochs_no_improve),
        "history": history,
        "finished": bool(finished),
        "training_complete": bool(finished if training_complete is None else training_complete),
        "stop_reason": stop_reason,
        "classes": list(CLASSES if classes is None else classes),
        "img_size": IMG_SIZE,
        "seed": int(seed),
    }
    atomic_torch_save(payload, path)


def save_best_checkpoint(
    path: Path,
    model,
    val_metrics: dict,
    epoch: int,
    classes: list[str] | None = None,
    backbone: str = "resnet18",
) -> None:
    payload = {
        "arch": backbone,
        "architecture": backbone,
        "classes": list(CLASSES if classes is None else classes),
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
    data_csv: Path,
    backbone: str,
    classes: list[str] | None = None,
) -> int:
    class_list = list(CLASSES if classes is None else classes)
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
            "classes": class_list,
            "splits": sorted({it["split"] for it in items}),
            "embedding_dim": int(emb.shape[1]) if emb.ndim == 2 else 0,
            "normalized": True,
            "source": rel_to_root(data_csv),
            "similarity": f"cosine similarity clipped to [0,1] on {backbone} penultimate features",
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
    seed: int = SEED,
    backbone: str = "resnet18",
) -> dict:
    """Build a general leaf-likeness reference bank with the ImageNet backbone.

    The worker compares a query's ImageNet embedding against this bank to reject
    cats/dogs/objects/other plants that pass the colour and blur heuristics.
    """
    log("[范围外检测] 构建 ImageNet 通用叶片参考特征库")
    backbone_model = build_imagenet_backbone(device, backbone=backbone)
    backbone_model.eval()
    rng = np.random.RandomState(seed)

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
                    feat = forward_features(backbone_model, x)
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
        "backbone": f"ImageNet {backbone} (penultimate features, cosine)",
    }
    log(
        f"[范围外检测] 参考库 {len(ref_items)} 张，阈值={threshold:.3f}，"
        f"验证集叶片相似度 p01={info['val_p01_similarity']} min={info['val_min_similarity']}"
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
    classes: list[str] | None = None,
    labels_zh: dict[str, str] | None = None,
    locked_calibration: dict | None = None,
    training_config: dict | None = None,
    locked_ood: dict | None = None,
) -> None:
    class_list = list(CLASSES if classes is None else classes)
    zh_map = dict(LABELS_ZH if labels_zh is None else labels_zh)
    artifacts_rel = rel_to_root(artifacts_dir)
    log("[收尾] 加载最佳权重并做验证集校准")
    best_ckpt = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["state_dict"])
    model.eval()

    val_out = evaluate(model, val_loader, criterion, device, amp_enabled, thermal, num_classes=len(class_list))
    val_logits, val_labels = val_out["logits"], val_out["labels"]
    if len(val_labels) == 0:
        raise RuntimeError("验证集为空，无法校准阈值")
    if locked_calibration is not None:
        temperature = float(locked_calibration["temperature"])
        locked_threshold = float(locked_calibration["confidence_threshold"])
        val_probs = softmax_np(val_logits, temperature)
        val_pred = val_probs.argmax(axis=1)
        val_conf = val_probs.max(axis=1)
        accepted = val_conf >= locked_threshold
        val_acc = float((val_pred == val_labels).mean())
        coverage = float(accepted.mean())
        selective = float((val_pred[accepted] == val_labels[accepted]).mean()) if accepted.any() else 0.0
        cal = {
            "confidence_threshold": round(locked_threshold, 3),
            "val_coverage": round(coverage, 4),
            "val_selective_accuracy": round(selective, 4),
            "val_accuracy": round(val_acc, 4),
            "target_accuracy": locked_calibration.get("target_accuracy"),
            "fallback": bool(locked_calibration.get("threshold_fallback", False)),
        }
        calibration_method = "locked dev calibration (no test-set fitting)"
        log(f"[校准] 使用锁定的 dev 阈值 T={temperature:.3f}, threshold={locked_threshold:.3f}")
    else:
        temperature = fit_temperature(val_logits, val_labels)
        cal = calibrate_threshold(softmax_np(val_logits, temperature), val_labels)
        calibration_method = "temperature scaling (validation NLL) + validation confidence threshold"
    val_probs = softmax_np(val_logits, temperature)
    ece_before = expected_calibration_error(softmax_np(val_logits, 1.0), val_labels)
    ece_after = expected_calibration_error(val_probs, val_labels)
    val_metrics, _val_probs, _val_preds = metrics_from_logits(val_logits, val_labels, temperature, class_list)
    val_metrics["loss"] = round(val_out["loss"], 4)
    calibration = {
        "method": calibration_method,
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
    test_logits = np.zeros((0, len(class_list)), dtype=np.float32)
    test_labels = np.zeros((0,), dtype=np.int64)
    if test_items:
        thermal.check()
        test_loader = make_loader(test_items, eval_transform(), args.batch_size, shuffle=False, workers=args.workers, pin_memory=amp_enabled)
        test_out = evaluate(model, test_loader, criterion, device, amp_enabled, thermal, num_classes=len(class_list))
        test_logits, test_labels = test_out["logits"], test_out["labels"]
        test_metrics, _tp, _tpred = metrics_from_logits(test_logits, test_labels, temperature, class_list)
        test_metrics["loss"] = round(test_out["loss"], 4)
        log(f"[测试集] acc={test_metrics['accuracy']:.4f}, macro_f1={test_metrics['macro_f1']:.4f}, n={test_metrics['n_samples']}")
    else:
        log("[测试集] data/split.csv 中没有 split=test 的样本，跳过测试集评估")

    # External evaluation (optional). Only final mode may read external data.
    if args.mode == "final" and not external_items:
        try:
            external_items = load_external_items(Path(args.external), classes=class_list)
        except Exception as exc:
            log(f"[外部测试] 重新读取 {args.external} 失败: {exc}")
            external_items = []
        if external_items:
            log(f"[外部测试] 收尾时加载到外部测试集，共 {len(external_items)} 张")
    external_metrics = None
    external_labeled = [it for it in external_items if it.get("label") is not None]
    external_logits = np.zeros((0, len(class_list)), dtype=np.float32)
    if external_items:
        thermal.check()
        ext_loader = make_loader(external_items, eval_transform(), args.batch_size, shuffle=False, workers=args.workers, pin_memory=amp_enabled)
        ext_out = evaluate(model, ext_loader, criterion, device, amp_enabled, thermal, num_classes=len(class_list))
        external_logits = ext_out["logits"]
        if len(external_labeled) == len(external_items) and external_items:
            ext_labels = ext_out["labels"]
            external_metrics, _ep, _epred = metrics_from_logits(external_logits, ext_labels, temperature, class_list)
            external_metrics["loss"] = round(ext_out["loss"], 4)
            log(f"[外部测试] acc={external_metrics['accuracy']:.4f}, macro_f1={external_metrics['macro_f1']:.4f}, n={external_metrics['n_samples']}")
        else:
            log(f"[外部测试] 共 {len(external_items)} 张，其中 {len(external_labeled)} 张有标签；仅输出预测清单")
    else:
        log("[外部测试] 未找到 data/external.csv，跳过外部测试")

    # Only the selected reference items enter the retrieval library.
    case_count: int | None = None
    if args.no_case_library:
        log("[病例库] 已通过 --no-case-library 跳过特征提取")
    else:
        log(f"[病例库] 从 {rel_to_root(Path(args.data))} 提取特征，共 {len(case_items)} 张")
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
            data_csv=Path(args.data),
            backbone=args.backbone,
            classes=class_list,
        )

    ood_info = locked_ood
    if locked_ood is not None:
        calibration["ood_lock"] = locked_ood
    elif args.no_ood:
        log("[范围外检测] 已通过 --no-ood 跳过通用叶片参考库构建")
    else:
        ood_info = build_ood_reference(
            train_items=train_items,
            val_items=list(val_loader.dataset.items),
            device=device,
            amp_enabled=amp_enabled,
            workers=args.workers,
            batch_size=args.batch_size,
            thermal=thermal,
            out_npz=artifacts_dir / "ood_reference.npz",
            seed=args.seed,
            backbone=getattr(args, "backbone", "resnet18"),
        )
    ood_threshold = float(ood_info["threshold"]) if ood_info is not None else None
    calibration["ood_similarity_threshold"] = ood_threshold
    calibration["ood_reference_count"] = ood_info["count"] if ood_info is not None else None
    calibration["ood_val_p01_similarity"] = ood_info["val_p01_similarity"] if ood_info is not None else None
    calibration["ood_val_min_similarity"] = ood_info["val_min_similarity"] if ood_info is not None else None

    # Update best checkpoint with calibration + metadata
    best_ckpt.update(
        {
            "state_dict": model.state_dict(),
            "architecture": getattr(args, "backbone", "resnet18"),
            "arch": getattr(args, "backbone", "resnet18"),
            "classes": class_list,
            "temperature": float(temperature),
            "confidence_threshold": float(cal["confidence_threshold"]),
            "ood_similarity_threshold": ood_threshold,
            "calibration": {
                "temperature": float(temperature),
                "confidence_threshold": float(cal["confidence_threshold"]),
                "ece_before": calibration["ece_before"],
                "ece_after": calibration["ece_after"],
                "ood_similarity_threshold": ood_threshold,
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
    plot_confusion_matrix(cm_source["confusion_matrix"], class_list, artifacts_dir / "confusion_matrix.png", cm_title)
    if test_metrics is not None:
        plot_confusion_matrix(val_metrics["confusion_matrix"], class_list, artifacts_dir / "confusion_matrix_val.png", "Confusion Matrix (Validation)")
    if external_metrics is not None:
        plot_confusion_matrix(external_metrics["confusion_matrix"], class_list, artifacts_dir / "confusion_matrix_external.png", "Confusion Matrix (External)")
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
            for label in class_list:
                row = m["per_class"][label]
                writer.writerow([split_name, label, row["precision"], row["recall"], row["f1"], row["support"]])

    # Prediction CSVs
    def write_predictions(filename: str, items: list[dict], logits: np.ndarray) -> None:
        probs = softmax_np(logits, temperature) if len(items) else np.zeros((0, len(class_list)))
        preds = probs.argmax(axis=1) if len(items) else np.zeros((0,), dtype=np.int64)
        out_path = artifacts_dir / filename
        with open(out_path, "w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["path", "true_label", "pred_label", "confidence", "uncertain", "correct"])
            for i, item in enumerate(items):
                pred_label = class_list[int(preds[i])]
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
        {"classes": [{"index": i, "code": c, "zh": zh_map.get(c, c)} for i, c in enumerate(class_list)]},
    )
    atomic_write_json(artifacts_dir / "calibration.json", calibration)

    if training_config is not None:
        config = build_final_config(training_config, args, best_epoch, completed_epochs, early_stopped)
    else:
        config = {
            "mode": args.mode,
            "backbone": getattr(args, "backbone", "resnet18"),
            "freeze_epochs": getattr(args, "freeze_epochs", 0),
            "head_lr": getattr(args, "head_lr", None),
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
            "external_csv": str(args.external) if args.mode == "final" and Path(args.external).is_file() else None,
            "best_epoch": int(best_epoch),
            "epochs_completed": int(completed_epochs),
            "early_stopped": bool(early_stopped),
        }
    metrics = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "mode": args.mode,
        "seed": args.seed,
        "config": config,
        "classes": class_list,
        "class_weights": {c: round(float(class_weights[i]), 4) for i, c in enumerate(class_list)},
        "data_counts": {
            "train": int(counts["train"]),
            "val": int(counts["val"]),
            "test": int(counts["test"]),
            "external": int(len(external_items)),
            "case_library": int(case_count) if case_count is not None else None,
            "ood_reference": int(ood_info["count"]) if ood_info is not None else None,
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
            "best_weights": f"{artifacts_rel}/best.pt",
            "metrics": f"{artifacts_rel}/metrics.json",
            "confusion_matrix": f"{artifacts_rel}/confusion_matrix.png",
            "confusion_matrix_val": f"{artifacts_rel}/confusion_matrix_val.png" if test_metrics is not None else None,
            "per_class_f1": f"{artifacts_rel}/per_class_f1.csv",
            "training_curve": f"{artifacts_rel}/training_curve.png",
            "calibration": f"{artifacts_rel}/calibration.json",
            "calibration_curve": f"{artifacts_rel}/calibration_curve.png",
            "case_library": f"{artifacts_rel}/case_library.npz" if case_count is not None else None,
            "cases": f"{artifacts_rel}/cases.json" if case_count is not None else None,
            "ood_reference": f"{artifacts_rel}/ood_reference.npz" if ood_info is not None else None,
            "label_map": f"{artifacts_rel}/label_map.json",
            "test_predictions": f"{artifacts_rel}/test_predictions.csv" if test_items else None,
            "external_predictions": f"{artifacts_rel}/external_predictions.csv" if external_items else None,
        },
    }
    atomic_write_json(artifacts_dir / "metrics.json", metrics)
    publish_names = publish_artifact_names(ood_info)
    if args.mode == "final" and all((artifacts_dir / name).is_file() for name in publish_names):
        write_artifact_manifest(artifacts_dir, publish_names)
        log(f"[发布] 已写入产物清单 manifest.json（{len(publish_names)} 个文件）")
    elif args.mode != "final":
        log("[发布] dev 模式不写正式 manifest.json；最终评估请使用 --mode final --lock dev_lock.json")
    log(f"[完成] 最佳轮次={best_epoch}, val_macro_f1={best_f1:.4f}, 产物目录={artifacts_dir}")


# ---------------------------------------------------------------------------
# CLI / main
# ---------------------------------------------------------------------------
def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="GreenWise 叶片病害 ResNet18 训练与评估")
    parser.add_argument("--data", default="data/split.csv", help="数据清单 CSV（相对项目根目录），列 path,label,split")
    parser.add_argument("--external", default="data/external.csv", help="可选外部测试 CSV（相对项目根目录），列 path,label")
    parser.add_argument("--artifacts", default="artifacts/vision", help="产物输出目录（相对项目根目录）")
    parser.add_argument("--epochs", type=int, default=25, help="最大训练轮数（默认 25）")
    parser.add_argument("--patience", type=int, default=5, help="验证 macro-F1 连续不提升多少轮后早停（默认 5）")
    parser.add_argument("--batch-size", type=int, default=32, help="批大小（默认 32）")
    parser.add_argument("--workers", type=int, default=4, help="DataLoader 进程数（默认 4，Windows 可设 0）")
    parser.add_argument("--lr", type=float, default=3e-4, help="AdamW 学习率（默认 3e-4）")
    parser.add_argument("--head-lr", type=float, default=None, help="分类头学习率；默认与 --lr 相同")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW 权重衰减（默认 1e-4）")
    parser.add_argument(
        "--backbone",
        choices=["resnet18", "efficientnet_b0"],
        default="resnet18",
        help="模型主干（默认 resnet18；M2 使用 efficientnet_b0）",
    )
    parser.add_argument("--freeze-epochs", type=int, default=0, help="前 N 轮冻结主干，只训练分类头（默认 0）")
    parser.add_argument("--seed", type=int, default=SEED, help="随机种子（默认 42）")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"], help="训练设备（默认自动）")
    parser.add_argument("--temp-limit", type=float, default=TEMPERATURE_LIMIT_C, help="GPU 温度上限 °C（默认 90）")
    parser.add_argument("--temp-interval", type=float, default=TEMPERATURE_INTERVAL_S, help="GPU 温度采样间隔秒（默认 1）")
    parser.add_argument("--no-temp-monitor", action="store_true", help="禁用 GPU 温度监控（仅建议 CPU 调试）")
    parser.add_argument("--fresh", action="store_true", help="忽略 last.pt，从头开始训练")
    parser.add_argument(
        "--mode",
        choices=["dev", "final"],
        default="dev",
        help="dev: 只用 train/val，不读取 test/external，不写正式发布清单；final: 校验 dev_lock 后读取 test/external 做锁定评估",
    )
    parser.add_argument(
        "--lock",
        default=None,
        help="final 模式必填：dev 模式生成的 dev_lock.json（相对项目根目录）",
    )
    parser.add_argument(
        "--classes-json",
        default=None,
        help="可选类别定义 JSON（相对项目根目录）；支持 {\"classes\":[{\"code\",\"zh\"}]} 或 [\"code\",...]；默认使用内置番茄 10 类",
    )
    parser.add_argument("--no-ood", action="store_true", help="跳过通用叶片 OOD 参考库构建（多作物训练）")
    parser.add_argument("--ood-lock", help="final 复用预先校准的 OOD 参考库及阈值，不重新拟合")
    parser.add_argument("--no-case-library", action="store_true", help="跳过病例库特征提取")
    return parser.parse_args(argv)


def _resolve_cli_path(value: str) -> Path:
    p = Path(value)
    return p if p.is_absolute() else (ROOT / p)


def _make_optimizer(model, backbone: str, lr: float, head_lr: float, weight_decay: float):
    if backbone == "efficientnet_b0":
        head = list(model.classifier.parameters())
        head_ids = {id(p) for p in head}
        body = [p for p in model.parameters() if id(p) not in head_ids]
    else:
        head = list(model.fc.parameters())
        head_ids = {id(p) for p in head}
        body = [p for p in model.parameters() if id(p) not in head_ids]
    if abs(float(head_lr) - float(lr)) < 1e-12:
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    return torch.optim.AdamW(
        [
            {"params": body, "lr": lr},
            {"params": head, "lr": head_lr},
        ],
        weight_decay=weight_decay,
    )


def _set_backbone_trainable(model, backbone: str, trainable: bool) -> None:
    if backbone == "efficientnet_b0":
        params = model.features.parameters()
    else:
        params = (p for name, p in model.named_parameters() if not name.startswith("fc."))
    for param in params:
        param.requires_grad = bool(trainable)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


_TRAINING_CONFIG_KEYS = (
    "backbone",
    "architecture",
    "freeze_epochs",
    "head_lr",
    "epochs",
    "patience",
    "batch_size",
    "lr",
    "weight_decay",
    "optimizer",
    "scheduler",
    "loss",
    "amp",
    "img_size",
    "seed",
    "workers",
    "temperature_limit_c",
    "temperature_interval_s",
)


def _normalize_path_text(value) -> str:
    text = str(value).strip().replace("\\", "/")
    while "//" in text:
        text = text.replace("//", "/")
    if len(text) > 1:
        text = text.rstrip("/")
    return text


def _is_windows_abs(text: str) -> bool:
    return len(text) >= 3 and text[0].isalpha() and text[1] == ":" and text[2] == "/"


def _path_text_equal(left: str, right: str) -> bool:
    if os.name == "nt":
        return left.casefold() == right.casefold()
    return left == right


def _paths_equivalent(a, b) -> bool:
    """Compare CSV paths across relative/absolute and Windows/POSIX forms."""
    na = _normalize_path_text(a)
    nb = _normalize_path_text(b)
    if not na or not nb:
        return False
    if _path_text_equal(na, nb):
        return True
    for text, other in ((na, nb), (nb, na)):
        if _is_windows_abs(text) and not other.startswith("/") and not _is_windows_abs(other):
            tail = "/" + other
            if (text.casefold().endswith(tail.casefold()) if os.name == "nt" else text.endswith(tail)):
                return True

    def _resolve(value):
        p = Path(str(value))
        if not p.is_absolute():
            p = ROOT / p
        try:
            return p.resolve()
        except Exception:
            return p

    ra, rb = _resolve(a), _resolve(b)
    return _path_text_equal(str(ra).replace("\\", "/"), str(rb).replace("\\", "/"))


def validate_final_lock(lock_path: Path, classes: list[str], data_csv: Path, architecture: str = "resnet18") -> tuple[dict, Path]:
    """Validate the dev lock before final mode reads test/external data."""
    if not lock_path.is_file():
        raise FileNotFoundError(f"final 模式需要 dev 锁文件: {lock_path}")
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    if not isinstance(lock, dict):
        raise ValueError("dev 锁文件必须是 JSON 对象")
    if lock.get("mode") not in (None, "dev"):
        raise ValueError(f"锁文件 mode 不是 dev: {lock.get('mode')!r}")
    if lock.get("architecture") != architecture:
        raise ValueError(f"锁文件架构不匹配: {lock.get('architecture')!r} != {architecture!r}")
    if int(lock.get("img_size", 0)) != IMG_SIZE:
        raise ValueError(f"锁文件输入尺寸不匹配: {lock.get('img_size')} != {IMG_SIZE}")
    if list(lock.get("classes", [])) != list(classes):
        raise ValueError("锁文件类别与当前 --classes-json 不一致")
    lock_data_csv = lock.get("data_csv")
    if not isinstance(lock_data_csv, str) or not lock_data_csv.strip():
        raise ValueError("锁文件缺少 data_csv")
    if not _paths_equivalent(lock_data_csv, data_csv):
        raise ValueError(f"锁文件 data_csv 与当前 --data 不一致: {lock_data_csv!r} != {str(data_csv)!r}")
    expected_data = lock.get("data_sha256")
    if not expected_data or _sha256_file(data_csv) != expected_data:
        raise ValueError("锁文件 data_sha256 与当前数据清单不一致")
    weights_rel = lock.get("weights_path")
    if not isinstance(weights_rel, str) or not weights_rel:
        raise ValueError("锁文件缺少 weights_path")
    weights_path = _resolve_cli_path(weights_rel)
    if not weights_path.is_file():
        raise FileNotFoundError(f"锁文件权重不存在: {weights_path}")
    if _sha256_file(weights_path) != lock.get("weights_sha256"):
        raise ValueError("锁文件 weights_sha256 与当前权重不一致")
    cal = lock.get("calibration")
    if not isinstance(cal, dict) or "temperature" not in cal or "confidence_threshold" not in cal:
        raise ValueError("锁文件缺少 calibration.temperature / confidence_threshold")
    return lock, weights_path


def ensure_final_output_dir(artifacts_dir: Path, lock_path: Path, weights_path: Path) -> None:
    """Refuse to write final artifacts over the dev artifact directory."""
    out = artifacts_dir.resolve()
    for dev_dir in {lock_path.parent.resolve(), weights_path.parent.resolve()}:
        if out == dev_dir:
            raise ValueError(f"final 产物目录不能与 dev 目录相同: {artifacts_dir}（会覆盖 dev 锁定产物）")
    if (artifacts_dir / "dev_lock.json").is_file():
        raise ValueError(f"final 产物目录 {artifacts_dir} 含 dev_lock.json，拒绝覆盖 dev 产物")
    metrics_path = artifacts_dir / "metrics.json"
    if metrics_path.is_file():
        try:
            existing = json.loads(metrics_path.read_text(encoding="utf-8"))
        except Exception:
            existing = None
        if isinstance(existing, dict) and existing.get("mode") == "dev":
            raise ValueError(f"final 产物目录 {artifacts_dir} 含 dev metrics.json，拒绝覆盖 dev 产物")


def _validate_lock_metrics_consistency(lock: dict, metrics: dict, metrics_path: Path | None = None) -> None:
    if not isinstance(metrics, dict):
        raise ValueError("对应 dev metrics.json 必须是 JSON 对象")
    where = f" {metrics_path}" if metrics_path is not None else ""
    if metrics.get("mode") not in (None, "dev"):
        raise ValueError(f"对应 metrics.json{where} 不是 dev 模式: {metrics.get('mode')!r}")
    if metrics.get("classes") is not None and list(metrics["classes"]) != list(lock.get("classes", [])):
        raise ValueError(f"锁文件类别与对应 metrics.json{where} 不一致")
    cfg = metrics.get("config")
    if cfg is not None and not isinstance(cfg, dict):
        raise ValueError(f"对应 metrics.json{where} 的 config 必须是对象")
    if isinstance(cfg, dict):
        cfg_arch = cfg.get("backbone", cfg.get("architecture"))
        if cfg_arch is not None and cfg_arch != lock.get("architecture"):
            raise ValueError(f"锁文件架构与对应 metrics.json{where} config 不一致: {lock.get('architecture')!r} != {cfg_arch!r}")
        if cfg.get("img_size") is not None and int(cfg["img_size"]) != int(lock.get("img_size", 0)):
            raise ValueError(f"锁文件输入尺寸与对应 metrics.json{where} config 不一致")
        if cfg.get("data_csv") and lock.get("data_csv") and not _paths_equivalent(cfg["data_csv"], lock["data_csv"]):
            raise ValueError(f"锁文件 data_csv 与对应 metrics.json{where} config 不一致")
        for key in ("best_epoch", "epochs_completed"):
            if cfg.get(key) is not None and lock.get(key) is not None and int(cfg[key]) != int(lock[key]):
                raise ValueError(f"锁文件 {key} 与对应 metrics.json{where} config 不一致")
    for key in ("best_epoch", "epochs_completed"):
        if metrics.get(key) is not None and lock.get(key) is not None and int(metrics[key]) != int(lock[key]):
            raise ValueError(f"锁文件 {key} 与对应 metrics.json{where} 不一致")
    if lock.get("val_macro_f1") is not None and metrics.get("best_val_macro_f1") is not None:
        if abs(float(lock["val_macro_f1"]) - float(metrics["best_val_macro_f1"])) > 1e-3:
            raise ValueError(f"锁文件 val_macro_f1 与对应 metrics.json{where} 不一致")


def load_dev_provenance(lock: dict, lock_path: Path, weights_path: Path) -> dict:
    """Load the real training config/history from dev_lock or sibling dev metrics.

    Old locks only carry hashes/epochs; they inherit provenance from the
    metrics.json next to the locked weights. New locks embed it directly.
    """
    candidates = [weights_path.parent / "metrics.json", lock_path.parent / "metrics.json"]
    metrics_path = next((p for p in candidates if p.is_file()), None)
    metrics = None
    if metrics_path is not None:
        try:
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ValueError(f"无法读取对应 dev metrics {metrics_path}: {exc}") from exc
        _validate_lock_metrics_consistency(lock, metrics, metrics_path)

    cfg_lock = lock.get("config") if isinstance(lock.get("config"), dict) else None
    cfg_metrics = metrics.get("config") if isinstance(metrics, dict) and isinstance(metrics.get("config"), dict) else None
    if cfg_lock is not None and cfg_metrics is not None:
        for key in _TRAINING_CONFIG_KEYS:
            if key in cfg_lock and key in cfg_metrics and cfg_lock[key] != cfg_metrics[key]:
                raise ValueError(f"锁文件 config.{key} 与对应 dev metrics 不一致")
        config = {**cfg_lock, **cfg_metrics}
    elif cfg_metrics is not None:
        config = dict(cfg_metrics)
    elif cfg_lock is not None:
        config = dict(cfg_lock)
    else:
        raise ValueError("无法继承训练配置：锁文件缺少 config，且未找到含 config 的 dev metrics.json")
    cfg_arch = config.get("backbone", config.get("architecture"))
    if cfg_arch is not None and cfg_arch != lock.get("architecture"):
        raise ValueError(f"继承的训练配置架构与锁文件不一致: {cfg_arch!r} != {lock.get('architecture')!r}")

    def _pick(key: str):
        in_lock = key in lock
        in_metrics = isinstance(metrics, dict) and key in metrics
        if in_lock and in_metrics and lock[key] != metrics[key]:
            raise ValueError(f"锁文件 {key} 与对应 dev metrics 不一致")
        if in_metrics:
            return metrics[key]
        if in_lock:
            return lock[key]
        raise ValueError(f"无法继承训练记录：锁文件与对应 dev metrics 均缺少 {key}")

    history = _pick("history")
    if not isinstance(history, list):
        raise ValueError("继承的 history 必须是列表")
    early_stopped = _pick("early_stopped")
    if not isinstance(early_stopped, bool):
        raise ValueError("继承的 early_stopped 必须是布尔值")
    epochs_no_improve = _pick("epochs_without_improvement")
    if isinstance(epochs_no_improve, bool) or not isinstance(epochs_no_improve, (int, float)):
        raise ValueError("继承的 epochs_without_improvement 必须是整数")
    return {
        "config": config,
        "history": history,
        "early_stopped": bool(early_stopped),
        "epochs_without_improvement": int(epochs_no_improve),
    }


def build_final_config(
    training_config: dict,
    args,
    best_epoch: int,
    completed_epochs: int,
    early_stopped: bool,
) -> dict:
    """Build final metrics config from the real dev training config."""
    config = dict(training_config)
    config["mode"] = args.mode
    if "data_csv" not in config:
        config["data_csv"] = str(args.data)
    config["external_csv"] = str(args.external) if args.mode == "final" and Path(args.external).is_file() else None
    config["best_epoch"] = int(best_epoch)
    config["epochs_completed"] = int(completed_epochs)
    config["early_stopped"] = bool(early_stopped)
    return config


def publish_artifact_names(ood_info: dict | None) -> list[str]:
    names = [
        "best.pt",
        "label_map.json",
        "calibration.json",
        "metrics.json",
        "cases.json",
        "case_library.npz",
    ]
    if ood_info is not None:
        names.append("ood_reference.npz")
    return names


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
    if args.classes_json:
        classes, labels_zh = load_classes_json(_resolve_cli_path(args.classes_json))
        log(f"[类别] 从 {args.classes_json} 加载 {len(classes)} 个类别")
    else:
        classes = list(CLASSES)
        labels_zh = dict(LABELS_ZH)
    artifacts_dir = _resolve_cli_path(args.artifacts)
    data_csv = _resolve_cli_path(args.data)
    external_csv = _resolve_cli_path(args.external)
    args.data = str(data_csv)
    args.external = str(external_csv)
    dev_mode = args.mode == "dev"
    lock = None
    lock_weights = None
    provenance = None
    locked_ood = None
    if args.ood_lock and (dev_mode or args.no_ood):
        raise ValueError("--ood-lock 仅供 final 使用，且不能与 --no-ood 同用")
    if not dev_mode:
        if not args.lock:
            raise ValueError("--mode final 需要 --lock <dev_lock.json>；测试/外部集尚未读取")
        lock_path = _resolve_cli_path(args.lock)
        lock, lock_weights = validate_final_lock(lock_path, classes, data_csv, architecture=args.backbone)
        ensure_final_output_dir(artifacts_dir, lock_path, lock_weights)
        provenance = load_dev_provenance(lock, lock_path, lock_weights)
        # Sampling the reference bank must use the same seed as the locked run.
        args.seed = provenance["config"]["seed"]
        log(
            f"[锁定] 校验通过: {args.lock} -> {rel_to_root(lock_weights)}；"
            f"继承训练配置/历史/early_stopped={provenance['early_stopped']}/"
            f"epochs_without_improvement={provenance['epochs_without_improvement']}"
        )
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    if args.ood_lock:
        from vision.ood_lock import install_ood_lock

        locked_ood = install_ood_lock(
            _resolve_cli_path(args.ood_lock), data_csv, args.backbone, args.seed,
            artifacts_dir / "ood_reference.npz",
        )
        log(f"[锁定] OOD 参考库 {locked_ood['count']} 张，阈值={locked_ood['threshold']}")
    if dev_mode:
        log("[模式] dev: 仅读取 train/val，不读取 test/external，不写正式 manifest")

    set_seed(args.seed)
    device = pick_device(args.device)
    amp_enabled = device.type == "cuda"
    log(f"设备={device}" + (f" ({torch.cuda.get_device_name(0)})" if amp_enabled else "") + f", AMP={amp_enabled}, seed={args.seed}")

    # Data
    log(f"[数据] 读取 {data_csv} ...")
    allowed_splits = ("train", "val") if dev_mode else ("train", "val", "test")
    train_items, val_items, test_items = load_split_items(data_csv, classes=classes, allowed_splits=allowed_splits)
    if not train_items:
        raise ValueError("训练集为空，请检查 data/split.csv")
    train_present = {it["label"] for it in train_items}
    missing_train = [c for c in classes if c not in train_present]
    if missing_train:
        raise ValueError(
            f"训练集缺少类别 {missing_train}（train 仅含 {sorted(train_present)}）；"
            f"请检查 {args.data} 是否按 {len(classes)} 类正确划分"
        )
    if not val_items:
        log("[数据] split=val 为空，按 15% 分层从训练集划出验证集")
        train_items, val_items = stratified_val_split(train_items, frac=0.15, seed=args.seed)
    for _name, _items in (("val", val_items), ("test", test_items)):
        _missing = [c for c in classes if c not in {it["label"] for it in _items}]
        if _items and _missing:
            log(f"[数据] 警告: {_name} 缺少类别 {_missing}")
    if dev_mode:
        test_items = []
        external_items = []
    else:
        external_items = load_external_items(external_csv, classes=classes)
        if not external_items:
            log("[数据] 启动时未发现外部测试集 data/external.csv，将在收尾时重试")
    counts = {"train": len(train_items), "val": len(val_items), "test": len(test_items)}
    log(f"[数据] train={counts['train']}, val={counts['val']}, test={counts['test']}, external={len(external_items)}")
    if test_items:
        seen_paths = {it["rel_path"] for it in train_items + val_items}
        overlap = [it["rel_path"] for it in test_items if it["rel_path"] in seen_paths]
        if overlap:
            log(f"[数据] 警告: test 与 train/val 有 {len(overlap)} 个重复路径，请检查 split.csv")

    class_counts = np.zeros(len(classes), dtype=np.int64)
    for item in train_items:
        class_counts[item["label_idx"]] += 1
    missing_classes = [classes[i] for i in range(len(classes)) if class_counts[i] == 0]
    if missing_classes:
        log(f"[数据] 警告: 训练集缺少类别 {missing_classes}，其类别权重设为 0")
    total_train = int(class_counts.sum())
    class_weights = np.zeros(len(classes), dtype=np.float64)
    for i in range(len(classes)):
        if class_counts[i] > 0:
            class_weights[i] = total_train / (len(classes) * class_counts[i])
    log("[加权] " + ", ".join(f"{c}={class_weights[i]:.3f}" for i, c in enumerate(classes)))

    # Model / loaders / optimizer
    head_lr = args.lr if args.head_lr is None else args.head_lr
    try:
        model = build_model(len(classes), pretrained=True, backbone=args.backbone)
    except Exception as exc:
        raise RuntimeError(
            f"加载 ImageNet 预训练 {args.backbone} 失败（缓存目录 {os.environ.get('TORCH_HOME')}）: {exc}"
        ) from exc
    model.to(device)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(class_weights, dtype=torch.float32, device=device))
    optimizer = _make_optimizer(model, args.backbone, args.lr, head_lr, args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs), eta_min=args.lr * 0.01)
    scaler = torch.amp.GradScaler("cuda" if device.type == "cuda" else "cpu", enabled=amp_enabled)

    train_loader = make_loader(train_items, train_transform(), args.batch_size, shuffle=True, workers=args.workers, pin_memory=amp_enabled, persistent=args.workers > 0, seed=args.seed)
    val_loader = make_loader(val_items, eval_transform(), args.batch_size, shuffle=False, workers=args.workers, pin_memory=amp_enabled, persistent=args.workers > 0)

    if not dev_mode:
        ckpt = torch.load(lock_weights, map_location=device, weights_only=False)
        ckpt_arch = ckpt.get("architecture", ckpt.get("arch"))
        if ckpt_arch is not None and ckpt_arch != lock.get("architecture"):
            raise ValueError(
                f"锁文件权重架构与锁文件不一致: {ckpt_arch!r} != {lock.get('architecture')!r}"
            )
        if ckpt.get("img_size") is not None and int(ckpt["img_size"]) != IMG_SIZE:
            raise ValueError(f"锁文件权重输入尺寸不匹配: {ckpt.get('img_size')} != {IMG_SIZE}")
        if list(ckpt.get("classes", [])) != list(classes):
            raise ValueError("锁文件权重类别与当前类别不一致")
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        final_best_path = artifacts_dir / "best.pt"
        if final_best_path.resolve() != lock_weights.resolve():
            shutil.copyfile(lock_weights, final_best_path)
        thermal = ThermalGuard(args.temp_limit, args.temp_interval, enabled=not args.no_temp_monitor)
        thermal.start()
        try:
            finalize(
                args,
                model,
                final_best_path,
                artifacts_dir,
                val_loader,
                test_items,
                external_items,
                train_items,
                train_items,
                criterion,
                int(lock.get("epochs_completed", lock.get("best_epoch", 0))),
                int(lock.get("best_epoch", 0)),
                provenance["early_stopped"],
                provenance["history"],
                float(lock.get("val_macro_f1", 0.0)),
                provenance["epochs_without_improvement"],
                class_weights,
                counts,
                device,
                amp_enabled,
                thermal,
                classes=classes,
                labels_zh=labels_zh,
                locked_calibration=lock["calibration"],
                training_config=provenance["config"],
                locked_ood=locked_ood,
            )
            log("[最终评估] 完成；未使用 test/external 重新训练或重新拟合阈值")
            return 0
        finally:
            thermal.stop()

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
            resume_classes = resume.get("classes")
            if resume_classes is not None and list(resume_classes) != list(classes):
                raise RuntimeError(
                    f"续训类别不一致：checkpoint={len(resume_classes)} 类，当前={len(classes)} 类"
                )
            if int(resume.get("img_size", IMG_SIZE)) != IMG_SIZE:
                raise RuntimeError(
                    f"续训输入尺寸不一致：checkpoint={resume.get('img_size')}，当前={IMG_SIZE}"
                )
            if resume.get("architecture", "resnet18") != args.backbone:
                raise RuntimeError(
                    f"续训 backbone 不一致：checkpoint={resume.get('architecture', 'resnet18')}，当前={args.backbone}"
                )
            model.load_state_dict(resume["model"])
            optimizer.load_state_dict(resume["optimizer"])
            scheduler.load_state_dict(resume["scheduler"])
            if resume.get("scaler") and scaler is not None:
                try:
                    scaler.load_state_dict(resume["scaler"])
                except Exception as exc:
                    log(f"[续训] 恢复 AMP scaler 状态失败: {exc}")
            restore_rng_state(resume.get("rng_state"))
            start_epoch = int(resume.get("epoch", 0))
            best_f1 = float(resume.get("best_f1", -1.0))
            best_epoch = int(resume.get("best_epoch", 0))
            epochs_no_improve = int(resume.get("epochs_no_improve", 0))
            history = list(resume.get("history", []))
            training_finished = bool(resume.get("training_complete", resume.get("finished", False)))
            if training_finished and not best_path.is_file():
                log("[续训] 发现已完成标记但缺少 best.pt，改为从头训练")
                training_finished = False
                start_epoch = 0
                best_f1 = -1.0
                best_epoch = 0
                epochs_no_improve = 0
                history = []
                model = build_model(len(classes), pretrained=True, backbone=args.backbone).to(device)
                optimizer = _make_optimizer(model, args.backbone, args.lr, head_lr, args.weight_decay)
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
                frozen = args.freeze_epochs > 0 and epoch < args.freeze_epochs
                _set_backbone_trainable(model, args.backbone, not frozen)
                model.train()
                if frozen and args.backbone == "efficientnet_b0":
                    model.features.eval()
                running_loss = 0.0
                seen = 0
                log(f"===== Epoch {epoch + 1}/{args.epochs} 开始 (lr={optimizer.param_groups[0]['lr']:.2e}, frozen={frozen}) =====")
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
                val_out = evaluate(model, val_loader, criterion, device, amp_enabled, thermal, num_classes=len(classes))
                val_probs = softmax_np(val_out["logits"], 1.0)
                val_preds = val_probs.argmax(axis=1) if len(val_out["labels"]) else np.zeros((0,), dtype=np.int64)
                val_metrics = classification_metrics(val_out["labels"], val_preds, classes)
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
                    save_best_checkpoint(best_path, model, val_metrics, best_epoch, classes=classes, backbone=args.backbone)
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
                    classes=classes,
                    scaler=scaler,
                    training_complete=False,
                    backbone=args.backbone,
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
        training_finished = True

        # Keep finished=False until finalization succeeds. If finalization is
        # interrupted, the next run reloads last.pt, skips the completed epochs
        # (start_epoch == epochs) and retries finalization.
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
            classes=classes,
            scaler=scaler,
            training_complete=True,
            backbone=args.backbone,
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
            classes=classes,
            labels_zh=labels_zh,
        )
        if dev_mode:
            cal_payload = json.loads((artifacts_dir / "calibration.json").read_text(encoding="utf-8"))
            dev_metrics = json.loads((artifacts_dir / "metrics.json").read_text(encoding="utf-8"))
            atomic_write_json(
                artifacts_dir / "dev_lock.json",
                {
                    "mode": "dev",
                    "architecture": args.backbone,
                    "img_size": IMG_SIZE,
                    "classes": list(classes),
                    "data_csv": rel_to_root(data_csv),
                    "data_sha256": _sha256_file(data_csv),
                    "weights_path": rel_to_root(best_path),
                    "weights_sha256": _sha256_file(best_path),
                    "best_epoch": int(best_epoch),
                    "epochs_completed": int(completed_epochs),
                    "val_macro_f1": float(best_f1),
                    "calibration": cal_payload,
                    "config": dev_metrics.get("config"),
                    "history": dev_metrics.get("history", []),
                    "early_stopped": bool(dev_metrics.get("early_stopped", early_stopped)),
                    "epochs_without_improvement": int(
                        dev_metrics.get("epochs_without_improvement", epochs_no_improve)
                    ),
                },
            )
            log(f"[锁定] dev 锁文件已写入: {rel_to_root(artifacts_dir / 'dev_lock.json')}")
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
            classes=classes,
            scaler=scaler,
            training_complete=training_finished,
            backbone=args.backbone,
        )
        log(f"[温控停训] {exc}；已保存 {last_path}。重新运行同一命令将自动续训。")
        return 1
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
            classes=classes,
            scaler=scaler,
            training_complete=training_finished,
            backbone=args.backbone,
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

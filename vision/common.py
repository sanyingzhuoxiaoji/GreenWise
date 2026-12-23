"""Shared helpers for the GreenWise tomato vision module.

Everything (torch cache, temp files, matplotlib cache) stays inside the project.
Only Python standard library + numpy + Pillow + torch/torchvision are imported at
module load time; matplotlib is imported lazily by the plotting helpers in train.py.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / ".cache"
for _sub in ("torch", "tmp", "matplotlib", "huggingface"):
    (CACHE_DIR / _sub).mkdir(parents=True, exist_ok=True)
os.environ.setdefault("TORCH_HOME", str(CACHE_DIR / "torch"))
os.environ.setdefault("XDG_CACHE_HOME", str(CACHE_DIR))
os.environ.setdefault("MPLCONFIGDIR", str(CACHE_DIR / "matplotlib"))
os.environ.setdefault("HF_HOME", str(CACHE_DIR / "huggingface"))
try:
    tempfile.tempdir = str(CACHE_DIR / "tmp")
except Exception:  # pragma: no cover - never fatal
    pass

import numpy as np
from PIL import Image, ImageFile, ImageOps

ImageFile.LOAD_TRUNCATED_IMAGES = False
Image.MAX_IMAGE_PIXELS = 50_000_000

CLASSES = [
    "bacterial_spot",
    "early_blight",
    "late_blight",
    "leaf_mold",
    "septoria",
    "mites",
    "target_spot",
    "yellow_curl",
    "mosaic",
    "healthy",
]
CLASS_TO_IDX = {name: i for i, name in enumerate(CLASSES)}
LABELS_ZH = {
    "bacterial_spot": "细菌性斑点病",
    "early_blight": "早疫病",
    "late_blight": "晚疫病",
    "leaf_mold": "叶霉病",
    "septoria": "斑枯病",
    "mites": "红蜘蛛危害",
    "target_spot": "靶斑病",
    "yellow_curl": "黄化曲叶病毒病",
    "mosaic": "花叶病毒病",
    "healthy": "健康",
}

IMG_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
SEED = 42
TEMPERATURE_LIMIT_C = 90.0
TEMPERATURE_INTERVAL_S = 1.0

VISION_DIR = ROOT / "artifacts" / "vision"
def _resolve_images_dir() -> Path:
    raw = os.environ.get("GREENWISE_IMAGE_DIR", "").strip()
    if raw:
        path = Path(raw)
        return path if path.is_absolute() else (ROOT / path)
    return ROOT / "artifacts" / "images"

IMAGES_DIR = _resolve_images_dir()
PUBLISH_ARTIFACTS = (
    "best.pt",
    "label_map.json",
    "calibration.json",
    "metrics.json",
    "cases.json",
    "case_library.npz",
)
# Optional artifacts that newer manifests may publish alongside the legacy six.
OPTIONAL_PUBLISH_ARTIFACTS = ("ood_reference.npz",)
SUPPORTED_BACKBONES = ("resnet18", "efficientnet_b0")
DEFAULT_BACKBONE = "resnet18"
BACKBONE_FEATURE_DIMS = {"resnet18": 512, "efficientnet_b0": 1280}
def image_rel_path(name: str) -> str:
    """Path returned to the JS layer; it only uses the basename for /images/."""
    path = (IMAGES_DIR / name).resolve()
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)
BEST_PT = VISION_DIR / "best.pt"
LAST_PT = VISION_DIR / "last.pt"
METRICS_JSON = VISION_DIR / "metrics.json"
CALIBRATION_JSON = VISION_DIR / "calibration.json"
CASE_NPZ = VISION_DIR / "case_library.npz"
CASE_JSON = VISION_DIR / "cases.json"
OOD_NPZ = VISION_DIR / "ood_reference.npz"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
MAX_IMAGE_BYTES = 20 * 1024 * 1024
MIN_IMAGE_SIDE = 64
MAX_ASPECT_RATIO = 5.0
BLUR_LAPLACIAN_VAR_MIN = 0.0006
LEAF_COLOR_MIN_RATIO = 0.12
SAFE_IMAGE_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]+\.jpg$")

# Common aliases (PlantVillage folder names and casual variants) -> canonical codes.
_LABEL_ALIASES = {
    "bacterialspot": "bacterial_spot",
    "bacterial_spot": "bacterial_spot",
    "tomato_bacterial_spot": "bacterial_spot",
    "earlyblight": "early_blight",
    "early_blight": "early_blight",
    "tomato_early_blight": "early_blight",
    "lateblight": "late_blight",
    "late_blight": "late_blight",
    "tomato_late_blight": "late_blight",
    "leafmold": "leaf_mold",
    "leaf_mold": "leaf_mold",
    "tomato_leaf_mold": "leaf_mold",
    "septoria": "septoria",
    "septoria_leaf_spot": "septoria",
    "tomato_septoria_leaf_spot": "septoria",
    "mites": "mites",
    "spider_mites": "mites",
    "two_spotted_spider_mite": "mites",
    "tomato_spider_mites_two_spotted_spider_mite": "mites",
    "spider_mites_two_spotted_spider_mite": "mites",
    "yellow_leaf_curl": "yellow_curl",
    "yellow_leaf_curl_virus": "yellow_curl",
    "tomato_yellow_leaf_curl": "yellow_curl",
    "tomato_tomato_yellow_leaf_curl_virus": "yellow_curl",
    "tomato_tomato_mosaic_virus": "mosaic",
    "targetspot": "target_spot",
    "target_spot": "target_spot",
    "tomato_target_spot": "target_spot",
    "yellow_curl": "yellow_curl",
    "yellow_leaf_curl_virus": "yellow_curl",
    "tomato_yellow_leaf_curl_virus": "yellow_curl",
    "mosaic": "mosaic",
    "mosaic_virus": "mosaic",
    "tomato_mosaic_virus": "mosaic",
    "healthy": "healthy",
    "tomato_healthy": "healthy",
}


def log(msg: str) -> None:
    """Write a progress line to stderr (stdout is reserved for worker JSON)."""
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True, file=os.sys.stderr)


def normalize_label(raw: str, classes: list[str] | None = None) -> str:
    """Map a CSV label to a canonical class code.

    With ``classes=None`` this keeps the original ten-class tomato behaviour
    (including alias normalization). With an explicit ``classes`` list, any
    canonical code matches directly and the tomato aliases are only applied
    when their target code exists in ``classes``.
    """
    if not isinstance(raw, str):
        raise ValueError(f"无效标签: {raw!r}")
    class_list = CLASSES if classes is None else list(classes)
    class_to_idx = CLASS_TO_IDX if classes is None else {name: i for i, name in enumerate(class_list)}
    text = raw.strip()
    if text in class_to_idx:
        return text
    key = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    if key in class_to_idx:
        return key
    if classes is not None:
        key_map: dict[str, str] = {}
        for name in class_list:
            norm = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
            if norm and norm not in key_map:
                key_map[norm] = name
        if key in key_map:
            return key_map[key]
    if key in _LABEL_ALIASES and _LABEL_ALIASES[key] in class_to_idx:
        return _LABEL_ALIASES[key]
    # Strip a leading "tomato_" or trailing "_tomato" and retry.
    for prefix in ("tomato_",):
        if key.startswith(prefix) and key[len(prefix):] in class_to_idx:
            return key[len(prefix):]
    raise ValueError(f"未知标签 {raw!r}；应为 {', '.join(class_list)} 之一")


def load_classes_json(path: Path) -> tuple[list[str], dict[str, str]]:
    """Load dynamic class codes (and optional Chinese names) from a JSON file.

    Accepts either ``{"classes": [{"code": "...", "zh": "..."}]}`` or a plain
    ``["code1", ...]`` array. Returns ``(classes, labels_zh)`` where every code
    has an entry in ``labels_zh`` (falling back to LABELS_ZH or the code itself).
    """
    import json

    if not isinstance(path, Path):
        path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"找不到类别定义文件 {path}")
    with open(path, "r", encoding="utf-8-sig") as fh:
        data = json.load(fh)
    if isinstance(data, dict):
        raw_items = data.get("classes")
        if not isinstance(raw_items, list):
            raise ValueError(f"{path}: 缺少 classes 列表")
    elif isinstance(data, list):
        raw_items = data
    else:
        raise ValueError(f"{path}: 顶层必须是对象或数组")
    classes: list[str] = []
    labels_zh: dict[str, str] = {}
    seen: set[str] = set()
    for i, item in enumerate(raw_items):
        zh: str | None = None
        if isinstance(item, str):
            code = item.strip()
        elif isinstance(item, dict):
            raw_code = item.get("code")
            if not isinstance(raw_code, str):
                raise ValueError(f"{path}: 第 {i} 项缺少字符串 code")
            code = raw_code.strip()
            raw_zh = item.get("zh")
            if raw_zh is not None:
                if not isinstance(raw_zh, str):
                    raise ValueError(f"{path}: 第 {i} 项 zh 必须是字符串")
                zh = raw_zh.strip()
        else:
            raise ValueError(f"{path}: 第 {i} 项格式不支持（应为字符串或 {{code, zh}} 对象）")
        if not code:
            raise ValueError(f"{path}: 第 {i} 项 code 为空")
        if code in seen:
            raise ValueError(f"{path}: 重复的类别 code {code!r}")
        seen.add(code)
        classes.append(code)
        labels_zh[code] = zh if zh else LABELS_ZH.get(code, code)
    if not classes:
        raise ValueError(f"{path}: classes 不能为空")
    return classes, labels_zh


def rel_to_root(path: Path) -> str:
    """POSIX path relative to the GreenWise project root."""
    return path.resolve().relative_to(ROOT).as_posix()


def resolve_project_path(rel_path: str, must_exist: bool = True, resolve_symlinks: bool = True) -> Path:
    """Resolve a path relative to the project root, rejecting anything outside it."""
    if not isinstance(rel_path, str) or not rel_path.strip():
        raise ValueError("图片路径为空")
    text = rel_path.strip().replace("\\", "/")
    if "\x00" in text:
        raise ValueError("图片路径非法")
    if text.startswith("/") or text.startswith("//") or re.match(r"^[A-Za-z]:", text):
        raise ValueError("仅支持项目内的相对路径")
    if resolve_symlinks:
        candidate = (ROOT / text).resolve()
    else:
        candidate = Path(os.path.abspath(os.path.normpath(str(ROOT / text))))
    try:
        rel_parts = candidate.relative_to(ROOT).parts
    except ValueError as exc:
        raise ValueError("图片路径超出项目范围") from exc
    if rel_parts and rel_parts[0].lower() in {".local", ".git"}:
        raise ValueError("图片路径非法")
    if must_exist and not candidate.is_file():
        raise ValueError("图片文件不存在")
    return candidate


def load_image_rgb(path: Path, max_side: int | None = 1024) -> Image.Image:
    """Decode an image safely, apply EXIF orientation, and optionally downscale."""
    if not isinstance(path, Path):
        path = Path(path)
    if not path.is_file():
        raise ValueError("图片文件不存在")
    if path.suffix.lower() not in IMAGE_EXTS:
        raise ValueError("不支持的图片格式")
    size = path.stat().st_size
    if size <= 0:
        raise ValueError("图片文件为空")
    if size > MAX_IMAGE_BYTES:
        raise ValueError("图片文件过大（超过 20MB）")
    try:
        with Image.open(path) as probe:
            probe.verify()
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im)
            if im.width * im.height > 25_000_000:
                raise ValueError("图片分辨率过大")
            if getattr(im, "n_frames", 1) > 1:
                im.seek(0)
            rgb = im.convert("RGB")
            rgb.load()
            if max_side and max(rgb.size) > max_side:
                rgb.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
            return rgb.copy()
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("无法解码图片文件") from exc


# ---------------------------------------------------------------------------
# Model / transforms
# ---------------------------------------------------------------------------
def resolve_backbone(metrics: dict | None) -> str:
    """Return the validated training backbone from metrics.config.backbone."""
    if metrics is None:
        return DEFAULT_BACKBONE
    if not isinstance(metrics, dict):
        raise ValueError("模型元数据格式不正确")
    config = metrics.get("config")
    if config is None:
        return DEFAULT_BACKBONE
    if not isinstance(config, dict):
        raise ValueError("metrics.json 的 config 格式不正确")
    raw = config.get("backbone")
    if raw is None:
        return DEFAULT_BACKBONE
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"metrics.json 的 config.backbone 无效: {raw!r}")
    backbone = raw.strip().lower()
    if backbone not in BACKBONE_FEATURE_DIMS:
        raise ValueError(f"不支持的 backbone: {raw!r}")
    return backbone


def is_field_split_metrics(metrics: dict | None) -> bool:
    """Identify V3 models by the normalized basename of config.data_csv."""
    if not isinstance(metrics, dict):
        return False
    config = metrics.get("config")
    if not isinstance(config, dict):
        return False
    raw = config.get("data_csv")
    if not isinstance(raw, str) or not raw.strip():
        return False
    normalized = raw.strip().replace("\\", "/").rstrip("/")
    return normalized.rsplit("/", 1)[-1].lower() == "field_split.csv"


def backbone_feature_dim(backbone: str) -> int:
    key = str(backbone).strip().lower()
    if key not in BACKBONE_FEATURE_DIMS:
        raise ValueError(f"不支持的 backbone: {backbone}")
    return BACKBONE_FEATURE_DIMS[key]


def build_model(num_classes: int = len(CLASSES), pretrained: bool = False, backbone: str = "resnet18"):
    import torch.nn as nn
    from torchvision import models

    if backbone == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
        return model
    if backbone != "resnet18":
        raise ValueError(f"不支持的 backbone: {backbone}")
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


# ImageNet synsets that tomato-leaf photos are commonly mapped to. Used only as
# a fallback out-of-scope signal before the trained OOD reference bank exists.
IMAGENET_LEAF_COMPATIBLE = {
    "broccoli",
    "head cabbage",
    "cauliflower",
    "zucchini",
    "cucumber",
    "artichoke",
    "acorn",
    "fig",
    "jackfruit",
    "lemon",
    "coral fungus",
    "hen-of-the-woods",
    "mushroom",
    "daisy",
    "buckeye",
    "hip",
    "agaric",
    "gyromitra",
    "stinkhorn",
    "earthstar",
    "bolete",
    "ear",
    "corn",
    "bell pepper",
    "cardoon",
    "hay",
    "vine",
    "yellow lady's slipper",
    "cabbage butterfly",
    "leaf beetle",
    "walking stick",
    "green lizard",
    "green snake",
    "tree frog",
    "tailed frog",
    "african chameleon",
    "triceratops",
    "flatworm",
    "spider web",
    "sea anemone",
    "coral reef",
}


def build_imagenet_backbone(device=None, backbone: str = "resnet18"):
    """ImageNet-pretrained backbone (forward_features ignores the classifier head)."""
    from torchvision import models

    if backbone == "efficientnet_b0":
        model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
    elif backbone == "resnet18":
        model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    else:
        raise ValueError(f"不支持的 backbone: {backbone}")
    if device is not None:
        model.to(device)
    model.eval()
    return model


def imagenet_categories(backbone: str = DEFAULT_BACKBONE) -> list[str]:
    from torchvision import models

    if backbone == "efficientnet_b0":
        return list(models.EfficientNet_B0_Weights.IMAGENET1K_V1.meta["categories"])
    if backbone == "resnet18":
        return list(models.ResNet18_Weights.IMAGENET1K_V1.meta["categories"])
    raise ValueError(f"不支持的 backbone: {backbone}")


def train_transform():
    from torchvision import transforms

    return transforms.Compose(
        [
            transforms.RandomResizedCrop(IMG_SIZE, scale=(0.7, 1.0), ratio=(0.8, 1.25)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(15, fill=(124, 116, 104)),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def eval_transform():
    from torchvision import transforms

    return transforms.Compose(
        [
            transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(IMG_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def center_crop_rgb(image: Image.Image) -> Image.Image:
    """Same geometric preprocessing as eval_transform, kept as a PIL image."""
    from torchvision import transforms

    return transforms.Compose(
        [
            transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(IMG_SIZE),
        ]
    )(image)


def image_to_tensor(image: Image.Image):
    from torchvision import transforms

    return transforms.Compose([transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])(image)


def forward_features(model, x):
    """Penultimate embedding for ResNet18 or EfficientNet-B0."""
    import torch.nn.functional as F

    if hasattr(model, "features") and not hasattr(model, "layer4"):
        x = model.features(x)
        x = model.avgpool(x)
        return x.flatten(1)
    x = model.conv1(x)
    x = model.bn1(x)
    x = F.relu(x, inplace=False)
    x = model.maxpool(x)
    x = model.layer1(x)
    x = model.layer2(x)
    x = model.layer3(x)
    x = model.layer4(x)
    x = model.avgpool(x)
    return x.flatten(1)


def load_checkpoint(path: Path = BEST_PT, device=None):
    """Load a trained checkpoint and return (model, checkpoint dict)."""
    import torch

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(path, map_location=device, weights_only=False)
    classes = list(ckpt.get("classes", CLASSES))
    model = build_model(len(classes), pretrained=False, backbone=ckpt.get("architecture", "resnet18"))
    state = ckpt.get("state_dict", ckpt.get("model"))
    if state is None:
        raise ValueError("权重文件缺少 state_dict")
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model, ckpt


# ---------------------------------------------------------------------------
# Calibration / metrics (numpy only)
# ---------------------------------------------------------------------------
def softmax_np(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    logits = np.asarray(logits, dtype=np.float64)
    t = max(float(temperature), 1e-3)
    z = logits / t
    z = z - z.max(axis=1, keepdims=True)
    exp = np.exp(z)
    return exp / exp.sum(axis=1, keepdims=True)


def nll_np(probs: np.ndarray, labels: np.ndarray) -> float:
    p = np.clip(probs[np.arange(len(labels)), labels], 1e-12, 1.0)
    return float(-np.log(p).mean())


def expected_calibration_error(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == labels).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == 0:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf > lo) & (conf <= hi)
        if mask.any():
            ece += float(mask.mean()) * abs(float(correct[mask].mean()) - float(conf[mask].mean()))
    return float(ece)


def reliability_bins(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> list[dict]:
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == labels).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (conf >= lo) & (conf <= hi) if i == 0 else (conf > lo) & (conf <= hi)
        count = int(mask.sum())
        bins.append(
            {
                "low": float(lo),
                "high": float(hi),
                "count": count,
                "confidence": float(conf[mask].mean()) if count else None,
                "accuracy": float(correct[mask].mean()) if count else None,
            }
        )
    return bins


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """Pick a scalar temperature by grid search minimizing validation NLL."""
    logits = np.asarray(logits, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    best_t, best_nll = 1.0, nll_np(softmax_np(logits, 1.0), labels)
    for t in np.arange(0.30, 4.01, 0.02):
        value = nll_np(softmax_np(logits, float(t)), labels)
        if value < best_nll - 1e-9:
            best_t, best_nll = float(t), value
    # Fine search around the best grid point.
    center = best_t
    for t in np.arange(max(0.05, center - 0.03), min(6.0, center + 0.03) + 1e-9, 0.002):
        value = nll_np(softmax_np(logits, float(t)), labels)
        if value < best_nll - 1e-9:
            best_t, best_nll = float(t), value
    return round(best_t, 4)


def calibrate_threshold(probs: np.ndarray, labels: np.ndarray) -> dict:
    """Choose a confidence threshold on validation probabilities.

    We target a selective accuracy at least 2 points above overall validation
    accuracy (capped at 0.995) while keeping coverage >= 50%. If that cannot be
    reached, reject the least-confident 20% of validation cases.
    """
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = pred == labels
    val_acc = float(correct.mean()) if len(labels) else 0.0
    target = min(0.995, max(val_acc + 0.02, 0.90))
    min_coverage = 0.5
    chosen = None
    used_fallback = False
    for t in np.round(np.arange(0.50, 0.991, 0.005), 3):
        mask = conf >= t
        coverage = float(mask.mean())
        if coverage < min_coverage:
            break
        acc = float(correct[mask].mean()) if mask.any() else 0.0
        if acc >= target:
            chosen = (float(t), coverage, acc)
            break
    if chosen is None:
        used_fallback = True
        q = float(np.quantile(conf, 0.20)) if len(conf) else 0.6
        t = float(min(max(q, 0.05), 0.99))
        mask = conf >= t
        coverage = float(mask.mean())
        acc = float(correct[mask].mean()) if mask.any() else 0.0
        chosen = (round(t, 3), coverage, acc)
    return {
        "confidence_threshold": round(chosen[0], 3),
        "val_coverage": round(chosen[1], 4),
        "val_selective_accuracy": round(chosen[2], 4),
        "val_accuracy": round(val_acc, 4),
        "target_accuracy": round(target, 4),
        "fallback": used_fallback,
    }


def classification_metrics(y_true, y_pred, classes: list[str]) -> dict:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    k = len(classes)
    cm = np.zeros((k, k), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        if 0 <= int(t) < k and 0 <= int(p) < k:
            cm[int(t), int(p)] += 1
    total = int(cm.sum())
    per_class = {}
    f1s, supports = [], []
    for i, name in enumerate(classes):
        tp = float(cm[i, i])
        fp = float(cm[:, i].sum() - tp)
        fn = float(cm[i, :].sum() - tp)
        support = int(cm[i, :].sum())
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        per_class[name] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": support,
        }
        if support > 0:
            f1s.append(f1)
            supports.append(support)
    accuracy = float(np.trace(cm) / total) if total else 0.0
    macro_f1 = float(np.mean(f1s)) if f1s else 0.0
    weighted_f1 = float(np.average(f1s, weights=supports)) if supports else 0.0
    return {
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "n_samples": total,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


# ---------------------------------------------------------------------------
# Image quality + out-of-scope assessment
# ---------------------------------------------------------------------------
def assess_quality(image: Image.Image) -> dict:
    """Real image quality checks plus a leaf/out-of-scope heuristic."""
    rgb = image.convert("RGB")
    width, height = rgb.size
    issues: list[str] = []
    if width < MIN_IMAGE_SIDE or height < MIN_IMAGE_SIDE:
        issues.append(f"分辨率过低（{width}×{height}，至少需要 {MIN_IMAGE_SIDE}×{MIN_IMAGE_SIDE}）")
    ratio = max(width, height) / max(1, min(width, height))
    if ratio > MAX_ASPECT_RATIO:
        issues.append("画面比例异常，可能不是叶片照片")

    small = rgb.copy()
    small.thumbnail((512, 512), Image.Resampling.LANCZOS)
    arr = np.asarray(small, dtype=np.float32) / 255.0
    gray = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    brightness = float(gray.mean())
    contrast = float(gray.std())

    if brightness < 0.15:
        issues.append("图像过暗，请增加光照")
    elif brightness > 0.92:
        issues.append("图像过亮，请避免强光或反光")
    if contrast < 0.05:
        issues.append("图像对比度过低或近乎纯色")

    if gray.shape[0] >= 3 and gray.shape[1] >= 3:
        lap = (
            4.0 * gray[1:-1, 1:-1]
            - gray[:-2, 1:-1]
            - gray[2:, 1:-1]
            - gray[1:-1, :-2]
            - gray[1:-1, 2:]
        )
        blur_var = float(lap.var())
    else:
        blur_var = 0.0
    if blur_var < BLUR_LAPLACIAN_VAR_MIN:
        issues.append("图像模糊，请对焦叶片后重拍")

    hsv = np.asarray(small.convert("HSV"), dtype=np.float32)
    hue = hsv[..., 0] * (360.0 / 255.0)
    sat = hsv[..., 1] / 255.0
    val = hsv[..., 2] / 255.0
    leaf_mask = (hue >= 12.0) & (hue <= 170.0) & (sat >= 0.15) & (val >= 0.12)
    leaf_ratio = float(leaf_mask.mean())
    out_of_scope = leaf_ratio < LEAF_COLOR_MIN_RATIO
    if out_of_scope:
        issues.append("未检测到明显的植物叶片区域，可能超出叶片识别范围")

    passed = len(issues) == 0
    reason = "图像质量合格，可用于识别" if passed else "；".join(issues)
    return {
        "pass": passed,
        "reason": reason,
        "width": width,
        "height": height,
        "brightness": round(brightness, 4),
        "contrast": round(contrast, 4),
        "blur_laplacian_var": round(blur_var, 6),
        "leaf_color_ratio": round(leaf_ratio, 4),
        "out_of_scope": bool(out_of_scope),
    }


# ---------------------------------------------------------------------------
# Grad-CAM
# ---------------------------------------------------------------------------
class GradCAM:
    """Minimal Grad-CAM on ResNet.layer4 or EfficientNet.features[-1]."""

    def __init__(self, model):
        self.model = model
        self._activations = None
        self._gradients = None
        self.target_layer, self.target_name = self._resolve_target_layer(model)
        self._h1 = self.target_layer.register_forward_hook(self._forward_hook)
        self._h2 = self.target_layer.register_full_backward_hook(self._backward_hook)

    @staticmethod
    def _resolve_target_layer(model):
        layer4 = getattr(model, "layer4", None)
        if layer4 is not None:
            return layer4, "layer4"
        features = getattr(model, "features", None)
        if features is not None and len(features) > 0:
            return features[-1], "features[-1]"
        raise ValueError("模型缺少 Grad-CAM 目标层（需要 ResNet.layer4 或 EfficientNet.features[-1]）")

    def _forward_hook(self, module, inputs, output):
        self._activations = output

    def _backward_hook(self, module, grad_input, grad_output):
        self._gradients = grad_output[0]

    def close(self):
        self._h1.remove()
        self._h2.remove()

    def generate(self, tensor, class_idx: int | None = None):
        import torch
        import torch.nn.functional as F

        model = self.model
        was_training = model.training
        model.eval()
        model.zero_grad(set_to_none=True)
        self._activations = None
        self._gradients = None
        with torch.enable_grad():
            x = tensor.detach().clone().requires_grad_(True)
            logits = model(x)
            if class_idx is None:
                class_idx = int(logits.argmax(dim=1).item())
            score = logits[0, class_idx]
            score.backward()
        if self._activations is None or self._gradients is None:
            raise RuntimeError(f"Grad-CAM 未能获取 {self.target_name} 激活")
        act = self._activations[0].detach()
        grad = self._gradients[0].detach()
        weights = grad.mean(dim=(1, 2), keepdim=True)
        cam = torch.relu((weights * act).sum(dim=0))
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        cam = F.interpolate(
            cam[None, None], size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False
        )[0, 0]
        if was_training:
            model.train()
        return cam.detach().cpu().numpy().astype(np.float32), int(class_idx)


def _jet(values: np.ndarray) -> np.ndarray:
    v = np.clip(values, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * v - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * v - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * v - 1.0), 0.0, 1.0)
    return np.stack([r, g, b], axis=-1)


def overlay_cam(base_rgb: Image.Image, cam: np.ndarray, alpha: float = 0.5) -> Image.Image:
    """Blend a jet-colored Grad-CAM over the 224px model input."""
    base = np.asarray(base_rgb.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BICUBIC), dtype=np.float32) / 255.0
    cam = np.asarray(cam, dtype=np.float32)
    heat = _jet(cam)
    weight = (alpha * (0.25 + 0.75 * cam))[..., None]
    out = base * (1.0 - weight) + heat * weight
    return Image.fromarray(np.uint8(np.clip(out, 0.0, 1.0) * 255.0 + 0.5), mode="RGB")


# ---------------------------------------------------------------------------
# Artifact naming / atomic writes
# ---------------------------------------------------------------------------
def content_digest(data: bytes | str, length: int = 16) -> str:
    if isinstance(data, str):
        data = data.encode("utf-8")
    return hashlib.sha256(data).hexdigest()[:length]


def safe_image_name(prefix: str, digest: str) -> str:
    prefix = re.sub(r"[^A-Za-z0-9_-]", "", prefix) or "img"
    digest = re.sub(r"[^A-Za-z0-9]", "", digest)[:24] or content_digest(str(time.time_ns()))
    name = f"{prefix}_{digest}.jpg"
    if not SAFE_IMAGE_NAME_RE.match(name):
        raise ValueError("生成的可视化文件名不符合 ASCII 规范")
    return name


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def atomic_write_json(path: Path, obj) -> None:
    import json

    atomic_write_text(path, json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


def atomic_save_image(image: Image.Image, path: Path, quality: int = 90) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    image.convert("RGB").save(tmp, format="JPEG", quality=quality, optimize=True)
    os.replace(tmp, path)


def atomic_torch_save(obj, path: Path) -> None:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


_ARTIFACT_MANIFEST_CACHE: dict[tuple[str, int, int], str] = {}


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_artifact_manifest(artifacts_dir: Path, names: tuple[str, ...] | list[str]) -> Path:
    """Write manifest.json last so a half-updated artifact directory is not publishable."""
    files: dict[str, dict[str, object]] = {}
    for name in names:
        path = artifacts_dir / name
        if not path.is_file():
            raise FileNotFoundError(f"无法写入产物清单，缺少 {path}")
        stat = path.stat()
        files[name] = {"size": stat.st_size, "sha256": _file_sha256(path)}
    manifest = {
        "schema": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "files": files,
    }
    path = artifacts_dir / "manifest.json"
    atomic_write_json(path, manifest)
    return path


def verify_artifact_manifest(
    artifacts_dir: Path,
    required: bool = False,
    required_names: tuple[str, ...] | None = None,
) -> bool:
    """Verify artifact hashes when manifest.json exists.

    Legacy tomato artifacts have no manifest and remain readable. The multi-crop
    directory requires a manifest, and any manifest must cover all six publish
    artifacts so deleting a manifest entry cannot bypass validation. Newer
    manifests may additionally publish optional artifacts such as
    ``ood_reference.npz``; every entry listed in the manifest is verified.
    """
    manifest = artifacts_dir / "manifest.json"
    if not manifest.is_file():
        return not required
    names = PUBLISH_ARTIFACTS if required_names is None else tuple(required_names)
    try:
        payload = json.loads(manifest.read_text(encoding="utf-8-sig"))
        if not isinstance(payload, dict) or payload.get("schema") != 1:
            return False
        files = payload.get("files")
        if not isinstance(files, dict) or not files:
            return False
        if any(name not in files for name in names):
            return False
        base = artifacts_dir.resolve()
        for name, meta in files.items():
            if not isinstance(name, str) or not name or name in (".", "..") or "/" in name or "\\" in name:
                return False
            if not isinstance(meta, dict):
                return False
            path = (artifacts_dir / name).resolve()
            if path.parent != base or not path.is_file():
                return False
            stat = path.stat()
            if not isinstance(meta.get("size"), int) or stat.st_size != meta.get("size"):
                return False
            expected = meta.get("sha256")
            if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", expected):
                return False
            key = (str(path), stat.st_mtime_ns, stat.st_size)
            actual = _ARTIFACT_MANIFEST_CACHE.get(key)
            if actual is None:
                actual = _file_sha256(path)
                _ARTIFACT_MANIFEST_CACHE[key] = actual
            if actual != expected.lower():
                return False
        return True
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return False


def verify_manifest_entry(artifacts_dir: Path, name: str) -> bool | None:
    """Verify one manifest entry; returns None when no manifest lists that name."""
    manifest = artifacts_dir / "manifest.json"
    if not manifest.is_file():
        return None
    try:
        payload = json.loads(manifest.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return False
    if not isinstance(payload, dict) or payload.get("schema") != 1:
        return False
    files = payload.get("files")
    if not isinstance(files, dict):
        return False
    if name not in files:
        return None
    if not isinstance(name, str) or not name or name in (".", "..") or "/" in name or "\\" in name:
        return False
    meta = files[name]
    if not isinstance(meta, dict):
        return False
    base = artifacts_dir.resolve()
    path = (artifacts_dir / name).resolve()
    if path.parent != base or not path.is_file():
        return False
    stat = path.stat()
    if not isinstance(meta.get("size"), int) or stat.st_size != meta.get("size"):
        return False
    expected = meta.get("sha256")
    if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", expected):
        return False
    key = (str(path), stat.st_mtime_ns, stat.st_size)
    actual = _ARTIFACT_MANIFEST_CACHE.get(key)
    if actual is None:
        actual = _file_sha256(path)
        _ARTIFACT_MANIFEST_CACHE[key] = actual
    return actual == expected.lower()


def read_csv_rows(
    csv_path: Path,
    required: tuple[str, ...],
    label_col: str = "label",
    classes: list[str] | None = None,
) -> list[dict]:
    """Read a CSV with a header; returns normalized rows with path/label/split."""
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            raise ValueError(f"{csv_path} 缺少表头")
        fields = [f.strip() for f in reader.fieldnames]
        missing = [c for c in required if c not in fields]
        if missing:
            raise ValueError(f"{csv_path} 缺少列: {', '.join(missing)}")
        rows = []
        for lineno, raw in enumerate(reader, start=2):
            row = {str(k).strip(): (v.strip() if isinstance(v, str) else v) for k, v in raw.items() if k is not None}
            rel = (row.get("path") or "").strip()
            if not rel:
                continue
            try:
                label = normalize_label(row.get(label_col, ""), classes=classes)
            except ValueError as exc:
                raise ValueError(f"{csv_path} 第 {lineno} 行: {exc}") from exc
            item = {"path": rel.replace("\\", "/"), "label": label, "lineno": lineno}
            if "split" in row:
                item["split"] = (row.get("split") or "").strip().lower()
            rows.append(item)
    return rows

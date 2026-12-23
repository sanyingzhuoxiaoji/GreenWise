#!/usr/bin/env python3
"""GreenWise persistent vision worker.

Protocol: one JSON object per stdin line -> one JSON object per stdout line.
  {"op": "quality"|"diagnose"|"similar", "path": "<relative path inside project>"}
Response:
  {"ok": true, ...} or {"ok": false, "error": "..."}
All logs go to stderr; stdout carries only JSON responses.
"""
from __future__ import annotations

import json
import os
import sys
import traceback
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

REQUIRED_ARTIFACTS = (
    "best.pt",
    "label_map.json",
    "calibration.json",
    "metrics.json",
    "cases.json",
    "case_library.npz",
)


def _requires_manifest(path: Path) -> bool:
    if path.name == "vision_multi":
        return True
    try:
        payload = json.loads((path / "label_map.json").read_text(encoding="utf-8-sig"))
        return any(
            isinstance(item, dict) and isinstance(item.get("code"), str) and "__" in item["code"]
            for item in payload.get("classes", [])
        )
    except (OSError, ValueError, TypeError):
        return False


def _artifacts_complete(path: Path) -> bool:
    if not all((path / name).is_file() for name in REQUIRED_ARTIFACTS):
        return False
    return verify_artifact_manifest(path, required=_requires_manifest(path))

warnings.filterwarnings("ignore")

from vision.common import (  # noqa: E402
    CLASSES,
    IMAGES_DIR,
    IMAGENET_LEAF_COMPATIBLE,
    LABELS_ZH,
    image_rel_path,
    GradCAM,
    assess_quality,
    atomic_save_image,
    build_imagenet_backbone,
    center_crop_rgb,
    imagenet_categories,
    content_digest,
    forward_features,
    image_to_tensor,
    load_checkpoint,
    load_image_rgb,
    log,
    overlay_cam,
    rel_to_root,
    resolve_project_path,
    safe_image_name,
    softmax_np,
    verify_artifact_manifest,
)

import numpy as np  # noqa: E402
import torch  # noqa: E402


_PROTOCOL_OUT = None


def _configure_stdio() -> None:
    global _PROTOCOL_OUT
    for stream, kwargs in (
        (sys.stdin, {"encoding": "utf-8", "errors": "replace"}),
        (sys.stdout, {"encoding": "utf-8", "errors": "replace", "newline": "\n"}),
        (sys.stderr, {"encoding": "utf-8", "errors": "replace"}),
    ):
        try:
            stream.reconfigure(**kwargs)
        except Exception:
            pass
    # Keep fd 1 (JSON protocol) private to this worker. Redirect Python-level
    # stdout and fd 1 to stderr so torchvision weight-download messages, tqdm,
    # or library prints can never corrupt the line-delimited JSON stream.
    try:
        protocol_fd = os.dup(sys.stdout.fileno())
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        _PROTOCOL_OUT = os.fdopen(
            protocol_fd,
            "w",
            encoding="utf-8",
            errors="replace",
            newline="\n",
            buffering=1,
        )
        sys.stdout = sys.stderr
    except Exception:
        _PROTOCOL_OUT = sys.stdout


def _resolve_artifacts_dir() -> Path:
    """Active model artifact directory.

    ``GREENWISE_VISION_DIR`` wins when set (vision.js passes it); otherwise use
    the multi-crop model when present, falling back to the original tomato model.
    """
    raw = os.environ.get("GREENWISE_VISION_DIR", "").strip()
    if raw:
        path = Path(raw)
        return path if path.is_absolute() else (ROOT / path)
    multi = ROOT / "artifacts" / "vision_multi"
    if _artifacts_complete(multi):
        return multi
    return ROOT / "artifacts" / "vision"


class VisionEngine:
    def __init__(self):
        self.device = self._pick_device()
        self.artifacts_dir = _resolve_artifacts_dir()
        self.best_pt = self.artifacts_dir / "best.pt"
        self.case_npz = self.artifacts_dir / "case_library.npz"
        self.ood_npz = self.artifacts_dir / "ood_reference.npz"
        self.label_map_path = self.artifacts_dir / "label_map.json"
        self.model = None
        self.gradcam: GradCAM | None = None
        self.classes = list(CLASSES)
        self.labels_zh = dict(LABELS_ZH)
        self.temperature = 1.0
        self.threshold = 0.6
        self._model_mtime: int | None = None
        self._label_mtime: int | None = None
        self._calibration_mtime: int | None = None
        self.case_emb: np.ndarray | None = None
        self.case_paths: list[str] = []
        self.case_labels: list[str] = []
        self._cases_mtime: int | None = None
        self.ood_model = None
        self.ood_ref: np.ndarray | None = None
        self.ood_threshold = 0.75
        self._ood_mtime: int | None = None
        self.imagenet_cats: list[str] | None = None

    @staticmethod
    def _pick_device():
        choice = os.environ.get("GREENWISE_VISION_DEVICE", "").strip().lower()
        if choice == "cpu":
            return torch.device("cpu")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")

    # -- lazy artifact loading (allows worker to start before training finishes) --
    def _ensure_model(self) -> None:
        if not _artifacts_complete(self.artifacts_dir):
            raise RuntimeError("视觉模型产物不完整（训练可能仍在收尾），请等待训练完成或切换完整模型")
        if not self.best_pt.is_file():
            raise RuntimeError("视觉模型尚未就绪，请先完成训练")
        mtime = self.best_pt.stat().st_mtime_ns
        label_mtime = self.label_map_path.stat().st_mtime_ns
        calibration_path = self.artifacts_dir / "calibration.json"
        calibration_mtime = calibration_path.stat().st_mtime_ns
        if (
            self.model is not None
            and self._model_mtime == mtime
            and self._label_mtime == label_mtime
            and self._calibration_mtime == calibration_mtime
        ):
            return
        try:
            model, ckpt = load_checkpoint(self.best_pt, self.device)
        except Exception as exc:
            log(f"加载权重失败 {self.best_pt.name}: {exc}")
            raise RuntimeError("视觉模型权重无法加载，请重新训练") from exc
        if self.gradcam is not None:
            self.gradcam.close()
        self.classes = list(ckpt.get("classes", CLASSES))
        try:
            label_map = json.loads(self.label_map_path.read_text(encoding="utf-8-sig"))
            label_codes = [
                str(entry["code"])
                for entry in label_map.get("classes", [])
                if isinstance(entry, dict) and isinstance(entry.get("code"), str)
            ]
            if label_codes != self.classes:
                raise ValueError("label_map.json 类别顺序与权重不一致")
        except Exception as exc:
            log(f"读取 label_map.json 失败: {exc}")
            raise RuntimeError("视觉模型标签映射与权重不一致，请重新生成产物") from exc
        labels_zh = dict(LABELS_ZH)
        for entry in label_map.get("classes", []):
            if isinstance(entry, dict) and isinstance(entry.get("code"), str):
                labels_zh[entry["code"]] = str(entry.get("zh") or entry["code"])
        self.labels_zh = {code: labels_zh.get(code, code) for code in self.classes}
        try:
            calibration = json.loads(calibration_path.read_text(encoding="utf-8-sig"))
        except Exception as exc:
            log(f"读取 calibration.json 失败: {exc}")
            raise RuntimeError("视觉模型校准文件无法读取，请重新生成产物") from exc
        self.temperature = float(calibration.get("temperature", ckpt.get("temperature", 1.0)) or 1.0)
        self.threshold = float(calibration.get("confidence_threshold", ckpt.get("confidence_threshold", 0.6)) or 0.6)
        self.model = model
        self.gradcam = GradCAM(model)
        self._model_mtime = mtime
        self._label_mtime = label_mtime
        self._calibration_mtime = calibration_mtime
        log(
            f"已加载视觉模型: {len(self.classes)} 类, 目录={self.artifacts_dir.name}, "
            f"T={self.temperature}, threshold={self.threshold}, device={self.device}"
        )

    def _ensure_cases(self) -> None:
        if not self.case_npz.is_file():
            raise RuntimeError("病例库尚未生成，请先完成训练")
        mtime = self.case_npz.stat().st_mtime_ns
        if self.case_emb is not None and self._cases_mtime == mtime:
            return
        try:
            with np.load(self.case_npz, allow_pickle=False) as data:
                emb = np.asarray(data["embeddings"], dtype=np.float32)
                paths = [str(p) for p in data["paths"]]
                labels = [str(x) for x in data["labels"]]
        except Exception as exc:
            log(f"加载病例库失败: {exc}")
            raise RuntimeError("病例库文件无法读取，请重新生成") from exc
        if emb.ndim != 2 or emb.shape[0] != len(paths) or len(paths) != len(labels):
            raise RuntimeError("病例库文件格式不正确，请重新生成")
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.case_emb = emb / norms
        self.case_paths = paths
        self.case_labels = labels
        self._cases_mtime = mtime
        log(f"已加载病例库: {len(paths)} 例")

    def _ensure_ood(self) -> bool:
        """Load the ImageNet leaf reference bank when available."""
        if not self.ood_npz.is_file():
            return False
        mtime = self.ood_npz.stat().st_mtime_ns
        if self.ood_ref is not None and self._ood_mtime == mtime:
            return True
        try:
            with np.load(self.ood_npz, allow_pickle=False) as data:
                emb = np.asarray(data["embeddings"], dtype=np.float32)
                threshold = float(data["threshold"][0]) if "threshold" in data.files else 0.75
        except Exception as exc:
            log(f"加载范围外参考库失败: {exc}")
            return False
        if emb.ndim != 2 or emb.shape[0] == 0:
            return False
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        if self.ood_model is None:
            try:
                self.ood_model = build_imagenet_backbone(self.device)
            except Exception as exc:
                log(f"加载 ImageNet 范围外检测模型失败: {exc}")
                raise RuntimeError(
                    "ImageNet 预训练权重不可用，无法完成范围外检测；"
                    "请联网首次运行以下载权重，或预先准备 TORCH_HOME 缓存后重试。"
                ) from exc
        self.ood_ref = emb / norms
        self.ood_threshold = threshold
        self._ood_mtime = mtime
        log(f"已加载范围外参考库: {len(emb)} 张, threshold={threshold}")
        return True

    def _ood_similarity(self, image) -> float | None:
        if not self._ensure_ood():
            return None
        try:
            cropped = center_crop_rgb(image)
            tensor = image_to_tensor(cropped).unsqueeze(0).to(self.device)
            with torch.inference_mode():
                feat = forward_features(self.ood_model, tensor)
                feat = torch.nn.functional.normalize(feat.float(), dim=1)
            query = feat.float().cpu().numpy()[0]
            return float((self.ood_ref @ query).max())
        except Exception as exc:
            log(f"范围外检测失败，回退到基础质量检查: {exc}")
            return None

    def _imagenet_plant_like(self, image) -> bool | None:
        """Fallback before the OOD reference bank exists: ImageNet plant prior."""
        try:
            if self.ood_model is None:
                self.ood_model = build_imagenet_backbone(self.device)
            if self.imagenet_cats is None:
                self.imagenet_cats = imagenet_categories()
            cropped = center_crop_rgb(image)
            tensor = image_to_tensor(cropped).unsqueeze(0).to(self.device)
            with torch.inference_mode():
                probs = torch.softmax(self.ood_model(tensor)[0].float(), dim=0).cpu().numpy()
            top5 = np.argsort(-probs)[:5]
            top1 = self.imagenet_cats[int(top5[0])].lower()
            mass = float(sum(probs[int(i)] for i in top5 if self.imagenet_cats[int(i)].lower() in IMAGENET_LEAF_COMPATIBLE))
            info = {"imagenet_top1": top1, "imagenet_plant_mass": round(mass, 4)}
            log(f"范围外回退检测: {info}")
            return top1 in IMAGENET_LEAF_COMPATIBLE or mass >= 0.05
        except Exception as exc:
            log(f"ImageNet 范围外回退检测失败: {exc}")
            raise RuntimeError(
                "ImageNet 预训练权重不可用，无法完成范围外检测；"
                "请联网首次运行以下载权重，或预先准备 TORCH_HOME 缓存后重试。"
            ) from exc

    def _assess(self, image) -> dict:
        info = assess_quality(image)
        sim = self._ood_similarity(image)
        ood_reason = None
        if sim is not None:
            info["ood_similarity"] = round(sim, 4)
            if sim < self.ood_threshold:
                ood_reason = "图像内容与训练叶片差异较大，可能超出识别范围"
        elif not info["out_of_scope"]:
            plant_like = self._imagenet_plant_like(image)
            if plant_like is False:
                ood_reason = "图像内容不是植物叶片，超出识别范围"
        if ood_reason:
            info["out_of_scope"] = True
            info["pass"] = False
            if info["reason"] == "图像质量合格，可用于识别":
                info["reason"] = ood_reason
            elif ood_reason not in info["reason"]:
                info["reason"] = info["reason"] + "；" + ood_reason
        return info

    # -- operations --
    def op_quality(self, rel_path: str) -> dict:
        path = resolve_project_path(rel_path)
        image = load_image_rgb(path, max_side=1024)
        info = self._assess(image)
        return {"ok": True, **info}

    def op_diagnose(self, rel_path: str, crop: str | None = None) -> dict:
        path = resolve_project_path(rel_path)
        image = load_image_rgb(path, max_side=1024)
        quality = self._assess(image)
        if not quality["pass"]:
            raise ValueError(f"照片质检未通过：{quality['reason']}。请重新拍摄清晰的植物叶片照片")
        self._ensure_model()

        cropped = center_crop_rgb(image)
        tensor = image_to_tensor(cropped).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            logits = self.model(tensor).float().cpu().numpy()[0]
        global_probs = softmax_np(logits[None, :], self.temperature)[0]
        valid_idx = list(range(len(self.classes)))
        conditional_probs = global_probs
        crop_info = None
        if crop:
            prefix = str(crop).strip().lower().replace(" ", "_").replace("-", "_")
            keep = [i for i, code in enumerate(self.classes) if code.lower().split("__", 1)[0] == prefix]
            if not keep and prefix == "tomato" and all("__" not in code for code in self.classes):
                keep = list(range(len(self.classes)))
            if not keep:
                raise ValueError(f"未知作物: {crop}")
            valid_idx = keep
            conditional_probs = softmax_np(logits[keep][None, :], self.temperature)[0]
            crop_info = {
                "code": prefix,
                "class_count": len(keep),
                "warning": "该作物在训练集中只有 1 个类别，条件概率恒为 100%，请以全局置信度为准"
                if len(keep) == 1
                else None,
            }
        cond_map = {idx: float(conditional_probs[pos]) for pos, idx in enumerate(valid_idx)}
        order = sorted(valid_idx, key=lambda i: -float(global_probs[i]))
        top_idx = int(order[0])
        confidence = float(global_probs[top_idx])
        conditional_confidence = cond_map[top_idx]
        label = self.classes[top_idx] if top_idx < len(self.classes) else str(top_idx)

        def item_for(idx: int) -> dict:
            entry = {
                "label": self.classes[idx] if idx < len(self.classes) else str(idx),
                "label_zh": self.labels_zh.get(self.classes[idx], self.classes[idx]) if idx < len(self.classes) else str(idx),
                "confidence": round(float(global_probs[idx]), 4),
            }
            if crop:
                entry["conditional_confidence"] = round(cond_map[idx], 4)
            return entry

        top3 = [item_for(int(i)) for i in order[:3]]
        distribution = [item_for(int(i)) for i in order]
        uncertain = bool(confidence < self.threshold or not quality["pass"] or (crop_info and crop_info["warning"]))

        try:
            cam, _ = self.gradcam.generate(tensor, top_idx)
            overlay = overlay_cam(cropped, cam)
        except Exception as exc:
            log(f"Grad-CAM 生成失败: {exc}")
            raise RuntimeError("热力图生成失败，请重试") from exc
        stat = path.stat()
        digest = content_digest(f"{rel_to_root(path)}|{stat.st_mtime_ns}|{stat.st_size}|{self._model_mtime}|{top_idx}")
        name = safe_image_name("diag", digest)
        atomic_save_image(overlay, IMAGES_DIR / name, quality=90)
        return {
            "ok": True,
            "label": label,
            "label_zh": self.labels_zh.get(label, label),
            "confidence": round(confidence, 4),
            "conditional_confidence": round(conditional_confidence, 4),
            "uncertain": uncertain,
            "top3": top3,
            "distribution": distribution,
            "crop": crop_info,
            "heatmap": image_rel_path(name),
            "threshold": round(self.threshold, 3),
            "quality": {"pass": quality["pass"], "reason": quality["reason"]},
        }

    def op_similar(self, rel_path: str, k: int = 5) -> dict:
        path = resolve_project_path(rel_path)
        image = load_image_rgb(path, max_side=1024)
        self._ensure_model()
        self._ensure_cases()

        cropped = center_crop_rgb(image)
        tensor = image_to_tensor(cropped).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            feat = forward_features(self.model, tensor)
            feat = torch.nn.functional.normalize(feat, dim=1)
        query = feat.float().cpu().numpy()[0]
        sims = self.case_emb @ query
        order = np.argsort(-sims)

        matches: list[dict] = []
        for raw_idx in order:
            if len(matches) >= k:
                break
            idx = int(raw_idx)
            case_path = self.case_paths[idx]
            name = safe_image_name("case", content_digest(case_path))
            dest = IMAGES_DIR / name
            if not dest.is_file():
                try:
                    src = resolve_project_path(case_path)
                    case_img = load_image_rgb(src, max_side=1024)
                except Exception as exc:
                    log(f"跳过缺失病例图片 {case_path}: {exc}")
                    continue
                atomic_save_image(case_img, dest, quality=88)
            score = float(np.clip(sims[idx], 0.0, 1.0))
            matches.append(
                {
                    "label": self.case_labels[idx],
                    "score": round(score, 4),
                    "image": image_rel_path(name),
                }
            )
        if not matches:
            raise RuntimeError("病例库中没有可用的病例图片")
        return {"ok": True, "matches": matches}


def handle_request(engine: VisionEngine, line: str) -> dict:
    try:
        req = json.loads(line)
    except Exception:
        return {"ok": False, "error": "请求不是合法的 JSON"}
    if not isinstance(req, dict):
        return {"ok": False, "error": "请求必须是 JSON 对象"}
    op = req.get("op")
    rel_path = req.get("path")
    if op not in ("quality", "diagnose", "similar"):
        return {"ok": False, "error": "不支持的 op"}
    if not isinstance(rel_path, str) or not rel_path.strip():
        return {"ok": False, "error": "缺少图片路径"}
    crop = req.get("crop")
    if crop is not None and (not isinstance(crop, str) or not crop.strip()):
        return {"ok": False, "error": "crop 必须是非空字符串"}
    try:
        if op == "quality":
            return engine.op_quality(rel_path)
        if op == "diagnose":
            return engine.op_diagnose(rel_path, crop)
        return engine.op_similar(rel_path)
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}
    except RuntimeError as exc:
        return {"ok": False, "error": str(exc)}
    except Exception as exc:
        log(f"处理 {op} 失败: {exc}\n{traceback.format_exc()}")
        return {"ok": False, "error": "视觉分析内部错误"}


def main() -> int:
    _configure_stdio()
    try:
        torch.set_grad_enabled(True)
    except Exception:
        pass
    engine = VisionEngine()
    log(f"vision worker 已启动 (pid={os.getpid()}, device={engine.device})")
    out = _PROTOCOL_OUT or sys.stdout
    for line in sys.stdin:
        if not line.strip():
            continue
        response = handle_request(engine, line)
        out.write(json.dumps(response, ensure_ascii=False) + "\n")
        out.flush()
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(0)

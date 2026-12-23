#!/usr/bin/env python3
"""M0: evaluate the frozen PlantVillage tomato ResNet18 on the V3 tomato test subset.

Only the six tomato classes present in both V2 and V3 are evaluated. Predictions
are reported both in the V2 10-class space and after restricting to those six
classes. The V2 weights are read-only; outputs go under artifacts/experiments/.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from vision.common import (  # noqa: E402
    IMG_SIZE,
    classification_metrics,
    eval_transform,
    load_image_rgb,
    load_checkpoint,
    resolve_project_path,
    softmax_np,
)

V3_TO_V2 = {
    "tomato__bacterial_leaf_spot": "bacterial_spot",
    "tomato__early_blight": "early_blight",
    "tomato__healthy": "healthy",
    "tomato__late_blight": "late_blight",
    "tomato__leaf_mold": "leaf_mold",
    "tomato__septoria_leaf_spot": "septoria",
}


def _path(value: str) -> Path:
    p = Path(value)
    return p if p.is_absolute() else ROOT / p


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="M0: V2 tomato model on V3 tomato test subset")
    ap.add_argument("--field-split", default="data/field_split.csv")
    ap.add_argument("--v2-artifacts", default="artifacts/vision")
    ap.add_argument("--out", default="artifacts/experiments/M0_old_resnet18")
    ap.add_argument("--m1-predictions", default="artifacts/experiments/M1_resnet18_final/test_predictions.csv")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args(argv)

    split_path = _path(args.field_split)
    v2_dir = _path(args.v2_artifacts)
    out_dir = _path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    with split_path.open("r", encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            if row.get("split") != "test":
                continue
            code = row.get("label", "")
            if code in V3_TO_V2:
                rows.append((row["path"], code, V3_TO_V2[code]))
    if not rows:
        raise SystemExit("V3 test 中没有可与 V2 对齐的番茄类别")

    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda" and not torch.cuda.is_available():
        device = torch.device("cpu")
    model, ckpt = load_checkpoint(v2_dir / "best.pt", device=device)
    v2_classes = list(ckpt.get("classes", []))
    if not v2_classes:
        label_map = json.loads((v2_dir / "label_map.json").read_text(encoding="utf-8-sig"))
        v2_classes = [item["code"] for item in label_map.get("classes", [])]
    v2_index = {name: i for i, name in enumerate(v2_classes)}
    six_v3 = [code for code in V3_TO_V2 if V3_TO_V2[code] in v2_index]
    six_v2 = [V3_TO_V2[code] for code in six_v3]
    six_v2_indices = [v2_index[name] for name in six_v2]
    six_v3_to_idx = {code: i for i, code in enumerate(six_v3)}
    transform = eval_transform()

    preds_v2: list[int] = []
    preds_six: list[int] = []
    true_six: list[int] = []
    records = []
    with torch.inference_mode():
        for start in range(0, len(rows), args.batch_size):
            batch = rows[start:start + args.batch_size]
            tensors = []
            for rel_path, _, _ in batch:
                image = load_image_rgb(resolve_project_path(rel_path), max_side=1024)
                tensors.append(transform(image))
            x = torch.stack(tensors).to(device)
            logits = model(x).float().cpu().numpy()
            probs = softmax_np(logits, 1.0)
            for (rel_path, v3_label, v2_label), prob in zip(batch, probs):
                pred = int(prob.argmax())
                restricted = int(np.argmax(prob[six_v2_indices]))
                preds_v2.append(pred)
                preds_six.append(restricted)
                true_six.append(six_v3_to_idx[v3_label])
                records.append(
                    {
                        "path": rel_path,
                        "true_label": v3_label,
                        "true_label_v2": v2_label,
                        "pred_label_v2": v2_classes[pred],
                        "pred_label_restricted_v2": six_v2[restricted],
                        "pred_label_restricted_v3": six_v3[restricted],
                        "confidence": round(float(prob[pred]), 4),
                        "confidence_restricted": round(float(prob[six_v2_indices[restricted]]), 4),
                        "correct_full": pred == v2_index[v2_label],
                        "correct_restricted": restricted == six_v3_to_idx[v3_label],
                    }
                )

    metrics_full = classification_metrics(
        [v2_index[v2] for _, _, v2 in rows], preds_v2, v2_classes
    )
    metrics_six = classification_metrics(true_six, preds_six, six_v3)
    m1_comparison = None
    m1_path = _path(args.m1_predictions)
    if m1_path.is_file():
        wanted = {path for path, _, _ in rows}
        with m1_path.open("r", encoding="utf-8-sig", newline="") as fh:
            m1_rows = [row for row in csv.DictReader(fh) if row.get("path") in wanted and row.get("true_label") in six_v3_to_idx]
        if m1_rows:
            tp = {code: 0 for code in six_v3}
            fp = {code: 0 for code in six_v3}
            fn = {code: 0 for code in six_v3}
            correct = 0
            for row in m1_rows:
                true = row["true_label"]
                pred = row["pred_label"]
                if pred == true:
                    correct += 1
                    tp[true] += 1
                else:
                    fn[true] += 1
                    if pred in six_v3:
                        fp[pred] += 1
            per = {}
            for code in six_v3:
                precision = tp[code] / (tp[code] + fp[code]) if tp[code] + fp[code] else 0.0
                recall = tp[code] / (tp[code] + fn[code]) if tp[code] + fn[code] else 0.0
                f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
                per[code] = {"precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4)}
            m1_comparison = {
                "n_samples": len(m1_rows),
                "accuracy": round(correct / len(m1_rows), 4),
                "macro_f1": round(sum(v["f1"] for v in per.values()) / len(per), 4),
                "per_class": per,
                "note": "M1 26-class predictions on the same V3 tomato test subset; predictions outside the six tomato classes count as errors",
            }
    payload = {
        "experiment": "M0",
        "description": "Frozen V2 PlantVillage tomato ResNet18 evaluated on V3 PlantWild tomato test subset",
        "n_samples": len(rows),
        "classes_v2_full": v2_classes,
        "classes_v3_subset": six_v3,
        "metrics_v2_full_space": metrics_full,
        "metrics_v3_six_class_restricted": metrics_six,
        "m1_same_subset": m1_comparison,
        "config": {
            "weights": str((v2_dir / "best.pt").relative_to(ROOT)).replace("\\", "/"),
            "img_size": IMG_SIZE,
            "batch_size": args.batch_size,
            "device": str(device),
            "split": str(split_path.relative_to(ROOT)).replace("\\", "/"),
            "no_training": True,
        },
    }
    (out_dir / "metrics.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (out_dir / "predictions.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print(json.dumps({"n": len(rows), "v2_full": metrics_full, "six_class": metrics_six}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

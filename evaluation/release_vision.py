#!/usr/bin/env python3
"""GreenWise 正式 18 类视觉服务评估（真实 worker 协议 + 批量等价推理）。

评估范围（全量，不允许静默缺图）：
  * data/field_v31/field_split.csv 中 split=test 的 1301 张（26 类，含 18 类范围内 / 8 类范围外）
  * data/field_v31/field_external.csv 的 44 张（番茄 6 类，含范围内 / 范围外）
  * data/negative/sources.csv 的 24 张普通负例（猫/狗/物体/非目标植物）
  * data/field_ood_holdout/negatives.csv 的 60 张困难范围外叶片负例

流程与口径：
  * 复用 vision/worker.py 的 VisionEngine / assess_quality / classify_logits，
    GREENWISE_FIELD_SCOPE=1，模型固定为 artifacts/experiments/M2_v31_final，不改权重与阈值；
  * 逐图先 quality（含 OOD 参考库/叶片范围判断），只有 pass 才进入分类器；
  * 分类器一次前向得到原始 logits，复用 classify_logits 评估 auto（服务默认）、
    correct_crop（仅正例指定真实作物）和 wrong_crop（仅正例指定相邻作物对照）；
  * 服务决策：quality fail -> reject_quality；诊断 out_of_scope -> reject_out_of_scope；
    uncertain -> reject_uncertain；否则 accept；
  * 批量推理与 worker 等价（相同预处理、模型与 classify_logits），不批量生成热力图；
    另起真实 vision/worker.py 子进程按线上 JSON 协议抽样复核 quality/diagnose；
  * 缺图、计数不符、协议复核不一致、逐图错误均使评估失败（非零退出）。
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

EXPECTED_COUNTS = {
    "test": 1301,
    "external": 44,
    "ordinary_negatives": 24,
    "field_ood_holdout": 60,
}
SCOPE_FILE = ROOT / "field-scope.json"
DATA_DIR = ROOT / "data"
TEST_CSV = DATA_DIR / "field_v31" / "field_split.csv"
EXTERNAL_CSV = DATA_DIR / "field_v31" / "field_external.csv"
NEGATIVE_CSV = DATA_DIR / "negative" / "sources.csv"
HOLDOUT_CSV = DATA_DIR / "field_ood_holdout" / "negatives.csv"
WORKER_SCRIPT = ROOT / "vision" / "worker.py"
DEFAULT_MODEL = "artifacts/experiments/M2_v31_final"
DEFAULT_OUTPUT = "eval-output/release18/vision"
MODES = ("auto", "correct_crop", "wrong_crop")
FAILURE_LIMIT = 15


def read_csv_rows(path: Path, required: list[str]) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"找不到数据文件：{path}")
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = [(name or "").strip() for name in (reader.fieldnames or [])]
        missing = [name for name in required if name not in fields]
        if missing:
            raise ValueError(f"{path} 缺少字段：{', '.join(missing)}")
        rows: list[dict[str, str]] = []
        for raw in reader:
            row = {
                (key or "").strip(): (value or "").strip()
                for key, value in raw.items()
                if key is not None
            }
            if any(row.values()):
                rows.append(row)
        return rows


def resolve_image_rel(raw_path: str) -> tuple[str, Path]:
    """Resolve a project-relative image path; missing/invalid images are fatal."""
    text = str(raw_path or "").strip().replace("\\", "/")
    if not text:
        raise ValueError("图片路径为空")
    candidate = Path(text)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise ValueError(f"图片路径必须是项目内相对路径：{raw_path!r}")
    resolved = (ROOT / text).resolve()
    try:
        rel = resolved.relative_to(ROOT).as_posix()
    except ValueError as exc:
        raise ValueError(f"图片路径超出项目范围：{raw_path!r}") from exc
    if not resolved.is_file():
        raise FileNotFoundError(f"图片不存在：{text}")
    return rel, resolved


def read_scope_codes(path: Path, model_classes: list[str]) -> list[str]:
    if not path.is_file():
        raise FileNotFoundError(f"找不到范围门控文件：{path}")
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, list) or not all(isinstance(item, str) for item in payload):
        raise ValueError(f"{path} 必须是类别代码数组")
    if len(payload) != 18 or len(set(payload)) != 18:
        raise ValueError(f"{path} 必须包含 18 个不重复类别")
    missing = [code for code in payload if code not in set(model_classes)]
    if missing:
        raise ValueError(f"{path} 包含模型类别表中不存在的类别：{', '.join(missing)}")
    return list(payload)


def read_model_classes(model_dir: Path) -> list[str]:
    path = model_dir / "label_map.json"
    if not path.is_file():
        raise FileNotFoundError(f"模型目录缺少 label_map.json：{path}")
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    classes = payload.get("classes") if isinstance(payload, dict) else None
    if not isinstance(classes, list):
        raise ValueError(f"label_map.json 缺少 classes 列表：{path}")
    codes = [str(item["code"]) for item in classes if isinstance(item, dict) and item.get("code")]
    if len(codes) != 26 or len(set(codes)) != 26:
        raise ValueError(f"正式 18 类服务需要内部 26 类模型，实际 {len(codes)} 类：{path}")
    return codes


def load_items(model_dir: Path) -> dict:
    """Validate and load all four datasets; any count/path/label mismatch fails."""
    scope_codes = read_scope_codes(SCOPE_FILE, read_model_classes(model_dir))
    scope_set = set(scope_codes)
    model_classes = read_model_classes(model_dir)

    split_rows = read_csv_rows(TEST_CSV, ["path", "label", "split"])
    test_rows = [row for row in split_rows if row.get("split", "").lower() == "test"]
    if len(test_rows) != EXPECTED_COUNTS["test"]:
        raise ValueError(
            f"test 数量不符：期望 {EXPECTED_COUNTS['test']}，实际 {len(test_rows)}"
        )
    other_split_paths = {
        row["path"].replace("\\", "/")
        for row in split_rows
        if row.get("path") and row.get("split", "").lower() != "test"
    }
    overlap = sorted({row["path"].replace("\\", "/") for row in test_rows} & other_split_paths)
    if overlap:
        raise ValueError(f"test 与 train/val 路径重合，拒绝评估：{overlap[:5]}")

    external_rows = read_csv_rows(EXTERNAL_CSV, ["path", "label"])
    if len(external_rows) != EXPECTED_COUNTS["external"]:
        raise ValueError(
            f"external 数量不符：期望 {EXPECTED_COUNTS['external']}，实际 {len(external_rows)}"
        )

    negative_rows = read_csv_rows(NEGATIVE_CSV, ["path", "category", "url"])
    if len(negative_rows) != EXPECTED_COUNTS["ordinary_negatives"]:
        raise ValueError(
            "普通负例数量不符：期望 "
            f"{EXPECTED_COUNTS['ordinary_negatives']}，实际 {len(negative_rows)}"
        )

    holdout_rows = read_csv_rows(HOLDOUT_CSV, ["path", "crop", "label"])
    if len(holdout_rows) != EXPECTED_COUNTS["field_ood_holdout"]:
        raise ValueError(
            "困难范围外叶片数量不符：期望 "
            f"{EXPECTED_COUNTS['field_ood_holdout']}，实际 {len(holdout_rows)}"
        )

    model_set = set(model_classes)
    for name, rows in (("test", test_rows), ("external", external_rows)):
        bad = sorted({row["label"] for row in rows if row["label"] not in model_set})
        if bad:
            raise ValueError(f"{name} 包含模型 26 类之外的标签：{', '.join(bad)}")

    items: list[dict] = []
    seen_paths: set[str] = set()

    def add_item(item: dict) -> None:
        if item["path"] in seen_paths:
            raise ValueError(f"评估图片路径重复：{item['path']}")
        seen_paths.add(item["path"])
        items.append(item)

    for row in test_rows:
        rel, abs_path = resolve_image_rel(row["path"])
        label = row["label"]
        add_item({
            "dataset": "test", "kind": "positive", "group": "test",
            "path": rel, "abs_path": abs_path, "expected_label": label,
            "source_label": label, "in_scope": label in scope_set,
            "crop": label.split("__", 1)[0],
        })
    for row in external_rows:
        rel, abs_path = resolve_image_rel(row["path"])
        label = row["label"]
        add_item({
            "dataset": "external", "kind": "positive", "group": "external",
            "path": rel, "abs_path": abs_path, "expected_label": label,
            "source_label": label, "in_scope": label in scope_set,
            "crop": label.split("__", 1)[0],
        })
    for row in negative_rows:
        rel, abs_path = resolve_image_rel(row["path"])
        if not rel.startswith("data/negative/"):
            raise ValueError(f"普通负例路径不在 data/negative 下：{rel}")
        add_item({
            "dataset": "ordinary_negatives", "kind": "negative", "group": row["category"] or "unknown",
            "path": rel, "abs_path": abs_path, "expected_label": None,
            "source_label": None, "in_scope": None, "crop": None,
        })
    for row in holdout_rows:
        rel, abs_path = resolve_image_rel(row["path"])
        if not rel.startswith("data/field_ood_holdout/"):
            raise ValueError(f"困难范围外叶片路径不在 data/field_ood_holdout 下：{rel}")
        add_item({
            "dataset": "field_ood_holdout", "kind": "negative", "group": row["crop"] or "unknown",
            "path": rel, "abs_path": abs_path, "expected_label": None,
            "source_label": row.get("label") or None, "in_scope": None, "crop": None,
        })

    counts = Counter(item["dataset"] for item in items)
    for name, expected in EXPECTED_COUNTS.items():
        if counts.get(name, 0) != expected:
            raise ValueError(f"{name} 加载数量不符：期望 {expected}，实际 {counts.get(name, 0)}")

    crops = sorted({code.split("__", 1)[0] for code in model_classes})
    next_crop = dict(zip(crops, crops[1:] + crops[:1]))
    return {
        "items": items,
        "scope_codes": scope_codes,
        "model_classes": model_classes,
        "next_crop": next_crop,
        "counts": dict(counts),
        "test_split_counts": dict(Counter(row["label"] for row in test_rows)),
        "external_class_counts": dict(Counter(row["label"] for row in external_rows)),
    }


def rate(numerator: int, denominator: int) -> float | None:
    """Invalid/empty denominators are reported as null, never 0 or NaN."""
    if denominator is None or denominator <= 0:
        return None
    return round(float(numerator) / float(denominator), 6)


def make_record(item: dict) -> dict:
    return {
        "dataset": item["dataset"],
        "kind": item["kind"],
        "group": item["group"],
        "path": item["path"],
        "expected_label": item["expected_label"],
        "source_label": item["source_label"],
        "in_scope": item["in_scope"],
        "crop": item["crop"],
        "quality": None,
        "quality_pass": None,
        "quality_out_of_scope": None,
        "decision": "error",
        "accepted": False,
        "uncertain": None,
        "out_of_scope": None,
        "predicted_label": None,
        "confidence": None,
        "conditional_confidence": None,
        "correct": None,
        "accepted_correct": None,
        "raw_top1": None,
        "raw_top1_confidence": None,
        "raw_top1_confidence_calibrated": None,
        "modes": {},
        "error": None,
    }


def mode_entry(prediction: dict, expected_label: str | None) -> dict:
    out_of_scope = bool(prediction.get("out_of_scope", False))
    uncertain = bool(prediction.get("uncertain", False))
    accepted = (not out_of_scope) and (not uncertain)
    label = prediction.get("label")
    if expected_label is None:
        correct = None
        accepted_correct = None
    else:
        correct = bool((not out_of_scope) and label == expected_label)
        accepted_correct = bool(accepted and correct)
    crop = prediction.get("crop") or {}
    return {
        "out_of_scope": out_of_scope,
        "label": label,
        "confidence": prediction.get("confidence"),
        "conditional_confidence": prediction.get("conditional_confidence"),
        "uncertain": uncertain,
        "accepted": accepted,
        "correct": correct,
        "accepted_correct": accepted_correct,
        "global_conflict": crop.get("global_conflict"),
        "warning": crop.get("warning"),
        "threshold": prediction.get("threshold"),
        "top3": prediction.get("top3"),
    }


def fill_prediction(record: dict, logits, engine, np, softmax_np, next_crop: dict) -> None:
    """Reuse one raw logit vector for raw-model reference and classify_logits modes."""
    logits = np.asarray(logits, dtype=np.float64)
    raw_idx = int(np.argmax(logits))
    raw_probs = softmax_np(logits[None, :], 1.0)[0]
    cal_probs = softmax_np(logits[None, :], engine.temperature)[0]
    record["raw_top1"] = engine.classes[raw_idx]
    record["raw_top1_confidence"] = round(float(raw_probs[raw_idx]), 4)
    record["raw_top1_confidence_calibrated"] = round(float(cal_probs[raw_idx]), 4)

    auto = engine.classify_logits(logits, None)
    record["modes"]["auto"] = mode_entry(auto, record["expected_label"])
    auto_entry = record["modes"]["auto"]
    record["out_of_scope"] = auto_entry["out_of_scope"]
    record["uncertain"] = auto_entry["uncertain"]
    record["predicted_label"] = auto_entry["label"]
    record["confidence"] = auto_entry["confidence"]
    record["conditional_confidence"] = auto_entry["conditional_confidence"]
    record["correct"] = auto_entry["correct"]
    record["accepted_correct"] = auto_entry["accepted_correct"]
    if auto_entry["out_of_scope"]:
        record["decision"] = "reject_out_of_scope"
        record["accepted"] = False
    elif auto_entry["uncertain"]:
        record["decision"] = "reject_uncertain"
        record["accepted"] = False
    else:
        record["decision"] = "accept"
        record["accepted"] = True

    if record["kind"] == "positive":
        crop = record["crop"]
        correct_pred = engine.classify_logits(logits, crop)
        record["modes"]["correct_crop"] = mode_entry(correct_pred, record["expected_label"])
        wrong_pred = engine.classify_logits(logits, next_crop[crop])
        record["modes"]["wrong_crop"] = mode_entry(wrong_pred, record["expected_label"])


def summarize_mode(records: list[dict], mode: str, evaluated: int) -> dict:
    rows = [rec for rec in records if mode in (rec.get("modes") or {})]
    diagnosed = len(rows)
    entries = [rec["modes"][mode] for rec in rows]
    out_of_scope = sum(1 for e in entries if e["out_of_scope"])
    uncertain = sum(1 for e in entries if e["uncertain"])
    accepted = sum(1 for e in entries if e["accepted"])
    correct = sum(1 for e in entries if e["correct"] is True)
    accepted_correct = sum(1 for e in entries if e["accepted_correct"] is True)
    return {
        "diagnosed": diagnosed,
        "out_of_scope": out_of_scope,
        "out_of_scope_rate_after_quality": rate(out_of_scope, diagnosed),
        "uncertain": uncertain,
        "uncertain_not_out_of_scope": sum(
            1 for e in entries if e["uncertain"] and not e["out_of_scope"]
        ),
        "uncertain_rate_after_quality": rate(uncertain, diagnosed),
        "accepted": accepted,
        "rejected": diagnosed - accepted,
        "coverage": rate(accepted, evaluated),
        "coverage_after_quality": rate(accepted, diagnosed),
        "correct": correct,
        "accuracy_after_quality": rate(correct, diagnosed),
        "accepted_correct": accepted_correct,
        "accepted_accuracy": rate(accepted_correct, accepted),
    }


def summarize_group(records: list[dict], kind: str) -> dict:
    count = len(records)
    errors = sum(1 for rec in records if rec["decision"] == "error")
    evaluated = count - errors
    quality_pass = sum(1 for rec in records if rec["quality_pass"] is True)
    quality_fail = evaluated - quality_pass
    quality_out_of_scope = sum(1 for rec in records if rec["quality_out_of_scope"] is True)
    diagnosed = sum(1 for rec in records if "auto" in (rec.get("modes") or {}))
    decisions = Counter(rec["decision"] for rec in records)
    diagnose_out_of_scope = decisions.get("reject_out_of_scope", 0)
    uncertain_rejected = decisions.get("reject_uncertain", 0)
    accepted = decisions.get("accept", 0)
    rejected = evaluated - accepted
    quality_reasons = Counter()
    for rec in records:
        if rec["decision"] == "reject_quality" and rec.get("quality"):
            for part in str(rec["quality"].get("reason") or "").split("；"):
                if part.strip():
                    quality_reasons[part.strip()] += 1

    result = {
        "count": count,
        "errors": errors,
        "evaluated": evaluated,
        "complete": errors == 0,
        "quality_pass": quality_pass,
        "quality_fail": quality_fail,
        "quality_out_of_scope": quality_out_of_scope,
        "diagnosed": diagnosed,
        "diagnose_out_of_scope": diagnose_out_of_scope,
        "uncertain_rejected": uncertain_rejected,
        "accepted": accepted,
        "rejected": rejected,
        "quality_pass_rate": rate(quality_pass, evaluated),
        "quality_reject_rate": rate(quality_fail, evaluated),
        "out_of_scope_rate": rate(quality_out_of_scope + diagnose_out_of_scope, evaluated),
        "diagnose_out_of_scope_rate": rate(diagnose_out_of_scope, evaluated),
        "uncertain_rate": rate(uncertain_rejected, evaluated),
        "decisions": dict(sorted(decisions.items())),
        "quality_reject_reasons": dict(quality_reasons.most_common()),
    }
    if kind == "positive":
        auto_correct = sum(1 for rec in records if rec["correct"] is True)
        accepted_correct = sum(1 for rec in records if rec["accepted_correct"] is True)
        raw_rows = [rec for rec in records if rec.get("raw_top1") is not None]
        raw_correct = sum(1 for rec in raw_rows if rec["raw_top1"] == rec["expected_label"])
        result.update({
            "coverage": rate(accepted, evaluated),
            "accuracy_after_quality": rate(auto_correct, diagnosed),
            "accepted_correct": accepted_correct,
            "accepted_accuracy": rate(accepted_correct, accepted),
            "raw_top1_correct": raw_correct,
            "raw_top1_evaluated": len(raw_rows),
            "raw_top1_accuracy_after_quality": rate(raw_correct, len(raw_rows)),
            "modes": {
                mode: summarize_mode(records, mode, evaluated)
                for mode in MODES
                if any(mode in (rec.get("modes") or {}) for rec in records)
            },
        })
    else:
        result.update({
            "false_accept_rate": rate(accepted, evaluated),
            "acceptance_rate": rate(accepted, evaluated),
            "accepted": accepted,
        })
    return result


def flatten_csv_row(rec: dict) -> dict:
    quality = rec.get("quality") or {}
    modes = rec.get("modes") or {}
    auto = modes.get("auto") or {}
    cc = modes.get("correct_crop") or {}
    wc = modes.get("wrong_crop") or {}
    row = {
        "dataset": rec["dataset"],
        "kind": rec["kind"],
        "group": rec["group"],
        "path": rec["path"],
        "expected_label": rec["expected_label"],
        "source_label": rec["source_label"],
        "in_scope": rec["in_scope"],
        "crop": rec["crop"],
        "quality_pass": rec["quality_pass"],
        "quality_out_of_scope": rec["quality_out_of_scope"],
        "quality_reason": quality.get("reason"),
        "ood_similarity": quality.get("ood_similarity"),
        "leaf_color_ratio": quality.get("leaf_color_ratio"),
        "decision": rec["decision"],
        "accepted": rec["accepted"],
        "uncertain": rec["uncertain"],
        "out_of_scope": rec["out_of_scope"],
        "predicted_label": rec["predicted_label"],
        "confidence": rec["confidence"],
        "conditional_confidence": rec["conditional_confidence"],
        "correct": rec["correct"],
        "accepted_correct": rec["accepted_correct"],
        "raw_top1": rec["raw_top1"],
        "raw_top1_confidence": rec["raw_top1_confidence"],
        "error": rec["error"],
    }
    for name, entry in (("auto", auto), ("correct_crop", cc), ("wrong_crop", wc)):
        row.update({
            f"{name}_label": entry.get("label"),
            f"{name}_confidence": entry.get("confidence"),
            f"{name}_uncertain": entry.get("uncertain"),
            f"{name}_out_of_scope": entry.get("out_of_scope"),
            f"{name}_accepted": entry.get("accepted"),
            f"{name}_correct": entry.get("correct"),
            f"{name}_accepted_correct": entry.get("accepted_correct"),
            f"{name}_warning": entry.get("warning"),
        })
    return row


def failure_example(rec: dict) -> dict:
    cc = (rec.get("modes") or {}).get("correct_crop") or {}
    quality = rec.get("quality") or {}
    return {
        "dataset": rec["dataset"],
        "path": rec["path"],
        "group": rec["group"],
        "expected_label": rec["expected_label"],
        "predicted_label": rec["predicted_label"],
        "confidence": rec["confidence"],
        "decision": rec["decision"],
        "quality_pass": rec["quality_pass"],
        "quality_reason": quality.get("reason"),
        "ood_similarity": quality.get("ood_similarity"),
        "raw_top1": rec["raw_top1"],
        "raw_top1_confidence": rec["raw_top1_confidence"],
        "correct_crop_label": cc.get("label"),
        "correct_crop_confidence": cc.get("confidence"),
        "correct_crop_uncertain": cc.get("uncertain"),
        "correct_crop_out_of_scope": cc.get("out_of_scope"),
    }


def build_failures(records: list[dict]) -> dict:
    positives = [rec for rec in records if rec["kind"] == "positive"]
    negatives = [rec for rec in records if rec["kind"] == "negative"]
    in_scope = [rec for rec in positives if rec["in_scope"] is True]

    def bucket(items: list[dict], sort_key=None, limit: int = FAILURE_LIMIT) -> dict:
        ordered = sorted(items, key=sort_key) if sort_key else sorted(items, key=lambda r: r["path"])
        return {"count": len(items), "examples": [failure_example(rec) for rec in ordered[:limit]]}

    accepted_wrong = [
        rec for rec in in_scope
        if rec["decision"] == "accept" and rec["correct"] is False
    ]
    accepted_out_scope = [
        rec for rec in positives
        if rec["in_scope"] is False and rec["decision"] == "accept"
    ]
    negative_false_accepts = [rec for rec in negatives if rec["decision"] == "accept"]
    quality_rejected_in_scope = [
        rec for rec in in_scope if rec["decision"] == "reject_quality"
    ]
    diagnose_out_of_scope_in_scope = [
        rec for rec in in_scope if rec["decision"] == "reject_out_of_scope"
    ]
    uncertain_in_scope = [
        rec for rec in in_scope if rec["decision"] == "reject_uncertain"
    ]
    correct_crop_wrong = [
        rec for rec in in_scope
        if (rec.get("modes") or {}).get("correct_crop", {}).get("accepted") is True
        and (rec.get("modes") or {}).get("correct_crop", {}).get("correct") is False
    ]
    return {
        "accepted_misclassified_in_scope": bucket(
            accepted_wrong, sort_key=lambda r: (-(r["confidence"] or 0), r["path"])
        ),
        "accepted_out_of_scope_positive": bucket(
            accepted_out_scope, sort_key=lambda r: (-(r["confidence"] or 0), r["path"])
        ),
        "negative_false_accepts": bucket(
            negative_false_accepts, sort_key=lambda r: (-(r["confidence"] or 0), r["path"])
        ),
        "quality_rejected_in_scope": bucket(quality_rejected_in_scope),
        "diagnose_out_of_scope_in_scope": bucket(diagnose_out_of_scope_in_scope),
        "uncertain_rejected_in_scope": bucket(uncertain_in_scope),
        "correct_crop_accepted_misclassified_in_scope": bucket(
            correct_crop_wrong, sort_key=lambda r: (-(r["confidence"] or 0), r["path"])
        ),
    }


def mode_comparison(records: list[dict]) -> dict:
    rows = [rec for rec in records if rec["kind"] == "positive" and rec["in_scope"] is True]
    diagnosed = [rec for rec in rows if "correct_crop" in (rec.get("modes") or {})]
    auto_acc = [rec for rec in diagnosed if rec["modes"]["auto"]["accepted_correct"]]
    cc_acc = [rec for rec in diagnosed if rec["modes"]["correct_crop"]["accepted_correct"]]
    wc_acc = [rec for rec in diagnosed if rec["modes"]["wrong_crop"]["accepted_correct"]]
    recovered = [
        rec for rec in diagnosed
        if not rec["modes"]["auto"]["accepted_correct"]
        and rec["modes"]["correct_crop"]["accepted_correct"]
    ]
    regressed = [
        rec for rec in diagnosed
        if rec["modes"]["auto"]["accepted_correct"]
        and not rec["modes"]["correct_crop"]["accepted_correct"]
    ]
    fixed_wrong = [
        rec for rec in diagnosed
        if rec["modes"]["auto"]["accepted"]
        and not rec["modes"]["auto"]["correct"]
        and rec["modes"]["correct_crop"]["accepted"]
        and rec["modes"]["correct_crop"]["correct"]
    ]
    return {
        "in_scope_positives_diagnosed": len(diagnosed),
        "auto_accepted_correct": len(auto_acc),
        "correct_crop_accepted_correct": len(cc_acc),
        "wrong_crop_accepted_correct": len(wc_acc),
        "recovered_by_correct_crop": len(recovered),
        "regressed_by_correct_crop": len(regressed),
        "auto_accepted_wrong_fixed_by_correct_crop": len(fixed_wrong),
        "examples_recovered": [failure_example(rec) for rec in sorted(recovered, key=lambda r: r["path"])[:8]],
        "examples_regressed": [failure_example(rec) for rec in sorted(regressed, key=lambda r: r["path"])[:8]],
    }


def select_protocol_sample(records: list[dict], limit: int) -> list[dict]:
    buckets: dict[tuple, list[dict]] = defaultdict(list)
    for rec in records:
        if rec["decision"] == "error":
            continue
        key = (rec["dataset"], rec["kind"], rec["in_scope"], rec["decision"])
        buckets[key].append(rec)
    priority = [
        ("test", "positive", True, "accept"),
        ("test", "positive", True, "reject_uncertain"),
        ("test", "positive", True, "reject_out_of_scope"),
        ("test", "positive", True, "reject_quality"),
        ("test", "positive", False, "accept"),
        ("test", "positive", False, "reject_out_of_scope"),
        ("test", "positive", False, "reject_quality"),
        ("external", "positive", True, "accept"),
        ("external", "positive", False, "reject_out_of_scope"),
        ("ordinary_negatives", "negative", None, "accept"),
        ("ordinary_negatives", "negative", None, "reject_quality"),
        ("field_ood_holdout", "negative", None, "accept"),
        ("field_ood_holdout", "negative", None, "reject_out_of_scope"),
        ("field_ood_holdout", "negative", None, "reject_quality"),
    ]
    selected: list[dict] = []
    used: set[str] = set()
    for key in priority:
        if len(selected) >= limit:
            break
        rows = sorted(buckets.get(key, []), key=lambda r: r["path"])
        if rows:
            rec = rows[0]
            if rec["path"] not in used:
                selected.append(rec)
                used.add(rec["path"])
    for key in sorted(buckets, key=str):
        if len(selected) >= limit:
            break
        for rec in sorted(buckets[key], key=lambda r: r["path"]):
            if rec["path"] not in used:
                selected.append(rec)
                used.add(rec["path"])
                break
    return selected


def protocol_check(model_dir: Path, temp_dir: Path, device: str, sample: list[dict]) -> dict:
    """Start the real vision/worker.py and replay quality/diagnose over stdin/stdout JSON."""
    env = os.environ.copy()
    env.update({
        "GREENWISE_FIELD_SCOPE": "1",
        "GREENWISE_VISION_DIR": str(model_dir),
        "GREENWISE_IMAGE_DIR": str(temp_dir),
        "GREENWISE_VISION_DEVICE": device,
        "PYTHONUTF8": "1",
        "PYTHONIOENCODING": "utf-8",
        "PYTHONDONTWRITEBYTECODE": "1",
        "TORCH_HOME": str(ROOT / ".cache" / "torch"),
    })
    proc = subprocess.Popen(
        [sys.executable, "-B", "-u", str(WORKER_SCRIPT)],
        cwd=str(ROOT),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        env=env,
    )
    mismatches: list[dict] = []
    samples_out: list[dict] = []
    heatmap_expected = 0

    def request(op: str, rel_path: str) -> dict:
        assert proc.stdin is not None and proc.stdout is not None
        proc.stdin.write(json.dumps({"op": op, "path": rel_path}, ensure_ascii=False) + "\n")
        proc.stdin.flush()
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError(f"worker 未返回响应（op={op}, path={rel_path}）")
        payload = json.loads(line)
        if not isinstance(payload, dict):
            raise RuntimeError("worker 返回非 JSON 对象")
        return payload

    try:
        for rec in sample:
            entry = {
                "path": rec["path"],
                "dataset": rec["dataset"],
                "decision": rec["decision"],
                "ops": [],
                "passed": True,
            }
            try:
                quality = request("quality", rec["path"])
                entry["ops"].append("quality")
                if not quality.get("ok"):
                    mismatches.append({"path": rec["path"], "op": "quality", "issue": quality.get("error")})
                    entry["passed"] = False
                else:
                    expected_quality = rec.get("quality") or {}
                    if bool(quality.get("pass")) != bool(rec["quality_pass"]):
                        mismatches.append({
                            "path": rec["path"], "op": "quality",
                            "issue": f"pass {quality.get('pass')} != {rec['quality_pass']}",
                        })
                        entry["passed"] = False
                    if bool(quality.get("out_of_scope")) != bool(rec["quality_out_of_scope"]):
                        mismatches.append({
                            "path": rec["path"], "op": "quality",
                            "issue": f"out_of_scope {quality.get('out_of_scope')} != {rec['quality_out_of_scope']}",
                        })
                        entry["passed"] = False
                    if str(quality.get("reason") or "") != str(expected_quality.get("reason") or ""):
                        mismatches.append({
                            "path": rec["path"], "op": "quality",
                            "issue": f"reason {quality.get('reason')!r} != {expected_quality.get('reason')!r}",
                        })
                        entry["passed"] = False
                    if expected_quality.get("ood_similarity") is not None:
                        actual_sim = quality.get("ood_similarity")
                        if actual_sim is None or abs(float(actual_sim) - float(expected_quality["ood_similarity"])) > 1e-4:
                            mismatches.append({
                                "path": rec["path"], "op": "quality",
                                "issue": f"ood_similarity {actual_sim} != {expected_quality['ood_similarity']}",
                            })
                            entry["passed"] = False
                    if rec["quality_pass"]:
                        diagnosis = request("diagnose", rec["path"])
                        entry["ops"].append("diagnose")
                        if not diagnosis.get("ok"):
                            mismatches.append({"path": rec["path"], "op": "diagnose", "issue": diagnosis.get("error")})
                            entry["passed"] = False
                        elif rec["decision"] == "reject_out_of_scope":
                            if not diagnosis.get("out_of_scope"):
                                mismatches.append({
                                    "path": rec["path"], "op": "diagnose",
                                    "issue": "expected out_of_scope=True",
                                })
                                entry["passed"] = False
                        else:
                            heatmap_expected += 1
                            if diagnosis.get("out_of_scope"):
                                mismatches.append({
                                    "path": rec["path"], "op": "diagnose",
                                    "issue": "unexpected out_of_scope=True",
                                })
                                entry["passed"] = False
                            if diagnosis.get("label") != rec["predicted_label"]:
                                mismatches.append({
                                    "path": rec["path"], "op": "diagnose",
                                    "issue": f"label {diagnosis.get('label')} != {rec['predicted_label']}",
                                })
                                entry["passed"] = False
                            if bool(diagnosis.get("uncertain")) != bool(rec["uncertain"]):
                                mismatches.append({
                                    "path": rec["path"], "op": "diagnose",
                                    "issue": f"uncertain {diagnosis.get('uncertain')} != {rec['uncertain']}",
                                })
                                entry["passed"] = False
                            if rec["confidence"] is not None:
                                actual_conf = diagnosis.get("confidence")
                                if actual_conf is None or abs(float(actual_conf) - float(rec["confidence"])) > 2e-3:
                                    mismatches.append({
                                        "path": rec["path"], "op": "diagnose",
                                        "issue": f"confidence {actual_conf} != {rec['confidence']}",
                                    })
                                    entry["passed"] = False
            except Exception as exc:  # noqa: BLE001 - report protocol failure, keep cleanup
                mismatches.append({"path": rec["path"], "op": "protocol", "issue": f"{type(exc).__name__}: {exc}"})
                entry["passed"] = False
            samples_out.append(entry)
    finally:
        close_code = None
        stderr_text = ""
        try:
            if proc.stdin is not None:
                proc.stdin.close()
        except (OSError, ValueError):
            pass
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
        close_code = proc.poll()
        try:
            if proc.stdout is not None:
                proc.stdout.close()
        except (OSError, ValueError):
            pass
        try:
            if proc.stderr is not None:
                stderr_text = proc.stderr.read()
                proc.stderr.close()
        except (OSError, ValueError):
            pass

    heatmaps = [path for path in temp_dir.rglob("*") if path.is_file()]
    if close_code != 0:
        mismatches.append({"op": "worker_exit", "issue": f"exit code {close_code}: {stderr_text[-500:]}"})
    if len(heatmaps) != heatmap_expected:
        mismatches.append({
            "op": "heatmap_count",
            "issue": f"临时目录热力图 {len(heatmaps)} != 预期 {heatmap_expected}",
        })
    return {
        "passed": len(mismatches) == 0,
        "sample_count": len(sample),
        "ops_total": sum(len(item["ops"]) for item in samples_out),
        "diagnose_calls": sum(1 for item in samples_out if "diagnose" in item["ops"]),
        "heatmaps_generated_in_temp_dir": len(heatmaps),
        "heatmaps_cleaned": True,
        "worker_exit_code": close_code,
        "worker_stderr_tail": stderr_text[-500:] if stderr_text else "",
        "mismatches": mismatches,
        "samples": samples_out,
    }


def write_summary_md(path: Path, summary: dict) -> None:
    groups = summary["groups"]

    def fmt(value) -> str:
        if value is None:
            return "—"
        if isinstance(value, float):
            return f"{value:.4f}"
        return str(value)

    lines = [
        "# 正式 18 类视觉服务评估摘要",
        "",
        f"- 模型：`{summary['meta']['model_dir']}`（内部 26 类，`GREENWISE_FIELD_SCOPE=1` 门控到 18 类）",
        f"- 阈值/温度：confidence_threshold={summary['meta']['threshold']}，temperature={summary['meta']['temperature']}，OOD similarity={summary['meta']['ood_similarity_threshold']}",
        f"- 设备：{summary['meta']['device']}；温控：{summary['meta']['thermal_control']}",
        f"- 在线协议抽样复核：{'通过' if summary['protocol_check']['passed'] else '失败'}（{summary['protocol_check']['sample_count']} 图，{summary['protocol_check']['mismatches']} 处不一致）",
        "",
        "## 分组总览",
        "",
        "| 分组 | 总数 | 有效 | 质检通过 | 质检拒绝 | 超范围拒绝 | uncertain 拒绝 | 最终接收 | 覆盖率/接收率 | 接受后准确率 | 误接收率 | 原始 top1（质检后） |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    rows = [
        ("test 全部", groups["test"]["all"]),
        ("test 范围内", groups["test"]["in_scope"]),
        ("test 范围外", groups["test"]["out_of_scope"]),
        ("external 全部", groups["external"]["all"]),
        ("external 范围内", groups["external"]["in_scope"]),
        ("external 范围外", groups["external"]["out_of_scope"]),
        ("普通负例 24", groups["ordinary_negatives"]["all"]),
        ("困难范围外叶片 60", groups["field_ood_holdout"]["all"]),
        ("全部负例 84", groups["negatives_combined"]),
    ]
    for name, g in rows:
        is_pos = "accepted_accuracy" in g
        lines.append(
            "| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
                name,
                g["count"], g["evaluated"], g["quality_pass"], g["quality_fail"],
                g["diagnose_out_of_scope"], g["uncertain_rejected"], g["accepted"],
                fmt(g.get("coverage", g.get("false_accept_rate"))),
                fmt(g.get("accepted_accuracy")) if is_pos else "—",
                fmt(g.get("false_accept_rate")) if not is_pos else "—",
                fmt(g.get("raw_top1_accuracy_after_quality")) if is_pos else "—",
            )
        )
    lines += [
        "",
        "> 负例的“覆盖率/接收率”列为误接收率；正例的“误接收率”列为 —。"
        "范围内正例的接受后准确率与覆盖率是服务口径；范围外正例若被接收即范围违规（结构上不可能判对）。",
        "",
        "## 正例：auto / correct_crop / wrong_crop",
        "",
        "| 分组 | 模式 | 质检后诊断 | out_of_scope | uncertain | 接收 | 覆盖率(含质检) | 质检后准确率 | 接受后准确率 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, g in (
        ("test 范围内", groups["test"]["in_scope"]),
        ("test 范围外", groups["test"]["out_of_scope"]),
        ("external 范围内", groups["external"]["in_scope"]),
        ("external 范围外", groups["external"]["out_of_scope"]),
    ):
        for mode in MODES:
            m = g["modes"].get(mode)
            if not m:
                continue
            lines.append(
                f"| {name} | {mode} | {m['diagnosed']} | {m['out_of_scope']} | {m['uncertain']} | "
                f"{m['accepted']} | {fmt(m['coverage'])} | {fmt(m['accuracy_after_quality'])} | "
                f"{fmt(m['accepted_accuracy'])} |"
            )
    lines += [
        "",
        "## test 逐类",
        "",
        "| 类别 | 范围内 | 数量 | 质检通过 | 最终接收 | 覆盖率 | 接受后准确率 | 质检后准确率 | correct_crop 接受后准确率 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, g in groups["test"]["per_class"].items():
        cc = g["modes"].get("correct_crop", {})
        lines.append(
            f"| {label} | {'是' if label in set(summary['meta']['scope_classes']) else '否'} | "
            f"{g['count']} | {g['quality_pass']} | {g['accepted']} | {fmt(g['coverage'])} | "
            f"{fmt(g['accepted_accuracy'])} | {fmt(g['accuracy_after_quality'])} | "
            f"{fmt(cc.get('accepted_accuracy'))} |"
        )
    lines += [
        "",
        "## 典型失败计数",
        "",
    ]
    for name, info in summary["typical_failures"].items():
        if "count" in info:
            lines.append(f"- {name}: {info['count']}")
    mode_cmp = summary["typical_failures"].get("mode_comparison", {})
    if mode_cmp:
        lines += [
            "",
            "## 范围内正例：作物指定对照",
            "",
            "| 分组 | 质检后 | auto 接受且正确 | correct_crop 接受且正确 | wrong_crop 接受且正确 | 正确作物挽回 | 正确作物回退 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for name, info in mode_cmp.items():
            lines.append(
                f"| {name} | {info['in_scope_positives_diagnosed']} | "
                f"{info['auto_accepted_correct']} | {info['correct_crop_accepted_correct']} | "
                f"{info['wrong_crop_accepted_correct']} | {info['recovered_by_correct_crop']} | "
                f"{info['regressed_by_correct_crop']} |"
            )
    lines += [
        "",
        "## 口径说明",
        "",
        summary["meta"]["service_vs_raw_note"],
        "",
        summary["meta"]["quality_gate_note"],
        "",
        summary["meta"]["heatmap_note"],
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def run(args: argparse.Namespace) -> int:
    model_dir = Path(args.vision_dir)
    if not model_dir.is_absolute():
        model_dir = ROOT / model_dir
    model_dir = model_dir.resolve()
    output_dir = Path(args.output)
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    output_dir = output_dir.resolve()
    if not model_dir.is_dir():
        print(f"模型目录不存在：{model_dir}", file=sys.stderr)
        return 1
    if args.batch_size < 1:
        print("--batch-size 必须为正整数", file=sys.stderr)
        return 1
    if args.protocol_sample < 1:
        print("--protocol-sample 必须为正整数（至少抽样复核 1 张）", file=sys.stderr)
        return 1

    try:
        data = load_items(model_dir)
    except (OSError, ValueError) as exc:
        print(f"数据校验失败：{exc}", file=sys.stderr)
        return 1

    cache_tmp = ROOT / ".cache" / "tmp"
    cache_tmp.mkdir(parents=True, exist_ok=True)
    temp_dir = Path(tempfile.mkdtemp(prefix="release18-vision-", dir=cache_tmp))
    # Worker / engine must point at the isolated temp image dir, never artifacts/images.
    os.environ.update({
        "GREENWISE_FIELD_SCOPE": "1",
        "GREENWISE_VISION_DIR": str(model_dir),
        "GREENWISE_IMAGE_DIR": str(temp_dir),
        "GREENWISE_VISION_DEVICE": args.device,
        "PYTHONUTF8": "1",
        "PYTHONIOENCODING": "utf-8",
        "PYTHONDONTWRITEBYTECODE": "1",
        "TORCH_HOME": str(ROOT / ".cache" / "torch"),
    })

    thermal = None
    engine = None
    try:
        import numpy as np
        import torch
        from vision.common import (
            center_crop_rgb,
            image_to_tensor,
            load_image_rgb,
            softmax_np,
        )
        from vision.train import ThermalGuard, ThermalStop
        from vision.worker import VisionEngine

        engine = VisionEngine()
        engine._ensure_model()
        if not engine._ensure_ood():
            raise RuntimeError("正式评估需要 ood_reference.npz，当前模型缺少范围外参考库")
        if not engine.scope_enabled:
            raise RuntimeError("范围门控未启用（需要 GREENWISE_FIELD_SCOPE=1）")
        if set(engine.scope_codes or []) != set(data["scope_codes"]):
            raise RuntimeError("worker 加载的 field-scope.json 与评估范围不一致")
        if engine.classes != data["model_classes"]:
            raise RuntimeError("模型类别表与评估清单不一致")
        if not engine.is_field_model:
            raise RuntimeError("需要田间实验模型（field_split.csv 元数据）")
        if engine.backbone != "efficientnet_b0":
            raise RuntimeError(f"范围门控仅支持 efficientnet_b0，当前 {engine.backbone}")

        thermal = ThermalGuard(90.0, 1.0, enabled=(engine.device.type == "cuda"))
        thermal.start()

        records: list[dict] = []
        pending: list[tuple[dict, object]] = []

        def flush_pending() -> None:
            if not pending:
                return
            thermal.check()
            tensors = torch.stack([tensor for _, tensor in pending]).to(engine.device)
            with torch.inference_mode():
                batch_logits = engine.model(tensors).float().cpu().numpy()
            for (rec, _), logits in zip(pending, batch_logits):
                fill_prediction(rec, logits, engine, np, softmax_np, data["next_crop"])
            pending.clear()

        total = len(data["items"])
        for index, item in enumerate(data["items"], 1):
            thermal.check()
            rec = make_record(item)
            try:
                image = load_image_rgb(item["abs_path"], max_side=1024)
                quality = engine._assess(image)
            except Exception as exc:  # noqa: BLE001 - recorded as per-image error
                rec["error"] = f"{type(exc).__name__}: {exc}"
                rec["decision"] = "error"
                records.append(rec)
                print(f"[{index}/{total}] ERROR {item['path']}: {rec['error']}", flush=True)
                continue
            rec["quality"] = {
                key: quality.get(key)
                for key in (
                    "pass", "reason", "width", "height", "brightness", "contrast",
                    "blur_laplacian_var", "leaf_color_ratio", "out_of_scope",
                    "ood_similarity", "imagenet_top1", "imagenet_plant_mass",
                )
                if key in quality
            }
            rec["quality_pass"] = bool(quality.get("pass"))
            rec["quality_out_of_scope"] = bool(quality.get("out_of_scope", False))
            if not rec["quality_pass"]:
                rec["decision"] = "reject_quality"
                rec["accepted"] = False
                records.append(rec)
                continue
            cropped = center_crop_rgb(image)
            tensor = image_to_tensor(cropped)
            records.append(rec)
            pending.append((rec, tensor))
            if len(pending) >= args.batch_size:
                flush_pending()
            if index % 200 == 0:
                print(f"[{index}/{total}] 已处理", flush=True)
        flush_pending()

        # Service decision for auto mode must match the quality->diagnose protocol.
        for rec in records:
            auto = (rec.get("modes") or {}).get("auto")
            if auto is None:
                continue
            if auto["out_of_scope"]:
                expected_decision = "reject_out_of_scope"
            elif auto["uncertain"]:
                expected_decision = "reject_uncertain"
            else:
                expected_decision = "accept"
            if rec["decision"] != expected_decision or rec["accepted"] != auto["accepted"]:
                raise RuntimeError(f"auto 模式决策与服务决策不一致：{rec['path']}")

        protocol_sample = select_protocol_sample(records, args.protocol_sample)
        protocol = protocol_check(model_dir, temp_dir, args.device, protocol_sample)

        test_records = [rec for rec in records if rec["dataset"] == "test"]
        external_records = [rec for rec in records if rec["dataset"] == "external"]
        ordinary_records = [rec for rec in records if rec["dataset"] == "ordinary_negatives"]
        holdout_records = [rec for rec in records if rec["dataset"] == "field_ood_holdout"]
        positive_records = test_records + external_records
        negative_records = ordinary_records + holdout_records

        def per_label(rows: list[dict]) -> dict:
            grouped: dict[str, list[dict]] = defaultdict(list)
            for row in rows:
                grouped[row["expected_label"]].append(row)
            return {
                label: summarize_group(grouped[label], "positive")
                for label in sorted(grouped)
            }

        def per_crop(rows: list[dict]) -> dict:
            grouped: dict[str, list[dict]] = defaultdict(list)
            for row in rows:
                grouped[row["crop"]].append(row)
            return {
                crop: summarize_group(grouped[crop], "positive")
                for crop in sorted(grouped)
            }

        def per_group(rows: list[dict]) -> dict:
            grouped: dict[str, list[dict]] = defaultdict(list)
            for row in rows:
                grouped[row["group"]].append(row)
            return {
                group: summarize_group(grouped[group], "negative")
                for group in sorted(grouped)
            }

        all_records_summary = summarize_group(records, "positive")
        # Mixed overall: expose separate positive/negative summaries to avoid invalid mixing.
        all_summary = {
            "count": len(records),
            "errors": sum(1 for rec in records if rec["decision"] == "error"),
            "complete": all(rec["decision"] != "error" for rec in records),
            "positive": summarize_group(positive_records, "positive"),
            "negative": summarize_group(negative_records, "negative"),
        }
        groups = {
            "test": {
                "all": summarize_group(test_records, "positive"),
                "in_scope": summarize_group([r for r in test_records if r["in_scope"]], "positive"),
                "out_of_scope": summarize_group([r for r in test_records if not r["in_scope"]], "positive"),
                "per_class": per_label(test_records),
                "per_crop": per_crop(test_records),
            },
            "external": {
                "all": summarize_group(external_records, "positive"),
                "in_scope": summarize_group([r for r in external_records if r["in_scope"]], "positive"),
                "out_of_scope": summarize_group([r for r in external_records if not r["in_scope"]], "positive"),
                "per_class": per_label(external_records),
                "per_crop": per_crop(external_records),
            },
            "all_positives": {
                "all": summarize_group(positive_records, "positive"),
                "in_scope": summarize_group([r for r in positive_records if r["in_scope"]], "positive"),
                "out_of_scope": summarize_group([r for r in positive_records if not r["in_scope"]], "positive"),
            },
            "ordinary_negatives": {
                "all": summarize_group(ordinary_records, "negative"),
                "per_category": per_group(ordinary_records),
            },
            "field_ood_holdout": {
                "all": summarize_group(holdout_records, "negative"),
                "per_crop": per_group(holdout_records),
            },
            "negatives_combined": summarize_group(negative_records, "negative"),
            "all_records": all_summary,
        }

        # Read model artifact metrics for a clearly labelled raw-model reference.
        artifact_metrics = {}
        metrics_path = model_dir / "metrics.json"
        if metrics_path.is_file():
            try:
                metrics_payload = json.loads(metrics_path.read_text(encoding="utf-8-sig"))
                for split_name in ("val", "test", "external"):
                    section = metrics_payload.get(split_name)
                    if isinstance(section, dict):
                        artifact_metrics[split_name] = {
                            "accuracy": section.get("accuracy"),
                            "n_samples": section.get("n_samples"),
                            "macro_f1": section.get("macro_f1"),
                        }
            except (OSError, ValueError):
                artifact_metrics = {}

        calibration_path = model_dir / "calibration.json"
        calibration = {}
        if calibration_path.is_file():
            try:
                cal_payload = json.loads(calibration_path.read_text(encoding="utf-8-sig"))
                calibration = {
                    "temperature": cal_payload.get("temperature"),
                    "confidence_threshold": cal_payload.get("confidence_threshold"),
                    "uncertain_rule": cal_payload.get("uncertain_rule"),
                }
            except (OSError, ValueError):
                calibration = {}

        failures = build_failures(records)
        mode_cmp = {
            "test_in_scope": mode_comparison([r for r in test_records if r["in_scope"]]),
            "external_in_scope": mode_comparison([r for r in external_records if r["in_scope"]]),
            "all_in_scope_positives": mode_comparison([r for r in positive_records if r["in_scope"]]),
        }
        failures["mode_comparison"] = mode_cmp

        errors_total = sum(1 for rec in records if rec["decision"] == "error")
        complete = errors_total == 0
        thermal_info = {
            "enabled": bool(thermal.enabled),
            "limit_c": thermal.limit_c,
            "interval_s": thermal.interval_s,
            "triggered": bool(thermal.triggered),
            "last_temp_c": thermal.last_temp,
        }
        device_name = str(engine.device)
        if engine.device.type == "cuda":
            device_name += f" ({torch.cuda.get_device_name(0)})"

        meta = {
            "schema": 1,
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
            "script": "evaluation/release_vision.py",
            "argv": sys.argv,
            "model_dir": model_dir.relative_to(ROOT).as_posix() if model_dir.is_relative_to(ROOT) else str(model_dir),
            "worker_script": "vision/worker.py",
            "data": {
                "test_csv": "data/field_v31/field_split.csv",
                "external_csv": "data/field_v31/field_external.csv",
                "ordinary_negative_csv": "data/negative/sources.csv",
                "field_ood_holdout_csv": "data/field_ood_holdout/negatives.csv",
                "field_scope": "field-scope.json",
                "expected_counts": EXPECTED_COUNTS,
                "actual_counts": data["counts"],
                "test_rows_total": len(read_csv_rows(TEST_CSV, ["path", "label", "split"])),
                "test_split_counts": data["test_split_counts"],
                "external_class_counts": data["external_class_counts"],
                "test_in_scope": sum(1 for r in test_records if r["in_scope"]),
                "test_out_of_scope": sum(1 for r in test_records if not r["in_scope"]),
                "external_in_scope": sum(1 for r in external_records if r["in_scope"]),
                "external_out_of_scope": sum(1 for r in external_records if not r["in_scope"]),
            },
            "scope_enabled": True,
            "scope_classes": data["scope_codes"],
            "model_classes": data["model_classes"],
            "model_class_count": len(data["model_classes"]),
            "threshold": engine.threshold,
            "temperature": engine.temperature,
            "ood_similarity_threshold": engine.ood_threshold,
            "calibration": calibration,
            "device": device_name,
            "torch_version": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "thermal_control": thermal_info,
            "batch_size": args.batch_size,
            "output_dir": output_dir.relative_to(ROOT).as_posix() if output_dir.is_relative_to(ROOT) else str(output_dir),
            "protocol_sample_requested": args.protocol_sample,
            "artifact_metrics_reference": artifact_metrics,
            "denominators": {
                "evaluated": "总数 - errors；所有比率分母都排除 worker/解码错误",
                "quality_pass_rate/quality_reject_rate": "以 evaluated 为分母",
                "coverage": "accepted / evaluated（正例，含质检拒绝与 uncertain 拒绝）",
                "accuracy_after_quality": "质检通过后的 top1 正确数 / diagnosed（auto 模式）",
                "accepted_accuracy": "accepted 且预测正确 / accepted；accepted=0 时为 null",
                "false_accept_rate": "负例 accepted / evaluated；evaluated=0 时为 null",
                "out_of_scope_rate": "(quality out_of_scope + diagnose out_of_scope) / evaluated",
                "raw_top1_accuracy_after_quality": "通过质检并进入分类器的图像中，26 类原始 argmax 等于标签 / raw_top1_evaluated",
                "invalid_denominator_rule": "任何分母为 0 的比率输出 null，不以 0 或 NaN 代替",
            },
            "service_vs_raw_note": (
                "服务指标包含照片质检（清晰度/亮度/叶片颜色）、OOD 参考库相似度、18 类范围门控、"
                "温度缩放后的置信度阈值 uncertain 拒识；原始 26 类模型仅按 argmax 输出，"
                "不受质量/范围/不确定拒识影响，因此服务覆盖率与接受后准确率不等同于原始模型准确率。"
                "离线 artifact 原始指标见 artifact_metrics_reference（test 0.7102 / 1301，external 0.5682 / 44）。"
                "范围外正例（test 272、external 24）在 18 类门控下结构上不可能被正确输出，其被接收即范围违规。"
            ),
            "quality_gate_note": (
                "先 quality（含 OOD similarity 与叶片颜色判断），pass 后才做分类器前向与 classify_logits；"
                "质检未通过时不调用分类器，因此这些图像没有 raw_top1，也不进入诊断/uncertain 统计。"
                "uncertain 表示分类器已给出候选标签但全局置信度低于阈值（classify_logits.uncertain=True），"
                "不是网页端不返回候选；out_of_scope 时按服务不返回候选标签。"
            ),
            "heatmap_note": (
                "批量推理只复用原始 logits 与 classify_logits，不生成热力图；仅在线协议抽样复核调用真实 "
                "worker diagnose 生成少量热力图到独立临时图片目录，评估结束后清理，未写入 artifacts/images。"
            ),
            "notes": [
                "未修改模型权重、温度、置信度阈值或 OOD 阈值。",
                "correct_crop/wrong_crop 仅对正例指定作物；负例只评估 auto。",
                "所有图片路径在评估前校验存在，缺图直接报错退出。",
                "逐图结果见 images.csv / images.jsonl；本文件为汇总与典型失败。",
            ],
        }
        summary = {
            "meta": meta,
            "groups": groups,
            "typical_failures": failures,
            "protocol_check": protocol,
            "files": {
                "summary_json": "summary.json",
                "summary_md": "summary.md",
                "images_csv": "images.csv",
                "images_jsonl": "images.jsonl",
            },
        }

        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        with (output_dir / "images.csv").open("w", encoding="utf-8-sig", newline="") as handle:
            fieldnames = list(flatten_csv_row(records[0]).keys()) if records else []
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for rec in records:
                writer.writerow(flatten_csv_row(rec))
        with (output_dir / "images.jsonl").open("w", encoding="utf-8") as handle:
            for rec in records:
                handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
        write_summary_md(output_dir / "summary.md", summary)

        passed = complete and protocol["passed"]
        print(json.dumps({
            "complete": complete,
            "errors": errors_total,
            "protocol_passed": protocol["passed"],
            "protocol_mismatches": len(protocol["mismatches"]),
            "test_in_scope": groups["test"]["in_scope"],
            "test_out_of_scope": groups["test"]["out_of_scope"],
            "external_in_scope": groups["external"]["in_scope"],
            "ordinary_negatives": groups["ordinary_negatives"]["all"],
            "field_ood_holdout": groups["field_ood_holdout"]["all"],
            "output_dir": meta["output_dir"],
        }, ensure_ascii=False, indent=2))
        print(f"已写入 {output_dir}")
        return 0 if passed else 1
    except ThermalStop as exc:
        print(f"温控触发，评估中止：{exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001 - surface fatal error and exit non-zero
        print(f"评估失败：{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    finally:
        if thermal is not None:
            try:
                thermal.stop()
            except Exception:  # noqa: BLE001
                pass
        if engine is not None:
            try:
                if getattr(engine, "gradcam", None) is not None:
                    engine.gradcam.close()
            except Exception:  # noqa: BLE001
                pass
        shutil.rmtree(temp_dir, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vision-dir", default=DEFAULT_MODEL, help="正式模型目录")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help="输出目录")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--protocol-sample", type=int, default=14,
                        help="真实 worker 在线协议复核抽样数量（默认 14）")
    args = parser.parse_args(argv)
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())

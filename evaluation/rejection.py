#!/usr/bin/env python3
"""GreenWise 拒识评估：真实测试集抽样 + 全部负样本。

在项目目录运行（主服务端负责最终执行）：
    python evaluation/rejection.py

流程：
  * 读取 data/split.csv 的 test 划分，按统一 10 类标签每类用随机种子 42 抽 5 张；
  * 读取 data/negative/sources.csv 的全部负例（字段 path,category,url）；
  * 启动常驻 vision/worker.py（sys.executable -B -u），stdin/stdout 逐行 JSON；
  * 逐图先 quality，通过才 diagnose；质量未通过或 uncertain=True 记为拒识；
  * 统计负样本误接收率、正常图片拒识率、通过后准确率，写入 eval-output/rejection.json。

不直接读取图片，全部图像分析交给视觉 worker。worker 调用失败计入 errors 并视为拒识。
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
SPLIT_CSV = DATA_DIR / "split.csv"
FULL_SPLIT_CSV = DATA_DIR / "full_split.csv"
FULL_CLASSES_JSON = DATA_DIR / "full_classes.json"
NEGATIVE_CSV = DATA_DIR / "negative" / "sources.csv"
WORKER_SCRIPT = "vision/worker.py"
DEFAULT_OUTPUT = ROOT / "eval-output" / "rejection.json"
REQUIRED_ARTIFACTS = (
    "best.pt",
    "label_map.json",
    "calibration.json",
    "metrics.json",
    "cases.json",
    "case_library.npz",
)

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


def _active_model_dir() -> Path:
    raw = os.environ.get("GREENWISE_VISION_DIR", "").strip()
    if raw:
        path = Path(raw)
        return path if path.is_absolute() else ROOT / path
    multi = ROOT / "artifacts" / "vision_multi"
    if all((multi / name).is_file() for name in REQUIRED_ARTIFACTS):
        return multi
    return ROOT / "artifacts" / "vision"


def _model_split_defaults(model_dir: Path) -> tuple[Path, Path | None]:
    label_map = model_dir / "label_map.json"
    codes: list[str] = []
    try:
        payload = json.loads(label_map.read_text(encoding="utf-8-sig"))
        codes = [str(item["code"]) for item in payload.get("classes", []) if isinstance(item, dict) and item.get("code")]
    except (OSError, ValueError, TypeError):
        pass
    if any("__" in code for code in codes):
        missing = [str(path) for path in (FULL_SPLIT_CSV, FULL_CLASSES_JSON) if not path.is_file()]
        if missing:
            raise FileNotFoundError(
                "多作物模型缺少完整数据清单，拒绝静默回退到番茄基线清单："
                + "、".join(missing)
            )
        return FULL_SPLIT_CSV, FULL_CLASSES_JSON
    return SPLIT_CSV, None


def _load_class_codes(path: Path | None) -> list[str]:
    if path is None or not path.is_file():
        return []
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    return [str(item["code"]) for item in payload.get("classes", []) if isinstance(item, dict) and item.get("code")]


class WorkerError(RuntimeError):
    """视觉 worker 进程或通信故障（致命错误，不当作单图失败）。"""


def read_csv(path: Path, required: list[str]) -> list[dict[str, str]]:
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
            if not any(row.values()):
                continue
            rows.append(row)
        return rows


def resolve_rel(raw_path: str, base_dirs: list[Path]) -> str:
    """把 CSV 中的路径规范成相对项目根的 POSIX 路径（仅检查存在性，不读图片）。"""
    text = str(raw_path or "").strip().replace("\\", "/")
    if not text:
        raise ValueError("路径为空")
    candidate = Path(text)
    options: list[Path] = []
    if candidate.is_absolute():
        options.append(candidate)
    else:
        options.append(ROOT / text)
        options.extend(base / text for base in base_dirs)
    for option in options:
        try:
            resolved = option.resolve()
            rel = resolved.relative_to(ROOT)
        except (OSError, ValueError):
            continue
        if resolved.is_file():
            return rel.as_posix()
    try:
        return options[0].resolve().relative_to(ROOT).as_posix()
    except (OSError, ValueError) as exc:
        raise ValueError(f"路径不在项目目录内：{raw_path!r}") from exc


class Worker:
    """常驻视觉 worker：stdin 每行请求，stdout 每行 JSON 响应。"""

    def __init__(self) -> None:
        script = ROOT / WORKER_SCRIPT
        if not script.is_file():
            raise FileNotFoundError(f"找不到视觉 worker：{script}")
        env = os.environ.copy()
        env["PYTHONUTF8"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env.setdefault("GREENWISE_IMAGE_DIR", ".cache/rejection-images")
        try:
            self.proc = subprocess.Popen(
                [sys.executable, "-B", "-u", WORKER_SCRIPT],
                cwd=str(ROOT),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=None,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                env=env,
            )
        except OSError as exc:
            raise WorkerError(f"无法启动视觉 worker：{exc}") from exc

    def request(self, op: str, rel_path: str) -> dict:
        proc = self.proc
        if proc.poll() is not None:
            raise WorkerError(f"视觉 worker 已退出（退出码 {proc.returncode}）")
        payload = json.dumps({"op": op, "path": rel_path}, ensure_ascii=False) + "\n"
        try:
            assert proc.stdin is not None and proc.stdout is not None
            proc.stdin.write(payload)
            proc.stdin.flush()
        except (BrokenPipeError, OSError, ValueError) as exc:
            raise WorkerError("无法向视觉 worker 发送请求") from exc
        line = proc.stdout.readline()
        if not line:
            code = proc.poll()
            raise WorkerError(f"视觉 worker 未返回结果（退出码 {code}）")
        try:
            data = json.loads(line)
        except json.JSONDecodeError as exc:
            raise WorkerError(f"视觉 worker 返回无法解析的内容：{line[:200]!r}") from exc
        if not isinstance(data, dict):
            raise WorkerError("视觉 worker 返回格式不正确")
        return data

    def close(self) -> None:
        proc = getattr(self, "proc", None)
        if proc is None:
            return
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
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
        try:
            if proc.stdout is not None:
                proc.stdout.close()
        except (OSError, ValueError):
            pass


def normalize_prediction_label(label: str) -> str:
    """Map canonical multi-crop tomato codes back to the legacy 10-class names."""
    mapping = {
        "tomato__bacterial_spot": "bacterial_spot",
        "tomato__early_blight": "early_blight",
        "tomato__late_blight": "late_blight",
        "tomato__leaf_mold": "leaf_mold",
        "tomato__septoria_leaf_spot": "septoria",
        "tomato__spider_mites": "mites",
        "tomato__target_spot": "target_spot",
        "tomato__yellow_leaf_curl_virus": "yellow_curl",
        "tomato__mosaic_virus": "mosaic",
        "tomato__healthy": "healthy",
    }
    return mapping.get(label, label)


def evaluate_one(worker: Worker, item: dict) -> dict:
    kind = item["kind"]
    expected = item.get("label") if kind == "normal" else None
    group = item.get("label") if kind == "normal" else item.get("category", "unknown")
    entry = {
        "kind": kind,
        "group": group,
        "path": item["path_raw"],
        "expected": expected,
        "source_url": item.get("url") if kind == "negative" else None,
        "quality": None,
        "diagnosis": None,
        "decision": "error",
        "accepted": False,
        "correct": None,
        "error": None,
    }
    base_dirs = [DATA_DIR / "negative", DATA_DIR]
    try:
        rel_path = resolve_rel(item["path_raw"], base_dirs)
        entry["path"] = rel_path
    except ValueError as exc:
        entry["error"] = f"路径无效：{exc}"
        return entry

    quality = worker.request("quality", rel_path)
    if not quality.get("ok"):
        message = str(quality.get("error") or "质检失败")
        entry["quality"] = {"ok": False, "error": message}
        entry["error"] = message
        return entry
    passed = bool(quality.get("pass"))
    entry["quality"] = {"ok": True, "pass": passed, "reason": str(quality.get("reason") or "")}
    if not passed:
        entry["decision"] = "reject_quality"
        return entry

    diagnosis = worker.request("diagnose", rel_path)
    if not diagnosis.get("ok"):
        message = str(diagnosis.get("error") or "识别失败")
        entry["diagnosis"] = {"ok": False, "error": message}
        entry["error"] = message
        return entry
    label = diagnosis.get("label")
    if not isinstance(label, str) or not label:
        entry["diagnosis"] = {"ok": False, "error": "识别结果缺少标签"}
        entry["error"] = "识别结果缺少标签"
        return entry
    info = {
        "ok": True,
        "label": label,
        "confidence": diagnosis.get("confidence"),
        "uncertain": bool(diagnosis.get("uncertain")),
    }
    entry["diagnosis"] = info
    if info["uncertain"]:
        entry["decision"] = "reject_uncertain"
        return entry
    entry["decision"] = "accept"
    entry["accepted"] = True
    if kind == "normal":
        entry["correct"] = normalize_prediction_label(label) == normalize_prediction_label(expected)
    return entry


def new_bucket() -> dict:
    return {
        "count": 0,
        "accepted": 0,
        "rejected": 0,
        "reject_quality": 0,
        "reject_uncertain": 0,
        "errors": 0,
    }


def tally(bucket: dict, entry: dict) -> None:
    bucket["count"] += 1
    decision = entry["decision"]
    if decision == "accept":
        bucket["accepted"] += 1
    elif decision == "reject_quality":
        bucket["reject_quality"] += 1
    elif decision == "reject_uncertain":
        bucket["reject_uncertain"] += 1
    else:
        bucket["errors"] += 1
    bucket["rejected"] = bucket["reject_quality"] + bucket["reject_uncertain"]


def rate(numerator: int, denominator: int) -> float | None:
    if not denominator:
        return None
    return round(numerator / denominator, 4)


def finalize_normal(bucket: dict) -> dict:
    out = dict(bucket)
    out["evaluated"] = out["count"] - out["errors"]
    out["error_rate"] = rate(out["errors"], out["count"])
    out["complete"] = out["errors"] == 0
    out["rejection_rate"] = rate(out["rejected"], out["evaluated"])
    out["accepted_accuracy"] = rate(out["correct"], out["accepted"])
    return out


def finalize_negative(bucket: dict) -> dict:
    out = dict(bucket)
    out["evaluated"] = out["count"] - out["errors"]
    out["error_rate"] = rate(out["errors"], out["count"])
    out["complete"] = out["errors"] == 0
    out["false_accept_rate"] = rate(out["accepted"], out["evaluated"])
    return out


def summarize(entries: list[dict], classes: list[str]) -> tuple[dict, dict]:
    normal_buckets = {label: {**new_bucket(), "correct": 0} for label in classes}
    negative_buckets = {
        category: new_bucket()
        for category in sorted({entry["group"] for entry in entries if entry["kind"] == "negative"})
    }
    overall = new_bucket()
    normal_total = {**new_bucket(), "correct": 0}
    negative_total = new_bucket()

    for entry in entries:
        tally(overall, entry)
        if entry["kind"] == "normal":
            bucket = normal_buckets[entry["group"]]
            tally(bucket, entry)
            tally(normal_total, entry)
            if entry["accepted"] and entry["correct"] is True:
                bucket["correct"] += 1
                normal_total["correct"] += 1
        else:
            tally(negative_buckets[entry["group"]], entry)
            tally(negative_total, entry)

    normal_summary = finalize_normal(normal_total)
    negative_summary = finalize_negative(negative_total)
    summary = {
        "complete": overall["errors"] == 0,
        "errors": overall["errors"],
        "negative_false_accept_rate": negative_summary["false_accept_rate"],
        "normal_rejection_rate": normal_summary["rejection_rate"],
        "accepted_accuracy": normal_summary["accepted_accuracy"],
        "overall": overall,
        "normal": normal_summary,
        "negative": negative_summary,
    }
    groups = {
        "normal": {
            label: {"label": label, **finalize_normal(normal_buckets[label])}
            for label in classes
        },
        "negative": {
            category: {"category": category, **finalize_negative(negative_buckets[category])}
            for category in sorted(negative_buckets)
        },
    }
    return summary, groups


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="GreenWise 拒识评估（真实测试抽样 + 全部负例）")
    parser.add_argument("--seed", type=int, default=42, help="抽样随机种子，默认 42")
    parser.add_argument("--per-class", type=int, default=5, help="每个类别抽取的正常测试图片数，默认 5")
    parser.add_argument("--split", default="test", help="split.csv 中使用的划分，默认 test")
    parser.add_argument("--split-csv", default="", help="覆盖自动选择的数据清单（如 data/full_split.csv）")
    parser.add_argument("--classes-json", default="", help="覆盖自动选择的类别 JSON（如 data/full_classes.json）")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="输出 JSON 路径，默认 eval-output/rejection.json")
    args = parser.parse_args(argv)
    if args.per_class < 1:
        parser.error("--per-class 必须为正整数")

    try:
        model_dir = _active_model_dir()
        default_split, default_classes = _model_split_defaults(model_dir)
    except (OSError, ValueError) as exc:
        print(f"选择评估数据清单失败：{exc}", file=sys.stderr)
        return 1
    split_csv = Path(args.split_csv) if args.split_csv else default_split
    if not split_csv.is_absolute():
        split_csv = ROOT / split_csv
    classes_json = Path(args.classes_json) if args.classes_json else default_classes
    if classes_json is not None and not classes_json.is_absolute():
        classes_json = ROOT / classes_json

    try:
        split_rows = read_csv(split_csv, ["path", "label", "split"])
        negative_rows = read_csv(NEGATIVE_CSV, ["path", "category", "url"])
        declared_classes = _load_class_codes(classes_json)
    except (OSError, ValueError) as exc:
        print(f"读取数据清单失败：{exc}", file=sys.stderr)
        return 1

    split_name = args.split.strip().lower()
    test_rows = [
        row
        for row in split_rows
        if row.get("split", "").lower() == split_name and row.get("path") and row.get("label")
    ]

    by_class: dict[str, list[dict]] = defaultdict(list)
    for row in test_rows:
        by_class[row["label"]].append(row)
    base_classes = declared_classes or list(CLASSES)
    classes = base_classes + sorted(label for label in by_class if label not in base_classes)
    other_split_paths = {
        row["path"]
        for row in split_rows
        if row.get("path") and row.get("split", "").lower() != split_name
    }

    rng = random.Random(args.seed)
    normal_items: list[dict] = []
    for label in classes:
        rows = sorted(by_class.get(label, []), key=lambda row: row["path"])
        rng.shuffle(rows)
        for row in rows[: args.per_class]:
            normal_items.append({"kind": "normal", "label": label, "path_raw": row["path"]})

    negative_items: list[dict] = []
    negative_category_counts: dict[str, int] = defaultdict(int)
    for row in negative_rows:
        category = row.get("category") or "unknown"
        negative_category_counts[category] += 1
        negative_items.append(
            {
                "kind": "negative",
                "category": category,
                "path_raw": row.get("path", ""),
                "url": row.get("url", ""),
            }
        )

    items = normal_items + negative_items
    print(
        f"待评估 {len(items)} 张：正常 {len(normal_items)} 张（每类最多 {args.per_class} 张），"
        f"负例 {len(negative_items)} 张；seed={args.seed}",
        flush=True,
    )

    entries: list[dict] = []
    worker: Worker | None = None
    try:
        worker = Worker()
        for index, item in enumerate(items, 1):
            entry = evaluate_one(worker, item)
            entries.append(entry)
            print(
                f"[{index}/{len(items)}] {entry['kind']} {entry['group']} -> {entry['decision']} {entry['path']}",
                flush=True,
            )
    except (WorkerError, OSError, FileNotFoundError) as exc:
        print(f"视觉 worker 调用失败：{exc}", file=sys.stderr)
        return 1
    finally:
        if worker is not None:
            worker.close()

    summary, groups = summarize(entries, classes)
    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = ROOT / output_path
    def rel(path: Path) -> str:
        try:
            return path.resolve().relative_to(ROOT).as_posix()
        except (OSError, ValueError):
            return str(path)
    sampled_overlap = sorted({item["path_raw"] for item in normal_items if item["path_raw"] in other_split_paths})
    payload = {
        "meta": {
            "seed": args.seed,
            "per_class": args.per_class,
            "split": split_name,
            "model_dir": rel(model_dir),
            "split_csv": rel(split_csv),
            "classes_json": rel(classes_json) if classes_json is not None else None,
            "worker": WORKER_SCRIPT,
            "python": sys.executable,
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
            "split_rows_total": len(split_rows),
            "test_rows_total": len(test_rows),
            "negative_rows_total": len(negative_rows),
            "normal_sampled": len(normal_items),
            "negative_sampled": len(negative_items),
            "classes": classes,
            "test_counts_by_class": {label: len(by_class.get(label, [])) for label in classes},
            "normal_split_counts": {label: len(by_class.get(label, [])) for label in classes},
            "sampled_overlap_with_train_val": len(sampled_overlap),
            "sampled_overlap_paths": sampled_overlap[:20],
            "negative_counts_by_category": dict(sorted(negative_category_counts.items())),
            "note": "质量未通过或 uncertain=True 记为拒识；worker 调用失败计入 errors，并从拒识率/误接受率分母中排除；errors>0 时评估不完整。",
        },
        "summary": summary,
        "groups": groups,
        "images": entries,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"已写入 {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

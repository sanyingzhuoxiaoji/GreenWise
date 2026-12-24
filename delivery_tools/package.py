#!/usr/bin/env python3
"""Whitelist-pack GreenWise V3.1 sources, manifests, M2_v31_final and release18 results.

Packs demo images and the field-scope in-scope case images needed to unzip and demo,
plus one official ImageNet EfficientNet weight for offline first run. Never packs
full raw datasets, .local, credentials, SQLite, other .cache content, historical
models, old reports/videos or the old course-material ZIP. Use --dry-run to validate
and list missing deliverables without writing an archive.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path, PurePosixPath, PureWindowsPath
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "delivery"
ARCHIVE = OUT_DIR / "GreenWise课程材料.zip"
REPORT_PDF = "GreenWise项目报告_V3.1.pdf"
REPORT_DOCX = "GreenWise项目报告_V3.1.docx"
OLD_VIDEO = "GreenWise演示.mp4"

ROOT_SOURCE_FILES = [
    ".gitignore", "README.md", "requirements.txt", "start.cmd", "field-scope.json",
    "index.html", "app.css", "app.js", "server.js", "keys.js", "agent.js", "chat.js",
    "environment.js", "exports.js", "memory.js", "vision.js", "weather.js",
    "safety.test.js", "scope-agent.test.js", "vision-v3.test.js", "history.test.js",
    "fetch_data.py", "fetch_full.py", "fetch_field.py",
]
SOURCE_DIR_FILES = {
    "knowledge": ["build.js", "embed.py", "entries.js", "fetch-model.mjs", "search.js", "test.js"],
    "vision": [
        "__init__.py", "common.py", "worker.py", "train.py", "eval_m0.py", "ood_lock.py",
        "test_field_v31.py", "test_manifest.py", "test_ood_lock.py", "test_provenance.py",
        "test_runtime.py",
    ],
    "evaluation": [
        "field_modes.py", "field_negatives.py", "field_ood.py", "items.js", "negative.py",
        "release18-eval.js", "release18-items.js", "release_vision.py", "rejection.py",
        "run.js", "test_field_negatives.py", "test_field_ood.py", "test_rejection.py",
    ],
    "delivery_tools": ["report.py", "movie.py", "package.py", "restore_field.py"],
}

MODEL_DIR = "artifacts/experiments/M2_v31_final"
MODEL_REQUIRED = [
    "best.pt", "label_map.json", "calibration.json", "metrics.json",
    "cases.json", "case_library.npz", "ood_reference.npz",
]
MODEL_RESULTS = [
    "manifest.json", "per_class_f1.csv", "confusion_matrix.png",
    "confusion_matrix_val.png", "confusion_matrix_external.png",
    "training_curve.png", "calibration_curve.png", "test_predictions.csv",
    "external_predictions.csv",
]

# Manifests for restoring the remaining images via delivery_tools/restore_field.py,
# fetch_*.py and evaluation/negative.py.
REQUIRED_MANIFESTS = [
    "data/field_v31/field_classes.json", "data/field_v31/field_source.json",
    "data/field_v31/field_split.csv", "data/field_v31/field_metadata.csv",
    "data/field_v31/field_excluded.csv", "data/field_v31/field_conflicts.csv",
    "data/field_v31/field_isolated.csv", "data/field_v31/field_external.csv",
    "data/field_ood_dev/negatives.csv", "data/field_ood_holdout/negatives.csv",
    "data/negative/sources.csv",
    "data/field_classes.json", "data/full_classes.json",
]
OPTIONAL_MANIFESTS = [
    "artifacts/knowledge/doc-vectors.json",
    "artifacts/knowledge/manifest.json",
]
# Demo/test images referenced by release18-items.js (paths relative to project root).
REQUIRED_DEMO_IMAGES = [
    "data/网页亲验/01-苹果.jpg", "data/网页亲验/02-黄瓜.jpg",
    "data/网页亲验/03-玉米.jpg", "data/网页亲验/04-番茄.jpg",
    "data/网页亲验/05-葡萄.jpg", "data/网页亲验/06-菜豆.jpg",
    "data/网页亲验/07-苹果-范围测试.jpg", "data/网页亲验/08-质检测试-无细节.jpg",
    "data/plantwild/images/apple rust/20.jpg",
    "data/plantwild/images/cucumber powdery mildew/50.jpg",
    "data/plantwild/images/corn rust/google_0005.jpg",
    "data/plantwild/images/tomato early blight/google_0209.jpg",
    "data/plantwild/images/grape leaf/google_0192.jpg",
    "data/plantwild/images/bean rust/google_0020.jpg",
    "data/plantwild/images/apple mosaic virus/google_0075.jpg",
]
# Single official torchvision ImageNet EfficientNet-B0 weight for offline first run.
TORCH_WEIGHT = ".cache/torch/hub/checkpoints/efficientnet_b0_rwightman-7f5810bc.pth"

RELEASE18_DIR = "eval-output/release18"
RELEASE18_PARTS = ("vision", "agent", "review")
RELEASE18_SUFFIXES = {".json", ".jsonl", ".csv", ".md"}

FORBIDDEN_DIR_PARTS = {".local", ".git", ".cache", "node_modules", "__pycache__", ".venv", "venv"}
FORBIDDEN_NAMES = {".env", "handoff.md", "acceptance_review.md"}
FORBIDDEN_SUFFIXES = (
    ".key", ".key.tmp", ".pem", ".p12", ".pfx", ".sqlite", ".sqlite3",
    ".sqlite-wal", ".sqlite-shm", ".db", ".db-wal", ".db-shm", ".env", ".log",
    ".pyc", ".pyo",
)
STORED_SUFFIXES = {".pt", ".pth", ".npz", ".png", ".jpg", ".jpeg", ".mp4", ".pdf", ".docx"}


def is_forbidden(rel: Path | PurePosixPath) -> bool:
    posix = rel.as_posix()
    if posix in {TORCH_WEIGHT, "GreenWise/" + TORCH_WEIGHT}:
        return False
    if any(part.lower() in FORBIDDEN_DIR_PARTS for part in rel.parts):
        return True
    name = rel.name.lower()
    if name in FORBIDDEN_NAMES or name.startswith(".env."):
        return True
    if any(tok in name for tok in (".sqlite", ".sqlite3")):
        return True
    return name.endswith(FORBIDDEN_SUFFIXES)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def is_relative_path(value: str) -> bool:
    if not value or value.startswith(("/", "\\")):
        return False
    win = PureWindowsPath(value)
    if win.is_absolute() or win.drive or win.root:
        return False
    return ".." not in PurePosixPath(value.replace("\\", "/")).parts


class Plan:
    def __init__(self) -> None:
        self.files: dict[str, Path] = {}
        self.deliverables: dict[str, Path] = {}
        self.errors: list[str] = []
        self.missing_required: list[str] = []
        self.missing_deliverables: list[str] = []
        self.skipped_release: list[str] = []
        self.release_counts = {part: 0 for part in RELEASE18_PARTS}
        self.case_count = 0
        self.scope_count = 0
        self.case_image_count = 0
        self.torch_weight = False
        self.manifest_ok = False


def add_source(plan: Plan, relative: str) -> None:
    candidate = ROOT / relative
    if not candidate.is_file():
        plan.missing_required.append(relative)
        return
    if candidate.is_symlink():
        plan.errors.append(f"不允许符号链接：{relative}")
        return
    resolved = candidate.resolve()
    try:
        rel = resolved.relative_to(ROOT).as_posix()
    except ValueError:
        plan.errors.append(f"位于项目目录之外：{relative}")
        return
    if is_forbidden(PurePosixPath(rel)):
        plan.errors.append(f"命中禁止规则：{rel}")
        return
    plan.files[rel] = resolved


def verify_model(plan: Plan) -> None:
    model_root = ROOT / MODEL_DIR
    manifest_path = model_root / "manifest.json"
    manifest_files: dict[str, dict] = {}
    if manifest_path.is_file():
        try:
            payload = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
            raw = payload.get("files")
            if not isinstance(raw, dict):
                raise ValueError("files 字段不是对象")
            manifest_files = raw
        except Exception as exc:  # noqa: BLE001
            plan.errors.append(f"模型 manifest.json 无法解析：{exc}")
    else:
        plan.missing_required.append(f"{MODEL_DIR}/manifest.json")

    ok = bool(manifest_files)
    for name in MODEL_REQUIRED:
        relative = f"{MODEL_DIR}/{name}"
        path = ROOT / relative
        if not path.is_file():
            plan.missing_required.append(relative)
            ok = False
            continue
        meta = manifest_files.get(name)
        if not isinstance(meta, dict):
            plan.errors.append(f"manifest.json 缺少必要文件记录：{name}")
            ok = False
            continue
        if "size" not in meta or "sha256" not in meta:
            plan.errors.append(f"manifest.json 中 {name} 必须同时记录 size 与 sha256")
            ok = False
            continue
        if int(meta["size"]) != path.stat().st_size:
            plan.errors.append(f"模型文件大小与 manifest 不符：{name}")
            ok = False
        elif sha256_file(path).lower() != str(meta["sha256"]).lower():
            plan.errors.append(f"模型文件 SHA-256 与 manifest 不符：{name}")
            ok = False
        add_source(plan, relative)

    for name in MODEL_RESULTS:
        add_source(plan, f"{MODEL_DIR}/{name}")
    plan.manifest_ok = ok

    scope_path = ROOT / "field-scope.json"
    scope: set[str] = set()
    try:
        raw_scope = json.loads(scope_path.read_text(encoding="utf-8-sig"))
        if not isinstance(raw_scope, list) or not raw_scope or not all(
            isinstance(code, str) and code for code in raw_scope
        ):
            raise ValueError("必须是 18 类代码的非空字符串数组")
        scope = set(raw_scope)
        plan.scope_count = len(scope)
    except Exception as exc:  # noqa: BLE001
        plan.errors.append(f"field-scope.json 无法解析：{exc}")

    model_classes: set[str] = set()
    label_map_path = model_root / "label_map.json"
    if label_map_path.is_file():
        try:
            raw_map = json.loads(label_map_path.read_text(encoding="utf-8-sig"))
            model_classes = {str(c["code"]) for c in raw_map.get("classes", []) if isinstance(c, dict)}
        except Exception as exc:  # noqa: BLE001
            plan.errors.append(f"label_map.json 无法解析：{exc}")
    if scope and model_classes and not scope <= model_classes:
        plan.errors.append(
            "field-scope.json 含模型 label_map 未覆盖的类别：" + "、".join(sorted(scope - model_classes))
        )

    cases_path = model_root / "cases.json"
    if cases_path.is_file():
        try:
            payload = json.loads(cases_path.read_text(encoding="utf-8-sig"))
            items = payload.get("items")
            if not isinstance(items, list) or not items:
                plan.errors.append("病例库 cases.json 缺少 items 或为空")
            else:
                plan.case_count = len(items)
                bad_paths: list[str] = []
                missing_labels: list[str] = []
                unknown_labels: set[str] = set()
                missing_images: list[str] = []
                selected: set[str] = set()
                for item in items:
                    if not isinstance(item, dict):
                        bad_paths.append(str(item))
                        continue
                    rel_path = item.get("path")
                    label = item.get("label")
                    if not isinstance(rel_path, str) or not is_relative_path(rel_path):
                        bad_paths.append(str(rel_path))
                        continue
                    if not rel_path.startswith("data/plantwild/images/"):
                        bad_paths.append(rel_path)
                        continue
                    if not isinstance(label, str) or not label:
                        missing_labels.append(rel_path)
                        continue
                    if model_classes and label not in model_classes:
                        unknown_labels.add(label)
                    if scope and label in scope:
                        candidate = ROOT / rel_path
                        if not candidate.is_file():
                            missing_images.append(rel_path)
                        else:
                            add_source(plan, rel_path)
                            selected.add(rel_path)
                if bad_paths:
                    plan.errors.append(
                        f"病例库含非法路径 {len(bad_paths)} 条，例如 {bad_paths[0]!r}"
                    )
                if missing_labels:
                    plan.errors.append(
                        f"病例库条目缺少 label 字段 {len(missing_labels)} 条，例如 {missing_labels[0]!r}"
                    )
                if unknown_labels:
                    plan.errors.append(
                        "病例库含 label_map 未覆盖标签：" + "、".join(sorted(unknown_labels))
                    )
                if missing_images:
                    plan.errors.append(
                        f"病例库范围内原图缺失 {len(missing_images)} 张，例如 {missing_images[0]!r}"
                    )
                if scope and not selected:
                    plan.errors.append("病例库中没有属于 field-scope.json 范围的原图")
                plan.case_image_count = len(selected)
            source = payload.get("source")
            if isinstance(source, str) and not is_relative_path(source):
                plan.errors.append(f"病例库 source 不是相对路径：{source!r}")
        except Exception as exc:  # noqa: BLE001
            plan.errors.append(f"病例库 cases.json 无法解析：{exc}")


def collect_release18(plan: Plan) -> None:
    base = ROOT / RELEASE18_DIR
    for part in RELEASE18_PARTS:
        directory = base / part
        if not directory.is_dir():
            plan.missing_deliverables.append(f"{RELEASE18_DIR}/{part}/（目录缺失）")
            continue
        count = 0
        for path in sorted(directory.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(ROOT).as_posix()
            if path.is_symlink():
                plan.errors.append(f"release18 不允许符号链接：{rel}")
                continue
            if path.suffix.lower() not in RELEASE18_SUFFIXES:
                plan.skipped_release.append(rel)
                continue
            resolved = path.resolve()
            try:
                rel = resolved.relative_to(ROOT).as_posix()
            except ValueError:
                plan.errors.append(f"release18 位于项目目录之外：{rel}")
                continue
            if is_forbidden(PurePosixPath(rel)):
                plan.errors.append(f"release18 命中禁止规则：{rel}")
                continue
            plan.files[rel] = resolved
            count += 1
        plan.release_counts[part] = count
        if count == 0:
            plan.missing_deliverables.append(f"{RELEASE18_DIR}/{part}/（无 json/csv/md 文件）")


def resolve_video(plan: Plan, raw: str) -> Path | None:
    given = Path(raw).expanduser()
    options = [given] if given.is_absolute() else [given, ROOT / given]
    path = next((p.resolve() for p in options if p.is_file()), None)
    if path is None:
        plan.errors.append(f"--video 指定的视频不存在：{raw}")
    elif path.suffix.lower() != ".mp4":
        plan.errors.append(f"--video 必须是 .mp4：{raw}")
    elif path.stat().st_size <= 0:
        plan.errors.append(f"--video 为空文件：{raw}")
    elif path == (OUT_DIR / OLD_VIDEO).resolve():
        plan.errors.append("禁止打包旧版演示视频，请用 --video 指定新版 mp4")
    elif is_forbidden(PurePosixPath(path.name)):
        plan.errors.append(f"--video 文件名命中禁止规则：{path.name}")
    else:
        return path
    return None


def collect_deliverables(plan: Plan, video_arg: str | None) -> None:
    pdf = OUT_DIR / REPORT_PDF
    if pdf.is_file() and pdf.stat().st_size > 0:
        plan.deliverables[REPORT_PDF] = pdf.resolve()
    elif pdf.is_file():
        plan.errors.append(f"delivery/{REPORT_PDF} 为空文件")
    else:
        plan.missing_deliverables.append(f"delivery/{REPORT_PDF}")

    docx = OUT_DIR / REPORT_DOCX
    if docx.is_file() and docx.stat().st_size > 0:
        plan.deliverables[REPORT_DOCX] = docx.resolve()

    if not video_arg:
        plan.missing_deliverables.append("演示视频（等待 --video <新版 mp4>）")
        return
    video = resolve_video(plan, video_arg)
    if video is not None:
        if video.name in plan.deliverables:
            plan.errors.append(f"视频文件名与报告冲突：{video.name}")
        else:
            plan.deliverables[video.name] = video


def collect_plan(video_arg: str | None) -> Plan:
    plan = Plan()
    for rel in ROOT_SOURCE_FILES:
        add_source(plan, rel)
    for folder, names in SOURCE_DIR_FILES.items():
        for name in names:
            add_source(plan, f"{folder}/{name}")
    verify_model(plan)
    for rel in REQUIRED_MANIFESTS:
        add_source(plan, rel)
    for rel in REQUIRED_DEMO_IMAGES:
        add_source(plan, rel)
    if (ROOT / TORCH_WEIGHT).is_file():
        add_source(plan, TORCH_WEIGHT)
        plan.torch_weight = True
    for rel in OPTIONAL_MANIFESTS:
        if (ROOT / rel).is_file():
            add_source(plan, rel)
    collect_release18(plan)
    collect_deliverables(plan, video_arg)
    return plan


def build_archive(plan: Plan) -> None:
    OUT_DIR.mkdir(exist_ok=True)
    temp = ARCHIVE.with_name(ARCHIVE.name + ".tmp")
    try:
        with ZipFile(temp, "w", ZIP_DEFLATED, compresslevel=6) as zf:
            for rel in sorted(plan.files):
                path = plan.files[rel]
                method = ZIP_STORED if path.suffix.lower() in STORED_SUFFIXES else ZIP_DEFLATED
                zf.write(path, "GreenWise/" + rel, method)
            for arcname in sorted(plan.deliverables):
                path = plan.deliverables[arcname]
                method = ZIP_STORED if path.suffix.lower() in STORED_SUFFIXES else ZIP_DEFLATED
                zf.write(path, arcname, method)

        with ZipFile(temp) as zf:
            if zf.testzip() is not None:
                raise RuntimeError("压缩包校验失败")
            names = set(zf.namelist())
            bad = sorted(n for n in names if is_forbidden(PurePosixPath(n)))
            if bad:
                raise RuntimeError("压缩包包含禁止文件：" + "、".join(bad))
            expected = {
                "GreenWise/field-scope.json", "GreenWise/README.md",
                "GreenWise/requirements.txt", REPORT_PDF,
                f"GreenWise/{MODEL_DIR}/manifest.json",
                f"GreenWise/{MODEL_DIR}/ood_reference.npz",
            } | {f"GreenWise/{MODEL_DIR}/{n}" for n in MODEL_REQUIRED}
            expected |= {f"GreenWise/{rel}" for rel in REQUIRED_DEMO_IMAGES}
            if plan.torch_weight:
                expected.add("GreenWise/" + TORCH_WEIGHT)
            missing = sorted(expected - names)
            if missing:
                raise RuntimeError("压缩包缺少必要文件：" + "、".join(missing))
            for part in RELEASE18_PARTS:
                if not any(n.startswith(f"GreenWise/{RELEASE18_DIR}/{part}/") for n in names):
                    raise RuntimeError(f"压缩包缺少 release18 内容：{RELEASE18_DIR}/{part}/")
        temp.replace(ARCHIVE)
    finally:
        if temp.exists():
            temp.unlink()


def print_report(plan: Plan, dry_run: bool) -> None:
    total = sum(p.stat().st_size for p in plan.files.values()) + sum(
        p.stat().st_size for p in plan.deliverables.values()
    )
    print("模式：" + ("--dry-run（仅校验，不写入 ZIP）" if dry_run else "正式打包"))
    print(f"打包文件：{len(plan.files)} 个（病例库范围内原图 {plan.case_image_count}/{plan.case_count} 张、"
          f"网页亲验 8 张、release18 测试原图 7 张）")
    print(f"模型产物：{MODEL_DIR}（7 个必要文件 + 结果，"
          + ("manifest 校验通过" if plan.manifest_ok else "manifest 校验未通过") + "）")
    print(f"病例库：label 字段与 field-scope.json（{plan.scope_count} 类）校验通过；"
          "其余训练/测试/困难负例仍用清单 + delivery_tools/restore_field.py 复原")
    print("数据复原：delivery_tools/restore_field.py、fetch_field.py、fetch_full.py、"
          "fetch_data.py、evaluation/negative.py + 清单")
    print("新版测评：" + "、".join(f"{p} {plan.release_counts[p]} 个" for p in RELEASE18_PARTS)
          + f"（仅 {RELEASE18_DIR}/ 下 json/jsonl/csv/md）")
    print("报告/视频：" + ("、".join(sorted(plan.deliverables)) or "尚未发现"))
    print("不打包：旧视频/旧报告/旧 ZIP、历史模型与旧评估、全量原始数据、.local、密钥、SQLite、其他 .cache、__pycache__")
    if plan.torch_weight:
        print(f"离线权重：已打包 {TORCH_WEIGHT}（仅此一个 ImageNet EfficientNet 权重，解压即可离线首跑）")
    else:
        print("离线权重：未找到 EfficientNet 权重，首次运行由 torchvision 自动下载到 TORCH_HOME")
    if plan.skipped_release:
        print("已忽略的 release18 非白名单文件：" + "、".join(plan.skipped_release))
    for title, items in (
        ("缺项：", plan.missing_deliverables),
        ("缺少的必要源码/清单：", plan.missing_required),
        ("错误：", plan.errors),
    ):
        if items:
            print(title)
            for item in items:
                print(f"  - {item}")
    print(f"待打包大小：{total / 1048576:.1f} MiB；目标压缩包：{ARCHIVE}")
    if dry_run:
        print("结果：--dry-run 完成，未写入任何 ZIP")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="白名单打包 GreenWise V3.1 材料（默认不打包旧视频/旧 ZIP）。")
    parser.add_argument("--dry-run", action="store_true", help="仅校验并列出缺项，不生成 ZIP")
    parser.add_argument("--video", metavar="MP4", help="新版演示视频路径（正式打包必填，dry-run 可省略）")
    args = parser.parse_args(argv)

    plan = collect_plan(args.video)
    print_report(plan, args.dry_run)
    if plan.errors or plan.missing_required:
        return 1
    if args.dry_run:
        return 0
    if plan.missing_deliverables:
        print("打包失败：仍有缺项，未生成 ZIP。", file=sys.stderr)
        return 1
    try:
        build_archive(plan)
    except Exception as exc:  # noqa: BLE001
        print(f"打包失败：{exc}", file=sys.stderr)
        return 1
    print(f"已生成：{ARCHIVE}（{ARCHIVE.stat().st_size / 1048576:.1f} MiB）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

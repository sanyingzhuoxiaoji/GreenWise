#!/usr/bin/env python3
"""Pack only reproducible sources and deliberate evaluation outputs, never user state."""

from __future__ import annotations

import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "delivery"
ARCHIVE = OUT_DIR / "GreenWise课程材料.zip"

# Files that must be present for a complete submission.
REQUIRED_FILES = [
    "README.md",
    "requirements.txt",
    "SUBMISSION_CHECKLIST.md",
    ".gitignore",
    "start.cmd",
    "index.html",
    "app.css",
    "app.js",
    "server.js",
    "keys.js",
    "agent.js",
    "chat.js",
    "environment.js",
    "exports.js",
    "memory.js",
    "vision.js",
    "weather.js",
    "safety.test.js",
    "fetch_data.py",
]

# Directories scanned by extension (only whitelisted suffixes are packed).
SCAN_DIRS = {
    "evaluation": (".py", ".js", ".json", ".txt"),
    "vision": (".py", ".js", ".json", ".txt"),
    "knowledge": (".py", ".js", ".mjs", ".json", ".txt"),
    "delivery_tools": (".py", ".js", ".json", ".txt"),
    "evaluation/fixtures": (".json", ".png", ".jpg", ".csv"),
    "eval-output": (".json", ".png", ".jpg", ".csv", ".jsonl", ".md"),
    "artifacts/vision": (".json", ".png", ".jpg", ".csv", ".npz"),
}

# Individually named artifacts; absent ones are reported and skipped.
OPTIONAL_FILES = [
    "data/split.csv",
    "data/source.json",
    "data/external.csv",
    "data/negative/sources.csv",
    "artifacts/knowledge/doc-vectors.json",
    "artifacts/knowledge/manifest.json",
    "artifacts/vision/best.pt",
    "artifacts/vision/case_library.npz",
    "artifacts/vision/ood_reference.npz",
]

# Final report/video stored at the zip root; skipped with a warning when absent.
DELIVERABLES = [
    "GreenWise项目报告.docx",
    "GreenWise演示.mp4",
]

FORBIDDEN_DIR_PARTS = {".local", ".git"}
FORBIDDEN_NAMES = {".env"}
FORBIDDEN_SUFFIXES = (
    ".key",
    ".key.tmp",
    ".pem",
    ".p12",
    ".pfx",
    ".sqlite",
    ".sqlite3",
    ".db",
    ".env",
)


def is_forbidden(relative: Path) -> bool:
    """Return True for user state, credentials, or SQLite databases."""
    parts = [part.lower() for part in relative.parts]
    if any(part in FORBIDDEN_DIR_PARTS for part in parts):
        return True
    name = relative.name.lower()
    if name in FORBIDDEN_NAMES or name.startswith(".env."):
        return True
    if any(suffix in name for suffix in (".sqlite", ".sqlite3")):
        return True
    return name.endswith(FORBIDDEN_SUFFIXES)


def collect_files() -> tuple[list[Path], list[str]]:
    """Collect whitelisted project files and warn about missing optional ones."""
    missing_required = [rel for rel in REQUIRED_FILES if not (ROOT / rel).is_file()]
    if missing_required:
        raise FileNotFoundError("缺少必需文件：" + "、".join(missing_required))

    selected: dict[str, Path] = {}
    missing_optional: list[str] = []

    def add(relative: Path) -> None:
        candidate = ROOT / relative
        if candidate.is_symlink():
            print(f"警告：跳过符号链接 {relative.as_posix()}", file=sys.stderr)
            return
        resolved = candidate.resolve()
        try:
            rel = resolved.relative_to(ROOT)
        except ValueError:
            print(f"警告：跳过项目目录之外的文件 {relative}", file=sys.stderr)
            return
        if is_forbidden(rel):
            print(f"警告：跳过禁止打包的文件 {rel.as_posix()}", file=sys.stderr)
            return
        if not resolved.is_file() or resolved.is_symlink():
            return
        selected[rel.as_posix()] = resolved

    for rel in REQUIRED_FILES:
        add(Path(rel))

    for folder, suffixes in SCAN_DIRS.items():
        directory = ROOT / folder
        if not directory.is_dir():
            continue
        for path in sorted(directory.glob("*")):
            if path.is_file() and path.suffix.lower() in suffixes:
                add(path.relative_to(ROOT))

    for rel in OPTIONAL_FILES:
        if (ROOT / rel).is_file():
            add(Path(rel))
        else:
            missing_optional.append(rel)

    return [selected[key] for key in sorted(selected)], missing_optional


def build_archive(paths: list[Path], missing_optional: list[str]) -> None:
    OUT_DIR.mkdir(exist_ok=True)
    temp_archive = ARCHIVE.with_name(ARCHIVE.name + ".tmp")
    deliverables: list[Path] = []
    for name in DELIVERABLES:
        candidate = OUT_DIR / name
        if candidate.is_file():
            deliverables.append(candidate)
        else:
            missing_optional.append(f"delivery/{name}")
            print(f"警告：缺少交付文件 delivery/{name}，压缩包中跳过", file=sys.stderr)

    try:
        with ZipFile(temp_archive, "w", ZIP_DEFLATED, compresslevel=4) as archive:
            for path in paths:
                rel = path.relative_to(ROOT).as_posix()
                stored = path.suffix.lower() in {".npz", ".pt", ".jpg", ".png"}
                archive.write(path, "GreenWise/" + rel, ZIP_STORED if stored else ZIP_DEFLATED)
            for path in deliverables:
                archive.write(path, path.name, ZIP_STORED)
        with ZipFile(temp_archive) as archive:
            if archive.testzip() is not None:
                raise RuntimeError("压缩包校验失败")
            names = archive.namelist()
            bad = [name for name in names if is_forbidden(Path(name))]
            if bad:
                raise RuntimeError("压缩包包含禁止文件：" + "、".join(bad))
        temp_archive.replace(ARCHIVE)
    finally:
        if temp_archive.exists():
            temp_archive.unlink()


def main() -> int:
    try:
        paths, missing_optional = collect_files()
        build_archive(paths, missing_optional)
    except Exception as exc:  # noqa: BLE001 - surface a concise message to the user
        print(f"打包失败：{exc}", file=sys.stderr)
        return 1

    size_mib = ARCHIVE.stat().st_size / 1048576
    print(f"已生成：{ARCHIVE}")
    print(f"文件数：{len(paths)}（另含交付文件），大小：{size_mib:.1f} MiB")
    if missing_optional:
        print("已跳过的缺失可选文件：" + "、".join(missing_optional))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

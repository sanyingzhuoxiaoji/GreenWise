#!/usr/bin/env python3
"""Restore only the PlantWild originals needed by M2_v31_final.

Reads the original local ``plantwild.zip`` and copies only the referenced
images instead of extracting the whole archive (18,542 images, ~2.6 GB):

* images listed in ``data/field_v31/field_split.csv`` (train/val/test);
* images listed in ``artifacts/experiments/M2_v31_final/cases.json``;
* images listed in ``artifacts/experiments/M2_v31_final/test_predictions.csv``;
* hard negatives listed in ``data/field_ood_dev/negatives.csv`` and
  ``data/field_ood_holdout/negatives.csv``.

The 24 Wikimedia negatives are not part of PlantWild; restore them with
``python -B evaluation/negative.py`` (add ``--verify`` to only verify existing
files).

Usage:
    python -B delivery_tools/restore_field.py --zip .cache/plantwild.zip
    python -B delivery_tools/restore_field.py --dry-run
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import stat
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

ZIP_PREFIX = "plantwild/"
PLANTWILD_PATH_PREFIX = ["data", "plantwild", "images"]
# Upstream PlantWild v1 zip frozen in fetch_field.py (CC BY-NC-ND 4.0).
PLANTWILD_SHA256 = "6fe6ca45914a453e9b4907f5c2b115fc8cb8481609bd9f8f93008dabf7aca9a3"
DEV_REL = Path("data/field_ood_dev")
HOLDOUT_REL = Path("data/field_ood_holdout")


def log(message: str) -> None:
    print(message, flush=True)


def _csv_rows(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        yield from csv.DictReader(handle)


def _posix_parts(raw: object, label: str) -> list[str]:
    if not isinstance(raw, str) or not raw:
        raise ValueError(f"{label}: 路径为空")
    if "\\" in raw or raw.startswith("/") or re.match(r"^[A-Za-z]:", raw):
        raise ValueError(f"{label}: 非法路径 {raw!r}")
    parts = raw.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise ValueError(f"{label}: 路径含空段或跳转 {raw!r}")
    return parts


def _plantwild_image_parts(raw: object, label: str) -> list[str]:
    parts = _posix_parts(raw, label)
    if parts[:3] != PLANTWILD_PATH_PREFIX or len(parts) < 4:
        raise ValueError(f"{label}: 不是 PlantWild 图像路径 {raw!r}")
    return parts


def _safe_target(base: Path, parts: list[str], label: str) -> Path:
    """Resolve a target strictly below ``base`` and reject symlinked paths."""
    base = base.resolve()
    target = base.joinpath(*parts).resolve()
    try:
        target.relative_to(base)
    except ValueError as exc:
        raise ValueError(f"{label}: 目标越出允许目录 {base}: {'/'.join(parts)}") from exc
    cursor = base
    for part in parts:
        cursor = cursor / part
        if cursor.is_symlink():
            raise ValueError(f"{label}: 拒绝写入符号链接 {cursor}")
    return target


def _load_plantwild_paths(root: Path) -> dict[str, str]:
    """Return image path -> source label for all PlantWild references."""
    found: dict[str, str] = {}

    def add(raw: object, source: str) -> None:
        parts = _plantwild_image_parts(raw, source)
        rel = "/".join(parts[2:])  # relative to data/plantwild, e.g. images/<class>/<file>
        found.setdefault(rel, source)

    split = root / "data" / "field_v31" / "field_split.csv"
    if split.is_file():
        for row in _csv_rows(split):
            add(row.get("path"), "field_v31/field_split.csv")

    cases = root / "artifacts" / "experiments" / "M2_v31_final" / "cases.json"
    if cases.is_file():
        payload = json.loads(cases.read_text(encoding="utf-8"))
        items = payload.get("items") if isinstance(payload, dict) else None
        if not isinstance(items, list):
            raise ValueError(f"{cases}: 缺少 items 列表")
        for item in items:
            if not isinstance(item, dict):
                raise ValueError(f"{cases}: items 含非对象条目")
            add(item.get("path"), "M2_v31_final/cases.json")

    test = root / "artifacts" / "experiments" / "M2_v31_final" / "test_predictions.csv"
    if test.is_file():
        for row in _csv_rows(test):
            add(row.get("path"), "M2_v31_final/test_predictions.csv")

    if not found:
        raise FileNotFoundError(
            "未找到 PlantWild 清单：需要 data/field_v31/field_split.csv 或 "
            "artifacts/experiments/M2_v31_final/{cases.json,test_predictions.csv}"
        )
    return found


def _negative_class(row: dict[str, str], label: str) -> str:
    crop = (row.get("crop") or "").strip()
    full_label = (row.get("label") or "").strip()
    if "__" not in full_label or full_label.split("__", 1)[0] != crop:
        raise ValueError(f"{label}: crop/label 不一致 {crop!r}/{full_label!r}")
    disease = full_label.split("__", 1)[1]
    base = crop.replace("_", " ")
    return base + " leaf" if disease == "healthy" else base + " " + disease.replace("_", " ")


def _load_negative_targets(root: Path) -> list[tuple[Path, str, str]]:
    """Return (absolute target, zip member, manifest label) for field negatives."""
    targets: list[tuple[Path, str, str]] = []
    for rel_dir in (DEV_REL, HOLDOUT_REL):
        manifest = root / rel_dir / "negatives.csv"
        if not manifest.is_file():
            continue
        tag = f"{rel_dir.as_posix()}/negatives.csv"
        for row in _csv_rows(manifest):
            raw = row.get("path")
            parts = _posix_parts(raw, tag)
            if parts[:3] != ["data", rel_dir.name, "images"] or len(parts) != 6:
                raise ValueError(f"{tag}: 非预期负例路径 {raw!r}")
            crop = (row.get("crop") or "").strip()
            disease = (row.get("label") or "").split("__", 1)[-1]
            if parts[3] != crop or parts[4] != disease:
                raise ValueError(f"{tag}: 负例路径与 crop/label 不一致 {raw!r}")
            cls = _negative_class(row, tag)
            filename = parts[5]
            member = f"{ZIP_PREFIX}images/{cls}/{filename}"
            target = _safe_target(root, parts, tag)
            targets.append((target, member, tag))
    return targets


def _read_classes(zf: zipfile.ZipFile) -> set[str]:
    names = set()
    for line in zf.read(f"{ZIP_PREFIX}classes.txt").decode("utf-8-sig").splitlines():
        if line.strip():
            names.add(line.strip().split(" ", 1)[1].strip())
    return names


def _zip_info(zf: zipfile.ZipFile, names: set[str], member: str, label: str) -> zipfile.ZipInfo:
    if member not in names:
        raise FileNotFoundError(f"{label}: zip 中缺少 {member}")
    info = zf.getinfo(member)
    if info.is_dir():
        raise ValueError(f"{label}: {member} 是目录")
    if stat.S_ISLNK(info.external_attr >> 16):
        raise ValueError(f"{label}: 拒绝符号链接 {member}")
    return info


def _verify_sha256(zip_path: Path) -> None:
    digest = hashlib.sha256()
    with zip_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    actual = digest.hexdigest()
    if actual != PLANTWILD_SHA256:
        raise RuntimeError(f"zip SHA-256 不匹配: {actual} != {PLANTWILD_SHA256}")
    log(f"[校验] zip SHA-256 通过: {actual}")


def _write_member(zf: zipfile.ZipFile, info: zipfile.ZipInfo, target: Path, force: bool) -> str:
    if target.exists() or target.is_symlink():
        if target.is_symlink() or not target.is_file():
            raise ValueError(f"目标不是普通文件: {target}")
        if not force and target.stat().st_size == info.file_size:
            return "skipped"
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".restore-", dir=target.parent)
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as out, zf.open(info) as src:
            shutil.copyfileobj(src, out, length=1 << 20)
        os.replace(tmp, target)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return "restored"


def restore(zip_path: Path, root: Path, out_dir: Path, *, force: bool,
            dry_run: bool, skip_sha256: bool, negatives: bool) -> dict[str, int]:
    zip_path = zip_path.resolve()
    if not zip_path.is_file():
        raise FileNotFoundError(f"缺少原始 PlantWild zip: {zip_path}")
    if not skip_sha256:
        _verify_sha256(zip_path)

    out_dir = out_dir.resolve()
    if out_dir.exists() and not out_dir.is_dir():
        raise FileExistsError(f"输出位置不是目录: {out_dir}")

    plantwild = _load_plantwild_paths(root)
    jobs: list[tuple[Path, str, str, str]] = []
    for rel, source in sorted(plantwild.items()):
        parts = rel.split("/")
        target = _safe_target(out_dir, parts, source)
        jobs.append((target, ZIP_PREFIX + rel, source, "plantwild"))

    if negatives:
        for target, member, source in _load_negative_targets(root):
            jobs.append((target, member, source, "negative"))

    counts: dict[str, int] = {}
    with zipfile.ZipFile(zip_path) as zf:
        names = set(zf.namelist())
        classes = _read_classes(zf) if any(kind == "negative" for *_, kind in jobs) else set()
        for target, member, source, kind in jobs:
            info = _zip_info(zf, names, member, source)
            if kind == "negative":
                cls = member.split("/")[2]
                if cls not in classes:
                    raise ValueError(f"{source}: zip 类别不存在 {cls!r}")
            if dry_run:
                status = "planned"
            else:
                status = _write_member(zf, info, target, force)
            counts[f"{kind}:{status}"] = counts.get(f"{kind}:{status}", 0) + 1

    return counts


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="只还原 M2_v31_final 所需的 PlantWild 原图")
    parser.add_argument("--zip", type=Path, default=ROOT / ".cache" / "plantwild.zip",
                        help="原始 PlantWild v1 zip 路径")
    parser.add_argument("--root", type=Path, default=ROOT,
                        help="项目根目录（读取清单并还原负例）")
    parser.add_argument("--out", type=Path, default=None,
                        help="PlantWild 输出目录，默认 <root>/data/plantwild")
    parser.add_argument("--force", action="store_true", help="覆盖已存在文件")
    parser.add_argument("--dry-run", action="store_true", help="只校验清单和 zip 条目，不写文件")
    parser.add_argument("--skip-sha256", action="store_true", help="跳过 zip SHA-256 校验（不推荐）")
    parser.add_argument("--no-negatives", action="store_true", help="不还原 field_ood_dev/holdout 负例")
    args = parser.parse_args(argv)

    root = args.root.resolve()
    out_dir = (args.out if args.out is not None else root / "data" / "plantwild").resolve()
    try:
        counts = restore(
            args.zip, root, out_dir,
            force=args.force, dry_run=args.dry_run,
            skip_sha256=args.skip_sha256, negatives=not args.no_negatives,
        )
    except Exception as exc:  # noqa: BLE001 - surface a concise message to the user
        print(f"还原失败：{exc}", file=sys.stderr)
        return 1

    mode = "预检" if args.dry_run else "完成"
    log(f"[还原] {mode}：{out_dir}")
    for key in sorted(counts):
        log(f"  {key}: {counts[key]}")
    log("提示：24 张 Wikimedia 普通负例不属于 PlantWild，请用 evaluation/negative.py 获取或校验。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

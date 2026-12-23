#!/usr/bin/env python3
"""Prepare PlantWild v1 for GreenWise's V3 natural-field experiment.

This script deliberately does NOT touch PlantVillage artifacts or the existing
``data/full_*`` / ``data/split.csv`` files.  It downloads the official v1 zip
(CC BY-NC-ND 4.0), extracts it under ``data/plantwild/``, and builds the frozen
six-crop / 26-class candidate manifest used by V3 development.

Outputs (all under data/, ignored by Git):
  data/plantwild/                  original images + official metadata
  data/field_classes.json          26 selected classes (20 diseases + 6 leaves)
  data/field_split.csv             path,label,split
  data/field_metadata.csv          provenance, hashes and grouping details
  data/field_excluded.csv          excluded rows and reasons
  data/field_external.csv          existing PlantDoc tomato subset mapped to V3
  data/field_source.json           source, license, split and audit statistics
  .cache/field_review/             contact sheets for manual review

Usage:
  python fetch_field.py                 # download + extract + freeze
  python fetch_field.py --no-download   # reuse .cache/plantwild.zip
  python fetch_field.py --resplit       # reuse extracted images/metadata
  python fetch_field.py --v31           # build data/field_v31/ from frozen data/field_*
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

import fetch_data as fd

ROOT = fd.ROOT
DATA_DIR = ROOT / "data"
FIELD_DIR = DATA_DIR / "plantwild"
CACHE_DIR = ROOT / ".cache"
ZIP_PATH = CACHE_DIR / "plantwild.zip"
REVIEW_DIR = CACHE_DIR / "field_review"

CLASSES_JSON = DATA_DIR / "field_classes.json"
SPLIT_CSV = DATA_DIR / "field_split.csv"
META_CSV = DATA_DIR / "field_metadata.csv"
EXCLUDED_CSV = DATA_DIR / "field_excluded.csv"
EXTERNAL_CSV = DATA_DIR / "field_external.csv"
SOURCE_JSON = DATA_DIR / "field_source.json"
V31_DIR = DATA_DIR / "field_v31"

SEED = 42
DHASH_THRESHOLD = 5
CONFLICT_REASON = "cross_label_dhash_near_duplicate"
PLANTWILD_DATASET = "uqtwei2/PlantWild"
PLANTWILD_REVISION = "main"
PLANTWILD_URL = (
    "https://hf-mirror.com/datasets/uqtwei2/PlantWild/resolve/main/plantwild.zip"
)
PLANTWILD_FALLBACK_URL = (
    "https://huggingface.co/datasets/uqtwei2/PlantWild/resolve/main/plantwild.zip"
)
PLANTWILD_SHA256 = "6fe6ca45914a453e9b4907f5c2b115fc8cb8481609bd9f8f93008dabf7aca9a3"
PLANTWILD_LICENSE = "CC BY-NC-ND 4.0"
PLANTWILD_LICENSE_URL = "https://creativecommons.org/licenses/by-nc-nd/4.0/"

# Selected six crops: 3-5 diseases each + one verified "leaf" control.
# canonical code -> (PlantWild class name, crop, crop_zh, disease, disease_zh, zh)
CLASS_INFO = {
    "tomato__early_blight": ("tomato early blight", "tomato", "番茄", "early_blight", "早疫病", "番茄早疫病"),
    "tomato__late_blight": ("tomato late blight", "tomato", "番茄", "late_blight", "晚疫病", "番茄晚疫病"),
    "tomato__septoria_leaf_spot": ("tomato septoria leaf spot", "tomato", "番茄", "septoria_leaf_spot", "斑枯病", "番茄斑枯病"),
    "tomato__bacterial_leaf_spot": ("tomato bacterial leaf spot", "tomato", "番茄", "bacterial_leaf_spot", "细菌性叶斑病", "番茄细菌性叶斑病"),
    "tomato__leaf_mold": ("tomato leaf mold", "tomato", "番茄", "leaf_mold", "叶霉病", "番茄叶霉病"),
    "tomato__healthy": ("tomato leaf", "tomato", "番茄", "healthy", "健康", "番茄健康叶片"),
    "apple__scab": ("apple scab", "apple", "苹果", "scab", "黑星病", "苹果黑星病"),
    "apple__rust": ("apple rust", "apple", "苹果", "rust", "锈病", "苹果锈病"),
    "apple__mosaic_virus": ("apple mosaic virus", "apple", "苹果", "mosaic_virus", "花叶病毒病", "苹果花叶病毒病"),
    "apple__healthy": ("apple leaf", "apple", "苹果", "healthy", "健康", "苹果健康叶片"),
    "corn__gray_leaf_spot": ("corn gray leaf spot", "corn", "玉米", "gray_leaf_spot", "灰斑病", "玉米灰斑病"),
    "corn__northern_leaf_blight": ("corn northern leaf blight", "corn", "玉米", "northern_leaf_blight", "大斑病", "玉米大斑病"),
    "corn__rust": ("corn rust", "corn", "玉米", "rust", "锈病", "玉米锈病"),
    "corn__healthy": ("corn leaf", "corn", "玉米", "healthy", "健康", "玉米健康叶片"),
    "grape__black_rot": ("grape black rot", "grape", "葡萄", "black_rot", "黑腐病", "葡萄黑腐病"),
    "grape__downy_mildew": ("grape downy mildew", "grape", "葡萄", "downy_mildew", "霜霉病", "葡萄霜霉病"),
    "grape__leaf_spot": ("grape leaf spot", "grape", "葡萄", "leaf_spot", "叶斑病", "葡萄叶斑病"),
    "grape__healthy": ("grape leaf", "grape", "葡萄", "healthy", "健康", "葡萄健康叶片"),
    "cucumber__angular_leaf_spot": ("cucumber angular leaf spot", "cucumber", "黄瓜", "angular_leaf_spot", "角斑病", "黄瓜角斑病"),
    "cucumber__bacterial_wilt": ("cucumber bacterial wilt", "cucumber", "黄瓜", "bacterial_wilt", "细菌性萎蔫病", "黄瓜细菌性萎蔫病"),
    "cucumber__powdery_mildew": ("cucumber powdery mildew", "cucumber", "黄瓜", "powdery_mildew", "白粉病", "黄瓜白粉病"),
    "cucumber__healthy": ("cucumber leaf", "cucumber", "黄瓜", "healthy", "健康", "黄瓜健康叶片"),
    "bean__halo_blight": ("bean halo blight", "bean", "菜豆", "halo_blight", "晕疫病", "菜豆晕疫病"),
    "bean__mosaic_virus": ("bean mosaic virus", "bean", "菜豆", "mosaic_virus", "花叶病毒病", "菜豆花叶病毒病"),
    "bean__rust": ("bean rust", "bean", "菜豆", "rust", "锈病", "菜豆锈病"),
    "bean__healthy": ("bean leaf", "bean", "菜豆", "healthy", "健康", "菜豆健康叶片"),
}
NAME_TO_CODE = {v[0]: k for k, v in CLASS_INFO.items()}
SELECTED_NAMES = set(NAME_TO_CODE)
SPLIT_FROM_MODE = {0: "test", 1: "train", 2: "val"}
SPLIT_PRIORITY = {"test": 0, "val": 1, "train": 2}
MIN_SPLIT = {"train": 60, "val": 10, "test": 20}

# Existing PlantDoc tomato subset -> V3 canonical codes (only overlapping labels).
PLANTDOC_TO_FIELD = {
    "tomato__bacterial_spot": "tomato__bacterial_leaf_spot",
    "tomato__early_blight": "tomato__early_blight",
    "tomato__late_blight": "tomato__late_blight",
    "tomato__leaf_mold": "tomato__leaf_mold",
    "tomato__septoria_leaf_spot": "tomato__septoria_leaf_spot",
    "tomato__healthy": "tomato__healthy",
}


def log(msg: str) -> None:
    print(msg, flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_zip(no_download: bool) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if ZIP_PATH.is_file() and ZIP_PATH.stat().st_size == 2708493416:
        log(f"[下载] 复用已有 {ZIP_PATH} ({ZIP_PATH.stat().st_size} bytes)")
        return
    if no_download:
        raise FileNotFoundError(f"缺少 {ZIP_PATH}，且指定了 --no-download")
    log(f"[下载] 开始下载 PlantWild v1 -> {ZIP_PATH} (2.7GB，可断点续传)")
    curl = shutil.which("curl")
    if curl:
        cmd = [curl, "-L", "--fail", "--retry", "5", "-C", "-", "-o", str(ZIP_PATH), PLANTWILD_URL]
        subprocess.run(cmd, check=True)
    else:
        req = urllib.request.Request(PLANTWILD_URL, headers={"User-Agent": "greenwise-field/1.0"})
        with urllib.request.urlopen(req, timeout=120) as response, open(ZIP_PATH, "wb") as out:
            shutil.copyfileobj(response, out, length=1 << 20)


def verify_zip() -> None:
    if not ZIP_PATH.is_file():
        raise FileNotFoundError(ZIP_PATH)
    actual = sha256_file(ZIP_PATH)
    if actual != PLANTWILD_SHA256:
        raise RuntimeError(f"PlantWild zip SHA-256 不匹配: {actual} != {PLANTWILD_SHA256}")
    log(f"[校验] zip SHA-256 通过: {actual}")


def extract_zip() -> None:
    FIELD_DIR.mkdir(parents=True, exist_ok=True)
    marker = FIELD_DIR / ".extracted"
    if marker.is_file() and marker.read_text(encoding="utf-8").strip() == PLANTWILD_SHA256:
        log(f"[解压] 已存在 {FIELD_DIR}，跳过")
        return
    log(f"[解压] {ZIP_PATH} -> {DATA_DIR} (仅 plantwild/)")
    t0 = time.time()
    with zipfile.ZipFile(ZIP_PATH) as zf:
        members = [m for m in zf.infolist() if m.filename.startswith("plantwild/")]
        for i, member in enumerate(members, 1):
            if member.is_dir():
                continue
            rel = member.filename[len("plantwild/"):]
            if not rel or rel.startswith("__MACOSX/") or ".." in Path(rel).parts:
                continue
            dst = FIELD_DIR / rel
            if dst.is_file() and dst.stat().st_size == member.file_size:
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member) as src, open(dst, "wb") as out:
                shutil.copyfileobj(src, out, length=1 << 20)
            if i % 3000 == 0:
                log(f"  解压 {i}/{len(members)}")
    marker.write_text(PLANTWILD_SHA256 + "\n", encoding="utf-8")
    log(f"[解压] 完成，耗时 {time.time()-t0:.0f}s")


def read_classes() -> dict[int, str]:
    path = FIELD_DIR / "classes.txt"
    classes: dict[int, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        cid, name = line.split(" ", 1)
        classes[int(cid)] = name.strip()
    return classes


def read_official_split() -> dict[str, tuple[int, int]]:
    """Return rel image path -> (class_id, mode). mode: 0 test, 1 train, 2 val."""
    path = FIELD_DIR / "trainval.txt"
    rows: dict[str, tuple[int, int]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or "=" not in line:
            continue
        rel, cid, mode = line.rsplit("=", 2)
        rows[rel.replace("\\", "/")] = (int(cid), int(mode))
    return rows


def read_url_map() -> dict[str, str]:
    path = FIELD_DIR / "url_record.json"
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    out: dict[str, str] = {}

    def add(key, value):
        if isinstance(key, str) and isinstance(value, str) and value.strip():
            k = key.replace("\\", "/")
            for prefix in ("plantwild/images/", "images/", "plantwild/"):
                if k.startswith(prefix):
                    k = k[len(prefix):]
            out[k] = value.strip()

    if isinstance(data, dict):
        for k, v in data.items():
            if isinstance(v, str):
                add(k, v)
            elif isinstance(v, dict):
                url = v.get("url") or v.get("link") or v.get("source")
                add(k, url)
            elif isinstance(v, list):
                for item in v:
                    if isinstance(item, str):
                        add(k, item)
                    elif isinstance(item, dict):
                        add(k, item.get("url") or item.get("link"))
    elif isinstance(data, list):
        for item in data:
            if not isinstance(item, dict):
                continue
            key = item.get("path") or item.get("image") or item.get("file") or item.get("name")
            url = item.get("url") or item.get("link") or item.get("source")
            add(key, url)
    return out


def zip_fingerprints() -> dict[str, tuple[int, int]]:
    """Map rel image path -> (crc32, uncompressed size)."""
    out: dict[str, tuple[int, int]] = {}
    with zipfile.ZipFile(ZIP_PATH) as zf:
        for info in zf.infolist():
            if info.is_dir() or not info.filename.startswith("plantwild/images/"):
                continue
            rel = info.filename[len("plantwild/images/"):]
            out[rel] = (int(info.CRC), int(info.file_size))
    return out


def image_hashes(path: Path) -> tuple[str, str, tuple[int, int]]:
    data = path.read_bytes()
    md5 = hashlib.md5(data).hexdigest()
    dhash = f"{fd.dhash64_bytes(data):016x}"
    with Image.open(path) as img:
        img.verify()
    with Image.open(path) as img:
        width, height = img.size
    return md5, dhash, (width, height)


def build_external() -> list[dict]:
    src = DATA_DIR / "full_external.csv"
    if not src.is_file():
        return []
    df = pd.read_csv(src)
    rows = []
    for r in df.itertuples(index=False):
        label = PLANTDOC_TO_FIELD.get(str(r.label))
        if not label:
            continue
        p = Path(str(r.path))
        if (ROOT / p).is_file():
            rows.append({"path": str(r.path).replace("\\", "/"), "label": label})
    return rows


def write_contact_sheets(meta: pd.DataFrame, n_per_class: int = 15) -> None:
    REVIEW_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.RandomState(SEED)
    cols = 5
    for code, group in meta.groupby("label"):
        sample = group.iloc[rng.permutation(len(group))[: min(n_per_class, len(group))]]
        thumbs = []
        for r in sample.itertuples(index=False):
            try:
                with Image.open(ROOT / r.path) as img:
                    thumbs.append((img.convert("RGB"), f"{r.split} | {Path(r.source_path).name}"))
            except Exception:
                continue
        if not thumbs:
            continue
        cell_w, cell_h, label_h = 180, 140, 20
        rows = (len(thumbs) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * cell_w, rows * (cell_h + label_h)), "white")
        from PIL import ImageDraw

        draw = ImageDraw.Draw(sheet)
        for idx, (img, caption) in enumerate(thumbs):
            img.thumbnail((cell_w - 4, cell_h - 4))
            x = (idx % cols) * cell_w
            y = (idx // cols) * (cell_h + label_h)
            sheet.paste(img, (x + (cell_w - img.width) // 2, y + (cell_h - img.height) // 2))
            draw.text((x + 3, y + cell_h + 2), caption[:28], fill="black")
        sheet.save(REVIEW_DIR / f"{code}.jpg", quality=85)
    log(f"[人工抽查] 联系表已生成: {REVIEW_DIR}")


def _rel_posix(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()


def _read_frozen_csv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"缺少冻结清单: {path}")
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def _is_v31_output(out_dir: Path) -> bool:
    source = out_dir / "field_source.json"
    if not source.is_file():
        return False
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return False
    return isinstance(payload, dict) and payload.get("manifest") == "field_v31"


def build_v31(root: Path = ROOT, data_dir: Path | None = None, out_dir: Path | None = None) -> dict:
    """Build data/field_v31/ from frozen field manifests only (no download/extract).

    Isolation policy:
      * every cross-label dHash <= DHASH_THRESHOLD pair isolates both endpoints;
      * all other rows keep their frozen split and labels;
      * external rows are matched against the original full frozen metadata,
        never only against the retained subset.
    """
    root = Path(root)
    data_dir = Path(data_dir) if data_dir is not None else root / "data"
    out_dir = Path(out_dir) if out_dir is not None else data_dir / "field_v31"
    if out_dir.exists():
        if not out_dir.is_dir():
            raise FileExistsError(f"{out_dir} 已存在且不是目录，拒绝覆盖")
        if any(out_dir.iterdir()) and not _is_v31_output(out_dir):
            raise FileExistsError(
                f"{out_dir} 已存在且不是 V3.1 产物（缺少 manifest=field_v31 的 field_source.json），拒绝覆盖"
            )

    meta = _read_frozen_csv(data_dir / "field_metadata.csv")
    split = _read_frozen_csv(data_dir / "field_split.csv")
    excluded = _read_frozen_csv(data_dir / "field_excluded.csv")
    external = _read_frozen_csv(data_dir / "field_external.csv")
    classes_text = (data_dir / "field_classes.json").read_text(encoding="utf-8")
    classes_payload = json.loads(classes_text)
    base_source_path = data_dir / "field_source.json"
    base_source = json.loads(base_source_path.read_text(encoding="utf-8")) if base_source_path.is_file() else {}

    meta_required = {
        "path", "label", "split", "dhash", "md5", "group_id", "split_source",
        "zip_crc32", "zip_size", "official_split",
    }
    missing = sorted(meta_required - set(meta.columns))
    if missing:
        raise ValueError(f"field_metadata.csv 缺少列: {missing}")
    if set(split.columns) != {"path", "label", "split"}:
        raise ValueError(f"field_split.csv 列不匹配: {list(split.columns)}")
    if meta["path"].duplicated().any() or split["path"].duplicated().any():
        raise ValueError("冻结清单存在重复 path")
    if set(meta["path"]) != set(split["path"]):
        raise ValueError("field_metadata.csv 与 field_split.csv 的 path 集合不一致")
    merged = meta[["path", "label", "split"]].merge(
        split, on="path", how="left", suffixes=("_meta", "_split"), validate="one_to_one"
    )
    if not ((merged["label_meta"] == merged["label_split"]) & (merged["split_meta"] == merged["split_split"])).all():
        raise ValueError("field_metadata.csv 与 field_split.csv 的 label/split 不一致")

    class_codes = [str(c["code"]) for c in classes_payload.get("classes", [])]
    unknown = sorted(set(meta["label"]) - set(class_codes))
    if unknown:
        raise ValueError(f"field_metadata.csv 含未定义类别: {unknown}")

    paths = meta["path"].tolist()
    labels = meta["label"].tolist()
    splits = meta["split"].tolist()
    md5s = meta["md5"].tolist()
    hashes = np.array([int(str(h), 16) for h in meta["dhash"]], dtype=np.uint64)

    # 1) Global cross-label dHash near pairs over the original frozen set.
    conflict_rows = []
    for i in range(len(meta) - 1):
        dist = fd._popcount64(hashes[i + 1:] ^ hashes[i])
        for off in np.nonzero(dist <= DHASH_THRESHOLD)[0]:
            j = i + 1 + int(off)
            if labels[i] == labels[j]:
                continue
            if paths[i] <= paths[j]:
                a, b = i, j
            else:
                a, b = j, i
            distance = int(dist[off])
            conflict_rows.append({
                "path_a": paths[a],
                "label_a": labels[a],
                "split_a": splits[a],
                "path_b": paths[b],
                "label_b": labels[b],
                "split_b": splits[b],
                "dhash_distance": distance,
                "exact_md5": bool(md5s[a] == md5s[b]),
                "cross_split": bool(splits[a] != splits[b]),
                "reason": CONFLICT_REASON,
            })
    conflict_rows.sort(key=lambda r: (r["path_a"], r["path_b"]))

    isolated_matches: dict[str, list[dict]] = defaultdict(list)
    for c in conflict_rows:
        for side, other in (("a", "b"), ("b", "a")):
            isolated_matches[c[f"path_{side}"]].append({
                "path": c[f"path_{other}"],
                "label": c[f"label_{other}"],
                "split": c[f"split_{other}"],
                "distance": c["dhash_distance"],
                "exact": c["exact_md5"],
            })

    meta_by_path = meta.set_index("path")
    field_isolated_rows = []
    for path in sorted(isolated_matches):
        row = meta_by_path.loc[path]
        matches = sorted(isolated_matches[path], key=lambda m: m["path"])
        field_isolated_rows.append({
            "scope": "field",
            "path": path,
            "label": str(row["label"]),
            "split": str(row["split"]),
            "reason": CONFLICT_REASON,
            "n_matches": len(matches),
            "matched_paths": ";".join(m["path"] for m in matches),
            "matched_labels": ";".join(m["label"] for m in matches),
            "matched_splits": ";".join(m["split"] for m in matches),
            "min_dhash_distance": min(m["distance"] for m in matches),
            "exact_md5": any(m["exact"] for m in matches),
            "cross_split": any(m["split"] != str(row["split"]) for m in matches),
        })

    isolated_field_paths = set(isolated_matches)
    retained_meta = meta[~meta["path"].isin(isolated_field_paths)].reset_index(drop=True)
    retained_paths = set(retained_meta["path"])
    overlap = retained_paths & isolated_field_paths
    if overlap:
        raise RuntimeError(f"保留集与隔离表存在交叉: {len(overlap)}")
    cross_label_near_retained = sum(
        1 for c in conflict_rows if c["path_a"] in retained_paths and c["path_b"] in retained_paths
    )
    if cross_label_near_retained:
        raise RuntimeError(f"保留集仍有跨标签近重复: {cross_label_near_retained}")

    # 2) Record new field exclusions alongside the frozen excluded rows.
    new_excluded = [
        {
            "source_path": r["path"],
            "label": r["label"],
            "reason": r["reason"],
            "detail": f"{r['n_matches']} cross-label match(es): {r['matched_paths']}",
        }
        for r in field_isolated_rows
    ]
    excluded_out = pd.concat(
        [excluded, pd.DataFrame(new_excluded, columns=list(excluded.columns))], ignore_index=True
    )

    # 3) External: compare all rows against the ORIGINAL full frozen metadata.
    external_keep_idx = []
    external_isolated_rows = []
    for idx, row in external.iterrows():
        ext_path = str(row["path"])
        ext_label = str(row["label"])
        image_path = Path(ext_path)
        if not image_path.is_absolute():
            image_path = root / image_path
        if not image_path.is_file():
            raise FileNotFoundError(f"外部图片不存在: {image_path}")
        md5, dhash, _ = image_hashes(image_path)
        dist = fd._popcount64(hashes ^ np.uint64(int(dhash, 16)))
        near = set(int(i) for i in np.nonzero(dist <= DHASH_THRESHOLD)[0])
        exact = {i for i, m in enumerate(md5s) if m == md5}
        idxs = sorted(near | exact)
        if not idxs:
            external_keep_idx.append(idx)
            continue
        matches = sorted(
            (
                {
                    "path": paths[i],
                    "label": labels[i],
                    "split": splits[i],
                    "distance": int(dist[i]),
                    "exact": bool(md5s[i] == md5),
                }
                for i in idxs
            ),
            key=lambda m: (m["path"], m["label"]),
        )
        exact_any = any(m["exact"] for m in matches)
        external_isolated_rows.append({
            "scope": "external",
            "path": ext_path,
            "label": ext_label,
            "split": "",
            "reason": "external_exact_duplicate" if exact_any else "external_dhash_near_duplicate",
            "n_matches": len(matches),
            "matched_paths": ";".join(m["path"] for m in matches),
            "matched_labels": ";".join(m["label"] for m in matches),
            "matched_splits": ";".join(m["split"] for m in matches),
            "min_dhash_distance": min(m["distance"] for m in matches),
            "exact_md5": exact_any,
            "cross_split": False,
        })
    external_kept = external.loc[external_keep_idx].reset_index(drop=True)
    if len(external_kept) + len(external_isolated_rows) != len(external):
        raise RuntimeError("外部清单数量不守恒")

    # 4) Audit tables and leakage checks.
    conflict_cols = [
        "path_a", "label_a", "split_a", "path_b", "label_b", "split_b",
        "dhash_distance", "exact_md5", "cross_split", "reason",
    ]
    audit_cols = [
        "scope", "path", "label", "split", "reason", "n_matches",
        "matched_paths", "matched_labels", "matched_splits",
        "min_dhash_distance", "exact_md5", "cross_split",
    ]
    audit_rows = field_isolated_rows + external_isolated_rows

    groups_leak = int((retained_meta.groupby("group_id")["split"].nunique() > 1).sum())
    md5_leaks = int((retained_meta.groupby(["label", "md5"])["split"].nunique() > 1).sum())
    fp_leaks = int((retained_meta.groupby(["zip_crc32", "zip_size"])["split"].nunique() > 1).sum())

    counts = retained_meta.groupby(["label", "split"]).size().unstack(fill_value=0)
    for s in ("train", "val", "test"):
        if s not in counts:
            counts[s] = 0
    counts = counts[["train", "val", "test"]]
    counts_by_class_split = {
        str(label): {s: int(row[s]) for s in ("train", "val", "test")}
        for label, row in counts.iterrows()
    }
    totals_by_split = {s: int((retained_meta["split"] == s).sum()) for s in ("train", "val", "test")}
    split_source_counts = {
        str(k): int(v) for k, v in retained_meta["split_source"].value_counts().sort_index().items()
    }

    iso_field_df = pd.DataFrame(field_isolated_rows, columns=audit_cols)
    iso_all_df = pd.DataFrame(audit_rows, columns=audit_cols)
    isolated_by_class = (
        {str(k): int(v) for k, v in iso_field_df["label"].value_counts().sort_index().items()}
        if len(iso_field_df) else {}
    )
    isolated_by_split = (
        {str(k): int(v) for k, v in iso_field_df["split"].value_counts().sort_index().items()}
        if len(iso_field_df) else {}
    )
    isolated_external_by_class = (
        {str(k): int(v) for k, v in iso_all_df[iso_all_df["scope"] == "external"]["label"].value_counts().sort_index().items()}
        if len(iso_all_df) else {}
    )
    pair_counts = defaultdict(int)
    for c in conflict_rows:
        pair_counts["|".join(sorted((c["label_a"], c["label_b"])))] += 1
    isolated_pairs_by_class_pair = {k: int(pair_counts[k]) for k in sorted(pair_counts)}

    excluded_by_reason = {
        str(k): int(v) for k, v in excluded_out["reason"].value_counts().sort_index().items()
    }
    external_excl_by_reason = {
        str(k): int(v) for k, v in pd.Series([r["reason"] for r in external_isolated_rows], dtype=object).value_counts().sort_index().items()
    } if external_isolated_rows else {}
    external_labels = {
        str(k): int(v) for k, v in external_kept["label"].value_counts().sort_index().items()
    } if len(external_kept) else {}
    external_excl_labels = (
        {str(k): int(v) for k, v in pd.Series([r["label"] for r in external_isolated_rows], dtype=object).value_counts().sort_index().items()}
        if external_isolated_rows else {}
    )

    source = {
        "dataset": base_source.get("dataset", classes_payload.get("dataset", "PlantWild v1")),
        "version": base_source.get("version", "v1"),
        "revision": base_source.get("revision", PLANTWILD_REVISION),
        "url": base_source.get("url", "https://huggingface.co/datasets/uqtwei2/PlantWild"),
        "mirror_url": base_source.get("mirror_url", "https://hf-mirror.com/datasets/uqtwei2/PlantWild"),
        "license": classes_payload.get("license", base_source.get("license", PLANTWILD_LICENSE)),
        "license_url": classes_payload.get("license_url", base_source.get("license_url", PLANTWILD_LICENSE_URL)),
        "zip_sha256": base_source.get("zip_sha256", PLANTWILD_SHA256),
        "zip_size_bytes": base_source.get("zip_size_bytes", 2708493416),
        "seed": classes_payload.get("seed", base_source.get("seed", SEED)),
        "manifest": "field_v31",
        "manifest_version": "v3.1",
        "generated_from": {
            "metadata": _rel_posix(data_dir / "field_metadata.csv", root),
            "split": _rel_posix(data_dir / "field_split.csv", root),
            "classes": _rel_posix(data_dir / "field_classes.json", root),
            "excluded": _rel_posix(data_dir / "field_excluded.csv", root),
            "external": _rel_posix(data_dir / "field_external.csv", root),
        },
        "dhash_threshold": DHASH_THRESHOLD,
        "selected_classes": len(class_codes),
        "class_codes": sorted(class_codes),
        "selected_crops": sorted({
            str(c.get("crop")) for c in classes_payload.get("classes", []) if c.get("crop")
        }),
        "n_images_original": int(len(meta)),
        "n_images_kept": int(len(retained_meta)),
        "n_images_isolated": int(len(field_isolated_rows)),
        "n_excluded_original": int(len(excluded)),
        "n_excluded": int(len(excluded_out)),
        "excluded_by_reason": excluded_by_reason,
        "counts_by_class_split": counts_by_class_split,
        "totals_by_split": totals_by_split,
        "split_source_counts": split_source_counts,
        "audit": {
            "conflicts_path": _rel_posix(out_dir / "field_conflicts.csv", root),
            "isolated_path": _rel_posix(out_dir / "field_isolated.csv", root),
            "reason": CONFLICT_REASON,
            "n_conflict_pairs": int(len(conflict_rows)),
            "n_conflict_pairs_cross_split": int(sum(1 for c in conflict_rows if c["cross_split"])),
            "n_isolated_images": int(len(field_isolated_rows)),
            "n_isolated_external": int(len(external_isolated_rows)),
            "n_isolated_total": int(len(audit_rows)),
            "isolated_by_class": isolated_by_class,
            "isolated_by_split": isolated_by_split,
            "isolated_pairs_by_class_pair": isolated_pairs_by_class_pair,
            "isolated_external_by_class": isolated_external_by_class,
            "label_changes": 0,
            "policy": (
                "Both endpoints of every cross-label dHash<=5 pair are isolated; "
                "all other rows keep their frozen split and labels; "
                "external rows are matched against the original full frozen metadata."
            ),
        },
        "leakage_checks": {
            "groups_spanning_multiple_splits": groups_leak,
            "md5_cross_split_within_class": md5_leaks,
            "zip_fingerprint_cross_split": fp_leaks,
            "cross_label_dhash_near_pairs_original": int(len(conflict_rows)),
            "cross_label_dhash_near_pairs_retained": int(cross_label_near_retained),
            "cross_label_dhash_pairs_cross_split_original": int(
                sum(1 for c in conflict_rows if c["cross_split"])
            ),
            "retained_isolated_overlap": int(len(overlap)),
            "external_near_duplicates_kept": 0,
            "unresolved_label_conflicts": 0,
        },
        "external": {
            "path": _rel_posix(out_dir / "field_external.csv", root),
            "source": "existing " + _rel_posix(data_dir / "field_external.csv", root),
            "baseline": "original frozen " + _rel_posix(data_dir / "field_metadata.csv", root) + f" (all {len(meta)} rows)",
            "n_original": int(len(external)),
            "n": int(len(external_kept)),
            "n_excluded": int(len(external_isolated_rows)),
            "excluded_by_reason": external_excl_by_reason,
            "labels": external_labels,
            "excluded_labels": external_excl_labels,
        },
        "notes": [
            "PlantWild v1 is a web-sourced dataset; it is not uniform field photography.",
            "CC BY-NC-ND 4.0: keep attribution; do not redistribute modified originals in the course package.",
            "V3.1 isolates both endpoints of every global cross-label dHash<=5 pair and external near-duplicates; original frozen manifests are unchanged.",
            "All other rows keep their frozen split; small classes are recorded as-is and never rebalanced to satisfy old targets.",
            "External rows were compared against the original full frozen metadata, not only the retained subset.",
        ],
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "field_classes.json").write_text(classes_text, encoding="utf-8")
    retained_meta.to_csv(out_dir / "field_metadata.csv", index=False, encoding="utf-8")
    retained_meta[["path", "label", "split"]].to_csv(out_dir / "field_split.csv", index=False, encoding="utf-8")
    excluded_out.to_csv(out_dir / "field_excluded.csv", index=False, encoding="utf-8")
    external_kept.to_csv(out_dir / "field_external.csv", index=False, encoding="utf-8")
    pd.DataFrame(conflict_rows, columns=conflict_cols).to_csv(
        out_dir / "field_conflicts.csv", index=False, encoding="utf-8"
    )
    pd.DataFrame(audit_rows, columns=audit_cols).to_csv(
        out_dir / "field_isolated.csv", index=False, encoding="utf-8"
    )
    (out_dir / "field_source.json").write_text(
        json.dumps(source, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    log(
        f"[V3.1] 保留 {len(retained_meta)} 张，隔离原图 {len(field_isolated_rows)} 张，"
        f"冲突 {len(conflict_rows)} 对（跨划分 {source['audit']['n_conflict_pairs_cross_split']}），"
        f"外部 {len(external_kept)}/{len(external)} 张"
    )
    log(f"[V3.1] 输出: {out_dir}")
    return source


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Prepare PlantWild v1 for GreenWise V3")
    ap.add_argument("--no-download", action="store_true", help="不下载，使用已有 .cache/plantwild.zip")
    ap.add_argument("--resplit", action="store_true", help="复用已解压图片，仅重建清单")
    ap.add_argument("--skip-contact-sheets", action="store_true")
    ap.add_argument(
        "--v31",
        action="store_true",
        help="仅用现有冻结 data/field_* 生成 data/field_v31/（不下载/解压，不修改原清单）",
    )
    args = ap.parse_args(argv)

    if args.v31:
        build_v31()
        return 0

    if not args.resplit:
        download_zip(args.no_download)
        verify_zip()
        extract_zip()
    else:
        if not FIELD_DIR.is_dir():
            raise FileNotFoundError(FIELD_DIR)

    classes = read_classes()
    official = read_official_split()
    urls = read_url_map()
    fps = zip_fingerprints() if ZIP_PATH.is_file() else {}

    rows = []
    excluded = []
    for rel, (cid, mode) in official.items():
        name = classes.get(cid)
        if name not in SELECTED_NAMES:
            continue
        code = NAME_TO_CODE[name]
        abs_path = FIELD_DIR / "images" / rel
        if not abs_path.is_file():
            excluded.append({"source_path": f"data/plantwild/images/{rel}", "label": code, "reason": "missing_image", "detail": ""})
            continue
        try:
            md5, dhash, (width, height) = image_hashes(abs_path)
        except Exception as exc:  # noqa: BLE001
            excluded.append({"source_path": f"data/plantwild/images/{rel}", "label": code, "reason": "decode_failed", "detail": str(exc)})
            continue
        if width * height > 25_000_000:
            excluded.append({"source_path": f"data/plantwild/images/{rel}", "label": code, "reason": "resolution_too_large", "detail": f"{width}x{height}"})
            continue
        crop, crop_zh, disease, disease_zh, zh = CLASS_INFO[code][1:]
        fp = fps.get(rel, (0, 0))
        rows.append({
            "path": f"data/plantwild/images/{rel}",
            "label": code,
            "source_path": rel,
            "source_class_id": cid,
            "source_class": name,
            "official_split": SPLIT_FROM_MODE.get(mode, "train"),
            "zip_crc32": f"{fp[0]:08x}",
            "zip_size": fp[1],
            "md5": md5,
            "dhash": dhash,
            "width": width,
            "height": height,
            "url": urls.get(rel, ""),
            "crop": crop,
            "crop_zh": crop_zh,
            "disease": disease,
            "disease_zh": disease_zh,
            "zh": zh,
        })

    meta = pd.DataFrame(rows)
    if meta.empty:
        raise RuntimeError("未找到任何候选图片")

    # 1) ZIP fingerprint conflicts: any fingerprint shared by different labels
    #    is an unresolved label conflict and is excluded as a group.
    fp_groups = defaultdict(list)
    for i, r in meta.iterrows():
        if r["zip_size"] > 0:
            fp_groups[(r["zip_crc32"], r["zip_size"])].append(i)
    drop_fp_conflict = set()
    for key, idxs in fp_groups.items():
        if len({meta.at[i, "label"] for i in idxs}) > 1:
            drop_fp_conflict.update(idxs)
    for i in sorted(drop_fp_conflict):
        r = meta.loc[i]
        excluded.append({"source_path": r["path"], "label": r["label"], "reason": "zip_fingerprint_label_conflict", "detail": f"{r['zip_crc32']}:{r['zip_size']}"})
    meta = meta.drop(index=sorted(drop_fp_conflict)).reset_index(drop=True)

    # 2) URL conflicts and same-label URL duplicates.
    url_groups = defaultdict(list)
    for i, r in meta.iterrows():
        if r["url"]:
            url_groups[r["url"]].append(i)
    drop_url_conflict = set()
    url_same_label_groups = 0
    for url, idxs in url_groups.items():
        if len(idxs) < 2:
            continue
        labels = {meta.at[i, "label"] for i in idxs}
        if len(labels) > 1:
            drop_url_conflict.update(idxs)
        else:
            # Same label + same source page: keep images together and union
            # them in the grouping step; do not silently drop them.
            url_same_label_groups += 1
    for i in sorted(drop_url_conflict):
        r = meta.loc[i]
        excluded.append({"source_path": r["path"], "label": r["label"], "reason": "url_label_conflict", "detail": r["url"]})
    meta = meta.drop(index=sorted(drop_url_conflict)).reset_index(drop=True)

    # 3) Same-label ZIP fingerprint duplicates: keep one representative, with
    #    official test > val > train priority.
    fp_groups = defaultdict(list)
    for i, r in meta.iterrows():
        if r["zip_size"] > 0:
            fp_groups[(r["zip_crc32"], r["zip_size"])].append(i)
    drop_fp_dup = set()
    for key, idxs in fp_groups.items():
        if len(idxs) < 2:
            continue
        keep = min(idxs, key=lambda i: (SPLIT_PRIORITY.get(meta.at[i, "official_split"], 9), meta.at[i, "source_path"]))
        drop_fp_dup.update(set(idxs) - {keep})
    for i in sorted(drop_fp_dup):
        r = meta.loc[i]
        excluded.append({"source_path": r["path"], "label": r["label"], "reason": "duplicate_zip_fingerprint", "detail": f"{r['zip_crc32']}:{r['zip_size']}"})
    meta = meta.drop(index=sorted(drop_fp_dup)).reset_index(drop=True)

    # 4) Group dHash near-duplicates within each class (Hamming <= 5) and
    #    assign the whole group to the highest-priority official split. This
    #    preserves test/val when possible and prevents split leakage.
    meta["group_id"] = -1
    meta["split"] = meta["official_split"]
    meta["split_source"] = "official"
    next_gid = 0
    cross_label_near = 0
    hashes = np.array([int(h, 16) for h in meta["dhash"]], dtype=np.uint64)
    for code, g in meta.groupby("label"):
        idxs = g.index.to_numpy()
        uf = fd.UnionFind(len(idxs))
        local_by_idx = {int(idx): pos for pos, idx in enumerate(idxs)}
        for a in range(len(idxs)):
            d = fd._popcount64(hashes[idxs[a]] ^ hashes[idxs[a + 1:]] )
            for b in np.nonzero(d <= DHASH_THRESHOLD)[0]:
                uf.union(a, int(a + 1 + b))
        # Same-label images from one source page are grouped as well.
        by_url = defaultdict(list)
        for idx in idxs:
            url = meta.at[idx, "url"]
            if url:
                by_url[url].append(local_by_idx[int(idx)])
        for local_group in by_url.values():
            for local in local_group[1:]:
                uf.union(local_group[0], local)
        roots = [uf.find(a) for a in range(len(idxs))]
        root_to_local = {}
        for local, root in enumerate(roots):
            root_to_local.setdefault(root, []).append(local)
        for local_group in root_to_local.values():
            group_idxs = idxs[local_group]
            # Choose the highest-priority split among members.
            split = min((meta.at[i, "official_split"] for i in group_idxs), key=lambda s: SPLIT_PRIORITY.get(s, 9))
            for i in group_idxs:
                meta.at[i, "group_id"] = next_gid
                meta.at[i, "split"] = split
                if split != meta.at[i, "official_split"]:
                    meta.at[i, "split_source"] = "group_priority"
            next_gid += 1
    # Count cross-label dHash near pairs as an audit warning (not excluded).
    for code_a in sorted(meta["label"].unique()):
        idx_a = meta.index[meta["label"] == code_a].to_numpy()
        for code_b in sorted(meta["label"].unique()):
            if code_b <= code_a:
                continue
            idx_b = meta.index[meta["label"] == code_b].to_numpy()
            for i in idx_a:
                d = fd._popcount64(hashes[idx_b] ^ hashes[i])
                cross_label_near += int((d <= DHASH_THRESHOLD).sum())

    # 5) Small-class handling: preserve test first, then val, and only borrow
    #    whole train groups when a class is below the 60/10/20 target.
    rebalanced = []
    rng = np.random.RandomState(SEED)
    for code in sorted(meta["label"].unique()):
        g = meta[meta["label"] == code]
        counts = g["split"].value_counts().to_dict()
        deficits = {s: max(0, MIN_SPLIT[s] - counts.get(s, 0)) for s in ("train", "val", "test")}
        if not any(deficits.values()):
            continue
        train_groups = list(g[g["split"] == "train"].groupby("group_id"))
        order = rng.permutation(len(train_groups))
        train_groups = [train_groups[i] for i in order]
        for target in ("val", "test"):
            need = deficits[target]
            if need <= 0:
                continue
            moved = 0
            for gid, group in train_groups:
                if moved >= need:
                    break
                if not (meta.loc[group.index, "split"] == "train").all():
                    continue
                # Do not starve train below its minimum.
                if counts.get("train", 0) - len(group) < MIN_SPLIT["train"]:
                    continue
                meta.loc[group.index, "split"] = target
                meta.loc[group.index, "split_source"] = f"rebalanced_train_to_{target}"
                counts["train"] = counts.get("train", 0) - len(group)
                counts[target] = counts.get(target, 0) + len(group)
                moved += len(group)
                rebalanced.append({"label": code, "group_id": int(gid), "target": target, "n": int(len(group))})
            if moved < need:
                log(f"[小类] {code} {target} 目标 {MIN_SPLIT[target]}，仍差 {need-moved}")

    meta = meta.sort_values(["split", "label", "path"]).reset_index(drop=True)

    # 6) Write frozen outputs.
    classes_payload = {
        "dataset": "PlantWild v1",
        "license": PLANTWILD_LICENSE,
        "license_url": PLANTWILD_LICENSE_URL,
        "seed": SEED,
        "classes": [
            {
                "code": code,
                "zh": CLASS_INFO[code][5],
                "crop": CLASS_INFO[code][1],
                "crop_zh": CLASS_INFO[code][2],
                "disease": CLASS_INFO[code][3],
                "disease_zh": CLASS_INFO[code][4],
                "plantwild_class": CLASS_INFO[code][0],
                "kind": "healthy" if CLASS_INFO[code][3] == "healthy" else "disease",
            }
            for code in sorted(CLASS_INFO)
        ],
    }
    CLASSES_JSON.write_text(json.dumps(classes_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    meta[["path", "label", "split"]].to_csv(SPLIT_CSV, index=False, encoding="utf-8")
    meta_cols = [
        "path", "label", "split", "crop", "crop_zh", "disease", "disease_zh", "zh",
        "source_path", "source_class_id", "source_class", "official_split", "split_source",
        "group_id", "zip_crc32", "zip_size", "md5", "dhash", "width", "height", "url",
    ]
    meta[meta_cols].to_csv(META_CSV, index=False, encoding="utf-8")
    pd.DataFrame(excluded, columns=["source_path", "label", "reason", "detail"]).to_csv(EXCLUDED_CSV, index=False, encoding="utf-8")

    external_rows = build_external()
    pd.DataFrame(external_rows, columns=["path", "label"]).to_csv(EXTERNAL_CSV, index=False, encoding="utf-8")

    counts = meta.groupby(["label", "split"]).size().unstack(fill_value=0)
    for s in ("train", "val", "test"):
        if s not in counts:
            counts[s] = 0
    counts = counts[["train", "val", "test"]]
    leak_groups = int((meta.groupby("group_id")["split"].nunique() > 1).sum())
    md5_leaks = int((meta.groupby(["label", "md5"])["split"].nunique() > 1).sum())
    fp_leaks = int((meta.groupby(["zip_crc32", "zip_size"])["split"].nunique() > 1).sum())
    source = {
        "dataset": PLANTWILD_DATASET,
        "version": "v1",
        "revision": PLANTWILD_REVISION,
        "url": "https://huggingface.co/datasets/uqtwei2/PlantWild",
        "mirror_url": "https://hf-mirror.com/datasets/uqtwei2/PlantWild",
        "license": PLANTWILD_LICENSE,
        "license_url": PLANTWILD_LICENSE_URL,
        "zip_sha256": PLANTWILD_SHA256,
        "zip_size_bytes": 2708493416,
        "seed": SEED,
        "dhash_threshold": DHASH_THRESHOLD,
        "selected_classes": len(CLASS_INFO),
        "selected_crops": sorted({v[1] for v in CLASS_INFO.values()}),
        "n_images_kept": int(len(meta)),
        "n_excluded": int(len(excluded)),
        "excluded_by_reason": pd.Series([e["reason"] for e in excluded], dtype=object).value_counts().to_dict() if excluded else {},
        "counts_by_class_split": counts.to_dict(orient="index"),
        "totals_by_split": {s: int((meta["split"] == s).sum()) for s in ("train", "val", "test")},
        "split_source_counts": meta["split_source"].value_counts().to_dict(),
        "url_same_label_groups": int(url_same_label_groups),
        "rebalanced_groups": rebalanced,
        "leakage_checks": {
            "groups_spanning_multiple_splits": leak_groups,
            "md5_cross_split_within_class": md5_leaks,
            "zip_fingerprint_cross_split": fp_leaks,
            "cross_label_dhash_near_pairs": int(cross_label_near),
            "unresolved_label_conflicts": 0,
        },
        "external": {
            "path": "data/field_external.csv",
            "source": "PlantDoc tomato subset (existing data/full_external.csv mapping)",
            "n": len(external_rows),
            "labels": pd.Series([r["label"] for r in external_rows]).value_counts().to_dict() if external_rows else {},
        },
        "notes": [
            "PlantWild v1 is a web-sourced dataset; it is not uniform field photography.",
            "CC BY-NC-ND 4.0: keep attribution; do not redistribute modified originals in the course package.",
            "Exact ZIP-fingerprint or URL label conflicts are excluded, not relabelled.",
            "dHash groups are assigned to one split (test > val > train) to prevent leakage.",
        ],
    }
    SOURCE_JSON.write_text(json.dumps(source, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if not args.skip_contact_sheets:
        write_contact_sheets(meta)

    log(f"[完成] 保留 {len(meta)} 张，排除 {len(excluded)} 张，类别 {meta['label'].nunique()}")
    log(f"[完成] 划分: {source['totals_by_split']}")
    log(f"[完成] 泄漏检查: {source['leakage_checks']}")
    log(f"[完成] 输出: {CLASSES_JSON}, {SPLIT_CSV}, {META_CSV}, {EXCLUDED_CSV}, {EXTERNAL_CSV}, {SOURCE_JSON}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

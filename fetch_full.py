#!/usr/bin/env python3
"""Prepare the full PlantVillage RGB dataset (38 classes, ~54.3k images) for
GreenWise's multi-crop ResNet18 classifier.

Source: Hugging Face dataset ``geraldmc/plantvillage-full`` (Parquet
re-release of the upstream PlantVillage ``raw/color`` images, 256x256 RGB
JPEG), pinned to revision f808f2706d3ce50ce14652d2b6863d3cc30cf9c4.

Outputs (all under data/, nothing from the tomato pipeline is touched):
  data/plantvillage/<code>/<uuid>.jpg   54,304 RGB JPEG images
  data/full_classes.json                38 canonical classes + Chinese names
  data/full_split.csv                   path,label,split (seed 42, 70/15/15)
  data/full_metadata.csv                path,label,split,crop,class_label,
                                        leaf_id,leaf_grouped,group_id,md5,dhash
  data/full_source.json                 sources, license, counts, split,
                                        grouping method, leakage checks

Usage:
  python fetch_full.py            # download + extract + group + split
  python fetch_full.py --resplit  # reuse cached metadata/images/hashes
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import sys
import time
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

import fetch_data as fd  # reuse endpoint probe, HTTP helpers, dHash/UnionFind

ROOT = fd.ROOT
DATA_DIR = ROOT / "data"
IMG_DIR = DATA_DIR / "plantvillage"
SPLIT_CSV = DATA_DIR / "full_split.csv"
META_CSV = DATA_DIR / "full_metadata.csv"
CLASSES_JSON = DATA_DIR / "full_classes.json"
SOURCE_JSON = DATA_DIR / "full_source.json"
EXTERNAL_CSV = DATA_DIR / "external.csv"
FULL_EXTERNAL_CSV = DATA_DIR / "full_external.csv"
CACHE_DIR = ROOT / ".cache"
PARQUET_DIR = CACHE_DIR / "full_parquet"
PARTS_DIR = CACHE_DIR / "full_parts"
META_CACHE = CACHE_DIR / "full_metadata_raw.csv"
HASH_CACHE = CACHE_DIR / "full_hashes.csv"

SEED = fd.SEED
DATASET_ID = fd.DATASET_ID
DATASET_REVISION = fd.DATASET_REVISION
SHARD_SIZES = fd.SHARD_SIZES
PARQUET_PATH = fd.PARQUET_PATH
ENDPOINTS = ["https://hf-mirror.com", "https://huggingface.co"]
CHUNK_SIZE = 16 << 20
DOWNLOAD_WORKERS = 8
META_COLS = ["class_label", "host", "split", "leaf_id", "leaf_grouped", "image.path"]
DHASH_THRESHOLD = fd.DHASH_THRESHOLD  # 5

# --------------------------------------------------------------------------
# 38 PlantVillage classes -> canonical code + Chinese names
# (code, crop_zh, disease_zh); crop/disease strings come from class_label.
# --------------------------------------------------------------------------
CLASS_INFO = {
    "Apple___Apple_scab": ("apple__apple_scab", "苹果", "黑星病"),
    "Apple___Black_rot": ("apple__black_rot", "苹果", "黑腐病"),
    "Apple___Cedar_apple_rust": ("apple__cedar_apple_rust", "苹果", "雪松苹果锈病"),
    "Apple___healthy": ("apple__healthy", "苹果", "健康"),
    "Blueberry___healthy": ("blueberry__healthy", "蓝莓", "健康"),
    "Cherry_(including_sour)___Powdery_mildew": (
        "cherry__powdery_mildew", "樱桃", "白粉病"),
    "Cherry_(including_sour)___healthy": ("cherry__healthy", "樱桃", "健康"),
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": (
        "corn__cercospora_gray_leaf_spot", "玉米", "灰斑病（尾孢叶斑病）"),
    "Corn_(maize)___Common_rust_": ("corn__common_rust", "玉米", "普通锈病"),
    "Corn_(maize)___Northern_Leaf_Blight": ("corn__northern_leaf_blight", "玉米", "大斑病"),
    "Corn_(maize)___healthy": ("corn__healthy", "玉米", "健康"),
    "Grape___Black_rot": ("grape__black_rot", "葡萄", "黑腐病"),
    "Grape___Esca_(Black_Measles)": ("grape__esca_black_measles", "葡萄", "埃斯卡病（黑麻疹病）"),
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": (
        "grape__leaf_blight_isariopsis", "葡萄", "叶枯病（拟尾孢叶斑病）"),
    "Grape___healthy": ("grape__healthy", "葡萄", "健康"),
    "Orange___Haunglongbing_(Citrus_greening)": (
        "orange__huanglongbing", "橙子", "黄龙病（柑橘黄龙病）"),
    "Peach___Bacterial_spot": ("peach__bacterial_spot", "桃", "细菌性斑点病"),
    "Peach___healthy": ("peach__healthy", "桃", "健康"),
    "Pepper,_bell___Bacterial_spot": ("pepper_bell__bacterial_spot", "甜椒", "细菌性斑点病"),
    "Pepper,_bell___healthy": ("pepper_bell__healthy", "甜椒", "健康"),
    "Potato___Early_blight": ("potato__early_blight", "马铃薯", "早疫病"),
    "Potato___Late_blight": ("potato__late_blight", "马铃薯", "晚疫病"),
    "Potato___healthy": ("potato__healthy", "马铃薯", "健康"),
    "Raspberry___healthy": ("raspberry__healthy", "树莓", "健康"),
    "Soybean___healthy": ("soybean__healthy", "大豆", "健康"),
    "Squash___Powdery_mildew": ("squash__powdery_mildew", "南瓜", "白粉病"),
    "Strawberry___Leaf_scorch": ("strawberry__leaf_scorch", "草莓", "叶焦病"),
    "Strawberry___healthy": ("strawberry__healthy", "草莓", "健康"),
    "Tomato___Bacterial_spot": ("tomato__bacterial_spot", "番茄", "细菌性斑点病"),
    "Tomato___Early_blight": ("tomato__early_blight", "番茄", "早疫病"),
    "Tomato___Late_blight": ("tomato__late_blight", "番茄", "晚疫病"),
    "Tomato___Leaf_Mold": ("tomato__leaf_mold", "番茄", "叶霉病"),
    "Tomato___Septoria_leaf_spot": ("tomato__septoria_leaf_spot", "番茄", "斑枯病（壳针孢叶斑病）"),
    "Tomato___Spider_mites Two-spotted_spider_mite": (
        "tomato__spider_mites", "番茄", "二斑叶螨（红蜘蛛）"),
    "Tomato___Target_Spot": ("tomato__target_spot", "番茄", "靶斑病"),
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": (
        "tomato__yellow_leaf_curl_virus", "番茄", "黄化曲叶病毒病"),
    "Tomato___Tomato_mosaic_virus": ("tomato__mosaic_virus", "番茄", "花叶病毒病"),
    "Tomato___healthy": ("tomato__healthy", "番茄", "健康"),
}
CODE_TO_CLASS = {v[0]: k for k, v in CLASS_INFO.items()}


def log(msg: str) -> None:
    print(msg, flush=True)


# --------------------------------------------------------------------------
# Download the two Parquet shards (parallel HTTP Range chunks, resumable)
# --------------------------------------------------------------------------
def _download_part(urls: list[str], start: int, end: int, dst: Path, attempts: int = 6) -> Path:
    expected = end - start + 1
    if dst.exists() and dst.stat().st_size == expected:
        return dst
    tmp = dst.with_suffix(".part.tmp")
    last_err = None
    for a in range(attempts):
        url = urls[a % len(urls)]
        try:
            req = urllib.request.Request(
                url,
                headers={
                    "Range": f"bytes={start}-{end}",
                    "User-Agent": "greenwise-fetch/1.0",
                },
            )
            with urllib.request.urlopen(req, timeout=120) as r:
                if r.status not in (200, 206):
                    raise RuntimeError(f"HTTP {r.status}")
                data = r.read()
            if len(data) != expected:
                raise RuntimeError(f"short read {len(data)} != {expected}")
            tmp.write_bytes(data)
            os.replace(tmp, dst)
            return dst
        except Exception as e:  # noqa: BLE001
            last_err = e
            time.sleep(min(2 ** a, 15))
    raise RuntimeError(f"chunk {dst.name} failed after {attempts} attempts: {last_err}")


def download_shard(endpoint: str, shard: int) -> Path:
    dst = PARQUET_DIR / f"{shard:04d}.parquet"
    size = SHARD_SIZES[shard]
    if dst.exists() and dst.stat().st_size == size:
        log(f"  shard {shard}: cached ({size} bytes)")
        return dst
    urls = []
    for ep in [endpoint] + [e for e in ENDPOINTS if e != endpoint]:
        urls.append(fd.shard_url(ep, shard))
    # Also try the explicit revision URL on huggingface.co (mirror rejects rev paths).
    urls.append(
        f"https://huggingface.co/datasets/{DATASET_ID}/resolve/{DATASET_REVISION}/"
        f"{PARQUET_PATH.format(shard=shard)}"
    )
    part_dir = PARTS_DIR / f"shard{shard}"
    part_dir.mkdir(parents=True, exist_ok=True)
    chunks = []
    for idx, start in enumerate(range(0, size, CHUNK_SIZE)):
        end = min(start + CHUNK_SIZE - 1, size - 1)
        chunks.append((idx, start, end, part_dir / f"part_{idx:04d}"))
    log(f"  shard {shard}: downloading {size/1e6:.1f}MB in {len(chunks)} chunks "
        f"({DOWNLOAD_WORKERS} workers) from {endpoint}")
    t0 = time.time()
    done = 0
    with ThreadPoolExecutor(max_workers=DOWNLOAD_WORKERS) as ex:
        futs = {
            ex.submit(_download_part, urls, start, end, p): (idx, start, end, p)
            for idx, start, end, p in chunks
        }
        for fut in as_completed(futs):
            _, _, _, p = futs[fut]
            fut.result()
            done += 1
            if done % 4 == 0 or done == len(chunks):
                log(f"  shard {shard}: {done}/{len(chunks)} chunks "
                    f"({done * CHUNK_SIZE / 1e6:.0f}MB) elapsed {time.time()-t0:.0f}s")
    tmp = dst.with_suffix(".parquet.tmp")
    with open(tmp, "wb") as out:
        for _, _, _, p in chunks:
            with open(p, "rb") as f:
                while True:
                    buf = f.read(8 << 20)
                    if not buf:
                        break
                    out.write(buf)
    os.replace(tmp, dst)
    actual = dst.stat().st_size
    if actual != size:
        raise RuntimeError(f"shard {shard} size mismatch: {actual} != {size}")
    with open(dst, "rb") as f:
        head = f.read(4)
        f.seek(-4, os.SEEK_END)
        tail = f.read(4)
    if head != b"PAR1" or tail != b"PAR1":
        raise RuntimeError(f"shard {shard} is not a valid parquet file")
    for _, _, _, p in chunks:
        p.unlink(missing_ok=True)
    log(f"  shard {shard}: assembled {actual} bytes in {time.time()-t0:.0f}s")
    return dst


def ensure_parquet(endpoint: str) -> dict[int, Path]:
    PARQUET_DIR.mkdir(parents=True, exist_ok=True)
    return {s: download_shard(endpoint, s) for s in sorted(SHARD_SIZES)}


# --------------------------------------------------------------------------
# Metadata
# --------------------------------------------------------------------------
def read_metadata(parquet_paths: dict[int, Path]) -> pd.DataFrame:
    import pyarrow.parquet as pq

    frames = []
    for shard, path in parquet_paths.items():
        pf = pq.ParquetFile(path)
        md = pf.metadata
        start = 0
        for rg in range(md.num_row_groups):
            t = pf.read_row_group(rg, columns=META_COLS)
            df = t.to_pandas()
            df["image_path"] = df["image"].apply(lambda x: x["path"])
            df = df.drop(columns=["image"])
            df["shard"] = shard
            df["row_group"] = rg
            df["row_in_shard"] = start + np.arange(len(df))
            start += len(df)
            frames.append(df)
        log(f"  metadata shard {shard}: {start} rows, {md.num_row_groups} row groups")
    meta = pd.concat(frames, ignore_index=True)
    meta["class_label"] = meta["class_label"].astype(str)
    meta["leaf_id"] = meta["leaf_id"].astype(str)
    meta["leaf_grouped"] = meta["leaf_grouped"].astype(bool)
    unknown = sorted(set(meta["class_label"]) - set(CLASS_INFO))
    if unknown:
        raise RuntimeError(f"Unknown class labels not in CLASS_INFO: {unknown}")
    missing = sorted(set(CLASS_INFO) - set(meta["class_label"]))
    if missing:
        raise RuntimeError(f"Expected classes absent from parquet: {missing}")
    meta["label"] = meta["class_label"].map(lambda c: CLASS_INFO[c][0])
    meta["crop"] = meta["host"].astype(str)
    return meta


# --------------------------------------------------------------------------
# Image paths + extraction
# --------------------------------------------------------------------------
_UUID_RE = re.compile(r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$")


def _stem_for(image_path: str) -> str:
    base = os.path.basename(image_path.replace("\\", "/"))
    stem = base.split("___", 1)[0] if "___" in base else ""
    if _UUID_RE.match(stem):
        return stem.lower()
    # Rows whose upstream filename has no UUID prefix (1,192 Corn common-rust
    # images) get a deterministic UUIDv5 so every output is <uuid>.jpg.
    return str(uuid.uuid5(uuid.NAMESPACE_URL, "plantvillage:" + image_path))


def assign_paths(meta: pd.DataFrame) -> pd.DataFrame:
    meta = meta.copy().reset_index(drop=True)
    stems = meta["image_path"].map(_stem_for)
    # Collision-safe within class: deterministic UUIDv5 fallback for colliding rows.
    dup = stems.duplicated(keep=False)
    if dup.any():
        log(f"  filename stem collisions: {int(dup.sum())} rows -> uuid5 fallback")
        fallback = meta["image_path"].map(
            lambda p: str(uuid.uuid5(uuid.NAMESPACE_URL, "plantvillage-dup:" + p))
        )
        stems = stems.where(~dup, fallback)
    meta["stem"] = stems
    meta["path"] = [
        f"data/plantvillage/{lab}/{stem}.jpg"
        for lab, stem in zip(meta["label"], meta["stem"])
    ]
    if meta["path"].duplicated().any():
        raise RuntimeError("duplicate output image paths")
    meta["abs_path"] = meta["path"].map(lambda p: ROOT / p)
    return meta


def extract_images(parquet_paths: dict[int, Path], meta: pd.DataFrame) -> None:
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    IMG_DIR.mkdir(parents=True, exist_ok=True)
    for code in sorted(meta["label"].unique()):
        (IMG_DIR / code).mkdir(parents=True, exist_ok=True)
    present = meta["abs_path"].map(lambda p: p.exists() and p.stat().st_size > 0)
    log(f"  images already present: {int(present.sum())}/{len(meta)}")
    todo = meta[~present].copy()
    if todo.empty:
        return
    by_srg: dict[tuple[int, int], dict[int, Path]] = {}
    for row in todo.itertuples(index=False):
        by_srg.setdefault((int(row.shard), int(row.row_group)), {})[int(row.row_in_shard)] = row.abs_path
    t0 = time.time()
    total_todo = len(todo)
    written = 0
    for shard in sorted({k[0] for k in by_srg}):
        pf = pq.ParquetFile(parquet_paths[shard])
        md = pf.metadata
        for rg in sorted(k[1] for k in by_srg if k[0] == shard):
            start = sum(md.row_group(i).num_rows for i in range(rg))
            t = pf.read_row_group(rg, columns=["image"])
            img_col = t.column("image")
            bytes_col = pc.struct_field(img_col, "bytes").to_pylist()
            items = sorted(by_srg[(shard, rg)].items())
            payload = []
            for row_in_shard, dst in items:
                data = bytes_col[row_in_shard - start]
                if not data:
                    raise RuntimeError(f"empty image bytes for {dst.name}")
                payload.append((dst, bytes(data)))

            def _write(item):
                dst, data = item
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(data)

            with ThreadPoolExecutor(max_workers=4) as ex:
                list(ex.map(_write, payload))
            written += len(items)
            log(f"  shard {shard} rg {rg}: wrote {len(items)} images "
                f"({written}/{total_todo}) elapsed {time.time()-t0:.0f}s")
    missing = meta[~meta["abs_path"].map(lambda p: p.exists() and p.stat().st_size > 0)]
    if len(missing):
        raise RuntimeError(f"{len(missing)} images missing after extraction")


# --------------------------------------------------------------------------
# Hashing, grouping, splitting
# --------------------------------------------------------------------------
def compute_hashes(meta: pd.DataFrame) -> pd.DataFrame:
    meta = meta.reset_index(drop=True)
    n = len(meta)
    cache = None
    if HASH_CACHE.exists():
        try:
            cdf = pd.read_csv(HASH_CACHE)
            if len(cdf) == n:
                cmap = dict(zip(cdf["path"], zip(cdf["md5"], cdf["dhash"])))
                if all(p in cmap for p in meta["path"]):
                    cache = cmap
        except Exception:  # noqa: BLE001
            cache = None
    if cache is not None:
        md5s = [cache[p][0] for p in meta["path"]]
        dh = [cache[p][1] for p in meta["path"]]
        log(f"  loaded {n} cached hashes from {HASH_CACHE.name}")
    else:
        t0 = time.time()
        md5s = [None] * n
        dh = [None] * n

        def _one(i_path):
            i, p = i_path
            data = Path(p).read_bytes()
            return i, hashlib.md5(data).hexdigest(), f"{fd.dhash64_bytes(data):016x}"

        with ThreadPoolExecutor(max_workers=8) as ex:
            for k, (i, m, d) in enumerate(
                ex.map(_one, enumerate(meta["abs_path"])), 1
            ):
                md5s[i] = m
                dh[i] = d
                if k % 5000 == 0 or k == n:
                    log(f"  hashed {k}/{n} images elapsed {time.time()-t0:.0f}s")
        pd.DataFrame({"path": meta["path"], "md5": md5s, "dhash": dh}).to_csv(
            HASH_CACHE, index=False, encoding="utf-8"
        )
    meta = meta.copy()
    meta["md5"] = md5s
    meta["dhash"] = dh
    return meta


def build_groups(meta: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    meta = meta.reset_index(drop=True)
    n = len(meta)
    hashes = np.array([int(h, 16) for h in meta["dhash"]], dtype=np.uint64)
    real = meta["leaf_grouped"].to_numpy(dtype=bool) & (meta["leaf_id"].str.len().to_numpy() > 0)
    uf = fd.UnionFind(n)

    # 1) real leaf_id groups (only where leaf_grouped=True)
    sub = meta[real]
    real_leaf_groups = 0
    for _, idx in sub.groupby(["label", "leaf_id"]).groups.items():
        idx = [meta.index.get_loc(i) for i in idx]
        real_leaf_groups += 1
        for j in idx[1:]:
            uf.union(idx[0], j)

    # 2) exact MD5 duplicates within class (all rows)
    exact_pairs = 0
    for _, idx in meta.groupby(["label", "md5"]).groups.items():
        idx = [meta.index.get_loc(i) for i in idx]
        if len(idx) > 1:
            exact_pairs += len(idx) - 1
        for j in idx[1:]:
            uf.union(idx[0], j)

    # 3) near-duplicate dHash pairs (Hamming <= 5) within class, for rows
    #    lacking a real leaf_id (compared against all rows in the class so an
    #    ungrouped near-duplicate can never leak away from a grouped leaf).
    near_pairs = 0
    for lab, g in meta.groupby("label"):
        all_idx = g.index.to_numpy()
        miss_local = np.nonzero(~real[all_idx])[0]
        if len(miss_local) == 0:
            continue
        h_all = hashes[all_idx]
        real_all = real[all_idx]
        for li in miss_local:
            i = all_idx[li]
            d = fd._popcount64(h_all ^ hashes[i])
            # d == 0 means identical dHash with different MD5; it is still a
            # near-duplicate and must be merged. Self is excluded by the li
            # index filter below.
            mask = d <= DHASH_THRESHOLD
            # avoid double work among two missing rows: only j > i
            mask &= (np.arange(len(all_idx)) > li) | real_all
            js = np.nonzero(mask)[0]
            for lj in js:
                uf.union(int(i), int(all_idx[lj]))
                near_pairs += 1

    roots = [uf.find(i) for i in range(n)]
    root_to_gid = {}
    gids = []
    for r in roots:
        if r not in root_to_gid:
            root_to_gid[r] = len(root_to_gid)
        gids.append(root_to_gid[r])
    meta = meta.copy()
    meta["group_id"] = gids

    uniq, sizes = np.unique(gids, return_counts=True)
    info = {
        "method": (
            "Primary grouping uses the upstream real leaf_id from the Parquet "
            "re-release where leaf_grouped=True (all images of one physical leaf "
            "stay together). Rows without a real leaf_id (leaf_grouped=False, "
            "synthetic per-image leaf_id) are merged within each class by exact "
            f"MD5 duplicates and 64-bit dHash Hamming distance <= {DHASH_THRESHOLD} "
            "against all rows of the class (union-find), so near-duplicates never "
            "cross train/val/test. Groups are then stratified 70/15/15 per class "
            f"with seed {SEED}; no group spans more than one split."
        ),
        "dhash_threshold": DHASH_THRESHOLD,
        "rows_with_real_leaf_id": int(real.sum()),
        "rows_without_real_leaf_id": int((~real).sum()),
        "upstream_leaf_ids": int(real_leaf_groups),
        "exact_md5_duplicate_pairs_merged": int(exact_pairs),
        "near_duplicate_pairs_merged": int(near_pairs),
        "total_groups": int(len(uniq)),
        "largest_group_size": int(sizes.max()),
        "note": (
            "leaf_id in full_metadata.csv is the source column (synthetic per-image "
            "ids for leaf_grouped=False rows); only leaf_grouped=True ids are used "
            "for leaf grouping. Missing rows are grouped by MD5 + dHash<=5."
        ),
    }
    return meta, info


def assign_split(meta: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.RandomState(seed)
    ratios = {"train": 0.70, "val": 0.15, "test": 0.15}
    split_col = np.empty(len(meta), dtype=object)
    for code in sorted(meta["label"].unique()):
        g = meta[meta["label"] == code]
        gids = g["group_id"].to_numpy()
        uniq, sizes = np.unique(gids, return_counts=True)
        items = list(zip(uniq.tolist(), sizes.tolist()))
        order = rng.permutation(len(items))
        items = [items[i] for i in order]
        counts = {k: 0 for k in ratios}
        total = int(sizes.sum())
        targets = {k: ratios[k] * total for k in ratios}
        gsplit = {}
        for gid, size in items:
            deficit = {k: targets[k] - counts[k] for k in ratios}
            best = max(ratios, key=lambda k: (deficit[k], ratios[k]))
            counts[best] += size
            gsplit[gid] = best
        split_col[g.index.to_numpy()] = [gsplit[gid] for gid in gids]
    meta = meta.copy()
    meta["split"] = split_col
    return meta


# --------------------------------------------------------------------------
# Outputs + validation
# --------------------------------------------------------------------------
def build_classes_payload(meta: pd.DataFrame) -> dict:
    classes = []
    for class_label in sorted(CLASS_INFO, key=lambda c: CLASS_INFO[c][0]):
        code, crop_zh, disease_zh = CLASS_INFO[class_label]
        crop_raw, disease = class_label.split("___", 1)
        crop = crop_raw.replace("_", " ")
        disease = disease.rstrip("_")
        zh = f"{crop_zh}{disease_zh}"
        classes.append({
            "code": code,
            "zh": zh,
            "crop": crop,
            "crop_zh": crop_zh,
            "disease": disease,
            "disease_zh": disease_zh,
        })
    return {"classes": classes}


def write_outputs(meta: pd.DataFrame, grouping_info: dict, endpoint: str) -> dict:
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # full_split.csv
    out = meta[["path", "label", "split"]].sort_values(["split", "label", "path"])
    out.to_csv(SPLIT_CSV, index=False, encoding="utf-8", lineterminator="\n")

    # full_metadata.csv
    meta_cols = [
        "path", "label", "split", "crop", "class_label",
        "leaf_id", "leaf_grouped", "group_id", "md5", "dhash",
    ]
    meta_out = meta[meta_cols].sort_values(["split", "label", "path"])
    meta_out.to_csv(META_CSV, index=False, encoding="utf-8", lineterminator="\n")

    # full_classes.json
    classes_payload = build_classes_payload(meta)
    CLASSES_JSON.write_text(
        json.dumps(classes_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    codes = sorted(meta["label"].unique())
    counts = (
        meta.groupby(["label", "split"]).size().unstack(fill_value=0)
        .reindex(codes).reindex(columns=["train", "val", "test"], fill_value=0)
    )
    groups = (
        meta.groupby(["label", "split"])["group_id"].nunique().unstack(fill_value=0)
        .reindex(codes).reindex(columns=["train", "val", "test"], fill_value=0)
    )
    split_per_group = meta.groupby("group_id")["split"].nunique()
    leak_groups = int((split_per_group > 1).sum())
    split_per_md5 = meta.groupby(["label", "md5"])["split"].nunique()
    md5_leaks = int((split_per_md5 > 1).sum())
    real = meta["leaf_grouped"].astype(bool) & (meta["leaf_id"].astype(str).str.len() > 0)
    real_by_class = meta.assign(_real=real).groupby("label")["_real"].agg(["sum", "count"])

    source = {
        "dataset": "PlantVillage RGB full (38 classes)",
        "n_images": int(len(meta)),
        "n_classes": int(meta["label"].nunique()),
        "sources": [
            {
                "role": "primary image + metadata source (Parquet re-release)",
                "hf_dataset": DATASET_ID,
                "revision": DATASET_REVISION,
                "url": f"https://huggingface.co/datasets/{DATASET_ID}",
                "mirror_url": f"https://hf-mirror.com/datasets/{DATASET_ID}",
                "endpoint_used": endpoint,
                "parquet_files": [
                    PARQUET_PATH.format(shard=s) for s in sorted(SHARD_SIZES)
                ],
                "shard_sizes_bytes": {str(s): int(v) for s, v in sorted(SHARD_SIZES.items())},
                "image_format": "256x256 RGB JPEG (identical to upstream raw/color)",
                "license": "CC0-1.0 (re-release); upstream PlantVillage CC-BY-SA-3.0",
            },
            {
                "role": "original upstream dataset",
                "repo": f"https://github.com/{fd.UPSTREAM_REPO}",
                "commit": fd.UPSTREAM_COMMIT,
                "paper": "Mohanty, Hughes, Salathé (2016), Using Deep Learning for Image-Based Plant Disease Detection, Frontiers in Plant Science",
            },
        ],
        "acquisition": (
            "Full download of the two Parquet shards (855,116,934 bytes) via parallel "
            "HTTP Range chunks into .cache/full_parquet, then local extraction of every "
            "image row; metadata columns read for all rows."
        ),
        "files": {
            "images_dir": "data/plantvillage/<code>/<uuid>.jpg",
            "n_images": int(len(meta)),
            "total_image_bytes": int(sum((ROOT / p).stat().st_size for p in meta["path"])),
            "split_csv": "data/full_split.csv",
            "metadata_csv": "data/full_metadata.csv",
            "classes_json": "data/full_classes.json",
        },
        "class_mapping": {code: class_label for class_label, (code, _, _) in sorted(
            CLASS_INFO.items(), key=lambda kv: kv[1][0]
        )},
        "counts_by_class": {c: int((meta["label"] == c).sum()) for c in codes},
        "classes": [
            {**entry, "count": int((meta["label"] == entry["code"]).sum())}
            for entry in classes_payload["classes"]
        ],
        "split": {
            "seed": SEED,
            "ratios": {"train": 0.70, "val": 0.15, "test": 0.15},
            "scheme": "leaf-ID grouped (MD5+dHash merged for missing IDs), stratified 70/15/15 per class",
            "counts_by_class_split": counts.to_dict(orient="index"),
            "groups_by_class_split": groups.to_dict(orient="index"),
            "totals_by_split": {
                k: int((meta["split"] == k).sum()) for k in ["train", "val", "test"]
            },
            "group_leakage_groups": leak_groups,
            "md5_cross_split_duplicates_within_class": md5_leaks,
            "all_classes_have_all_splits": bool((counts > 0).all().all()),
            "leaf_grouped_rows_by_class": {
                c: {
                    "with_real_leaf_id": int(real_by_class.loc[c, "sum"]),
                    "total": int(real_by_class.loc[c, "count"]),
                }
                for c in codes
            },
        },
        "grouping": grouping_info,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    SOURCE_JSON.write_text(json.dumps(source, ensure_ascii=False, indent=2), encoding="utf-8")

    log("\nSplit counts by class/split:")
    log(counts.to_string())
    log(f"\nTotal images: {len(meta)} | classes: {len(codes)} | groups: {meta['group_id'].nunique()}")
    log(f"Leaking groups: {leak_groups} | md5 cross-split duplicates: {md5_leaks}")
    log(f"Wrote {SPLIT_CSV}, {META_CSV}, {CLASSES_JSON}, {SOURCE_JSON}")
    return source


def validate(meta: pd.DataFrame) -> None:
    log("\n=== Validation ===")
    n = len(meta)
    codes = sorted(meta["label"].unique())
    assert len(codes) == 38, f"expected 38 classes, got {len(codes)}"
    assert set(meta["split"].unique()) == {"train", "val", "test"}, "bad split values"
    assert n >= 54000, f"unexpectedly low image count: {n}"
    missing = []
    empty = []
    for p in meta["path"]:
        fp = ROOT / p
        if not fp.exists():
            missing.append(p)
        elif fp.stat().st_size == 0:
            empty.append(p)
    assert not missing, f"{len(missing)} missing paths e.g. {missing[:3]}"
    assert not empty, f"{len(empty)} empty files e.g. {empty[:3]}"
    # every class present in every split
    counts = meta.groupby(["label", "split"]).size().unstack(fill_value=0)
    for c in codes:
        for s in ["train", "val", "test"]:
            assert c in counts.index and s in counts.columns and counts.loc[c, s] > 0, (
                f"class {c} missing split {s}"
            )
    leak = int((meta.groupby("group_id")["split"].nunique() > 1).sum())
    assert leak == 0, f"group leakage: {leak}"
    md5_leak = int((meta.groupby(["label", "md5"])["split"].nunique() > 1).sum())
    assert md5_leak == 0, f"md5 leakage: {md5_leak}"
    # 38 class directories exist and are non-empty
    for c in codes:
        d = IMG_DIR / c
        assert d.is_dir() and any(d.glob("*.jpg")), f"class dir empty: {d}"
    log(f"OK: {n} images, {len(codes)} classes, splits={sorted(meta['split'].unique())}, "
        f"all paths exist and non-empty, every class in train/val/test, "
        f"group leakage=0, md5 leakage=0")
    log(f"Split totals: {meta['split'].value_counts().to_dict()}")


TOMATO_CANONICAL = {
    "bacterial_spot": "tomato__bacterial_spot",
    "early_blight": "tomato__early_blight",
    "late_blight": "tomato__late_blight",
    "leaf_mold": "tomato__leaf_mold",
    "septoria": "tomato__septoria_leaf_spot",
    "mites": "tomato__spider_mites",
    "target_spot": "tomato__target_spot",
    "yellow_curl": "tomato__yellow_leaf_curl_virus",
    "mosaic": "tomato__mosaic_virus",
    "healthy": "tomato__healthy",
}


def write_full_external() -> None:
    """Map the tomato PlantDoc external CSV to canonical multi-crop codes."""
    if not EXTERNAL_CSV.is_file():
        log(f"[外部集] 未找到 {EXTERNAL_CSV.name}，跳过")
        return
    external = pd.read_csv(EXTERNAL_CSV, dtype=str).fillna("")
    if "path" not in external.columns or "label" not in external.columns:
        raise ValueError(f"{EXTERNAL_CSV.name} 缺少 path/label 字段")
    external["label"] = external["label"].map(lambda x: TOMATO_CANONICAL.get(x, x))
    missing = [p for p in external["path"] if not (ROOT / p).is_file()]
    if missing:
        raise FileNotFoundError(f"外部集路径不存在，例如 {missing[:3]}")
    external[["path", "label"]].to_csv(FULL_EXTERNAL_CSV, index=False, encoding="utf-8")
    log(f"[外部集] 已写入 {FULL_EXTERNAL_CSV.name}: {len(external)} 张, "
        f"{external['label'].nunique()} 类")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--resplit", action="store_true",
                    help="skip download/extraction; reuse cached metadata/images/hashes")
    args = ap.parse_args()

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    endpoint = None
    parquet_paths = {s: PARQUET_DIR / f"{s:04d}.parquet" for s in sorted(SHARD_SIZES)}

    if args.resplit and META_CACHE.exists():
        log("Resplit mode: loading cached raw metadata")
        meta = pd.read_csv(META_CACHE, dtype={"leaf_id": str})
        meta["leaf_grouped"] = meta["leaf_grouped"].astype(bool)
        meta["leaf_id"] = meta["leaf_id"].fillna("").astype(str)
    else:
        endpoint = fd.pick_endpoint()
        log(f"Using endpoint: {endpoint}")
        log("Downloading Parquet shards ...")
        parquet_paths = ensure_parquet(endpoint)
        log("Reading metadata ...")
        meta = read_metadata(parquet_paths)
        META_CACHE.parent.mkdir(parents=True, exist_ok=True)
        meta.to_csv(META_CACHE, index=False, encoding="utf-8")
        log(f"Total rows: {len(meta)} | classes: {meta['class_label'].nunique()}")

    meta = assign_paths(meta)

    if not args.resplit:
        log("Extracting images ...")
        extract_images(parquet_paths, meta)
    else:
        missing = meta[~meta["abs_path"].map(lambda p: p.exists() and p.stat().st_size > 0)]
        if len(missing):
            raise RuntimeError(f"{len(missing)} images missing; run without --resplit")

    log("Hashing images (MD5 + dHash) ...")
    meta = compute_hashes(meta)
    log("Building leak-free groups ...")
    meta, grouping_info = build_groups(meta)
    log(f"  groups: {grouping_info['total_groups']} "
        f"(real leaf rows {grouping_info['rows_with_real_leaf_id']}, "
        f"missing {grouping_info['rows_without_real_leaf_id']}, "
        f"near-dup pairs {grouping_info['near_duplicate_pairs_merged']})")
    meta = assign_split(meta, SEED)
    source = write_outputs(meta, grouping_info, endpoint or "cache")
    validate(meta)
    write_full_external()
    log(f"\nDone in {time.time()-t_all:.0f}s")


if __name__ == "__main__":
    main()

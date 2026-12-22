#!/usr/bin/env python3
"""Download PlantVillage RGB tomato (10 classes, 18,160 images) and build a
leakage-free, leaf-grouped train/val/test split for GreenWise.

Source: Hugging Face dataset ``geraldmc/plantvillage-full`` (Parquet
re-release of the upstream PlantVillage ``raw/color`` images, 256x256 RGB
JPEG) served through HTTP Range requests, so only the tomato row groups are
transferred (~335 MB instead of the full 855 MB).

Outputs (all under data/):
  data/tomato/<label>/<uuid>.jpg   18,160 RGB JPEG images
  data/split.csv                   path,label,split  (train/val/test, seed 42)
  data/metadata.csv                per-image provenance and grouping info
  data/source.json                 sources, counts, split and grouping stats

Usage:
  python fetch_data.py            # download (if needed) + build split
  python fetch_data.py --resplit  # reuse downloaded images, rebuild split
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
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
IMG_DIR = DATA_DIR / "tomato"
CACHE_DIR = ROOT / ".cache" / "fetch"
SPLIT_CSV = DATA_DIR / "split.csv"
META_CSV = DATA_DIR / "metadata.csv"
EXTERNAL_CSV = DATA_DIR / "external.csv"
SOURCE_JSON = DATA_DIR / "source.json"
LEAFMAP_CACHE = CACHE_DIR / "leaf-map.json"
LEAFMAP_DATASET = "mohanty/PlantVillage"
LEAFMAP_PATH = "leaf_grouping/leaf-map.json"

# Upstream leaf-map key prefix -> filename prefix used in the RGB release.
# Only "com.g_fl" (Target_Spot) differs; verified 1:1 on every other class.
LEAFMAP_PREFIX_ALIAS = {"com.g_fl": "com.g_tgs_fl"}

# PlantDoc (Singh et al., CoDS-COMAD 2020) test split, tomato classes whose
# semantics overlap the 10 GreenWise labels. PlantDoc has no target_spot and
# no spider-mites class in its test split.
PLANTDOC_REPO = "pratikkayal/PlantDoc-Dataset"
PLANTDOC_BRANCH = "master"
PLANTDOC_DIRS = {
    "Tomato Early blight leaf": "early_blight",
    "Tomato Septoria leaf spot": "septoria",
    "Tomato leaf bacterial spot": "bacterial_spot",
    "Tomato leaf late blight": "late_blight",
    "Tomato leaf mosaic virus": "mosaic",
    "Tomato leaf yellow virus": "yellow_curl",
    "Tomato leaf": "healthy",
    "Tomato mold leaf": "leaf_mold",
}

# Local cache libraries installed with `pip install --target .cache/pylib pyarrow`
_LOCAL_LIB = ROOT / ".cache" / "pylib"
if _LOCAL_LIB.is_dir() and str(_LOCAL_LIB) not in sys.path:
    sys.path.insert(0, str(_LOCAL_LIB))

SEED = 42
DATASET_ID = "geraldmc/plantvillage-full"
DATASET_REVISION = "f808f2706d3ce50ce14652d2b6863d3cc30cf9c4"
UPSTREAM_REPO = "spMohanty/PlantVillage-Dataset"
UPSTREAM_COMMIT = "7f7ecc7e1eaca78107e3affe7cb5abd9427e139a"
PARQUET_PATH = "refs%2Fconvert%2Fparquet/default/train/{shard:04d}.parquet"
LEAFMAP_REVISION = "9e97599868962bd0079b8db4b7f1efa9185fa1e7"
# File sizes of the two Parquet shards (bytes); verified via HTTP HEAD.
SHARD_SIZES = {0: 402081654, 1: 453035280}
ENDPOINTS = [
    os.environ.get("HF_ENDPOINT", "").rstrip("/"),
    "https://hf-mirror.com",
    "https://huggingface.co",
]

CLASS_MAP = {
    "Tomato___Bacterial_spot": "bacterial_spot",
    "Tomato___Early_blight": "early_blight",
    "Tomato___Late_blight": "late_blight",
    "Tomato___Leaf_Mold": "leaf_mold",
    "Tomato___Septoria_leaf_spot": "septoria",
    "Tomato___Spider_mites Two-spotted_spider_mite": "mites",
    "Tomato___Target_Spot": "target_spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": "yellow_curl",
    "Tomato___Tomato_mosaic_virus": "mosaic",
    "Tomato___healthy": "healthy",
}
LABELS = list(CLASS_MAP.values())
META_COLS = ["class_label", "host", "split", "leaf_id", "leaf_grouped", "image.path"]

# Near-duplicate grouping for images whose upstream leaf-map lookup failed
# (leaf_grouped == False => one synthetic leaf_id per image).
# dHash (64-bit) Hamming distance threshold, calibrated on within-class
# nearest-neighbour distances (see data/source.json -> grouping).
DHASH_THRESHOLD = 5


# --------------------------------------------------------------------------
# HTTP range access
# --------------------------------------------------------------------------
def _probe_endpoint(base: str, timeout: float = 8.0) -> bool:
    url = f"{base}/datasets/{DATASET_ID}/resolve/{PARQUET_PATH.format(shard=0)}"
    req = urllib.request.Request(url, headers={"Range": "bytes=0-3", "User-Agent": "greenwise-fetch/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status in (200, 206) and r.read(4) == b"PAR1"
    except Exception:
        return False


def pick_endpoint() -> str:
    for base in ENDPOINTS:
        if base and _probe_endpoint(base):
            return base
    raise RuntimeError("No reachable Hugging Face endpoint (tried %s)" % [e for e in ENDPOINTS if e])


class HTTPRangeFile(io.RawIOBase):
    """Read-only seekable file over HTTP Range requests with a read-ahead buffer."""

    def __init__(self, url: str, size: int, readahead: int = 8 << 20, retries: int = 4):
        super().__init__()
        self.url = url
        self.size = size
        self.pos = 0
        self.readahead = readahead
        self.retries = retries
        self._buf = b""
        self._buf_start = 0
        self.requests = 0
        self.bytes_fetched = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        else:
            raise ValueError("invalid whence")
        if self.pos < 0:
            raise ValueError("negative seek position")
        return self.pos

    def _fetch(self, start: int, length: int) -> bytes:
        end = min(self.size, start + length) - 1
        last_err = None
        for attempt in range(self.retries):
            try:
                req = urllib.request.Request(
                    self.url,
                    headers={"Range": f"bytes={start}-{end}", "User-Agent": "greenwise-fetch/1.0"},
                )
                with urllib.request.urlopen(req, timeout=120) as r:
                    data = r.read()
                if len(data) != end - start + 1:
                    raise IOError(f"short read {len(data)} != {end - start + 1}")
                self.requests += 1
                self.bytes_fetched += len(data)
                return data
            except Exception as e:  # network hiccup: back off and retry
                last_err = e
                time.sleep(1.5 * (attempt + 1))
        raise IOError(f"range fetch failed [{start}-{end}]: {last_err}")

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b""
        start = self.pos
        buf_end = self._buf_start + len(self._buf)
        if start >= self._buf_start and start + n <= buf_end:
            off = start - self._buf_start
            data = self._buf[off : off + n]
            self.pos += n
            return data
        # fetch in readahead-sized chunks to stay resilient on long reads
        parts = []
        need = n
        cur = start
        while need > 0:
            chunk = min(max(need, self.readahead), self.size - cur)
            self._buf = self._fetch(cur, chunk)
            self._buf_start = cur
            take = min(need, len(self._buf))
            parts.append(self._buf[:take])
            cur += take
            need -= take
        data = b"".join(parts) if len(parts) > 1 else parts[0]
        self.pos += len(data)
        return data

    def readinto(self, b) -> int:
        data = self.read(len(b))
        b[: len(data)] = data
        return len(data)


def shard_url(endpoint: str, shard: int) -> str:
    return f"{endpoint}/datasets/{DATASET_ID}/resolve/{PARQUET_PATH.format(shard=shard)}"


def open_parquet(endpoint: str, shard: int):
    try:
        import pyarrow.parquet as pq
    except ImportError as e:
        raise SystemExit(
            "pyarrow is required to read the Parquet source. Install it with:\n"
            "  python -m pip install pyarrow\n"
            "(or `pip install --target .cache/pylib pyarrow`, which this script picks up automatically)"
        ) from e
    rf = HTTPRangeFile(shard_url(endpoint, shard), SHARD_SIZES[shard])
    return pq.ParquetFile(rf), rf


# --------------------------------------------------------------------------
# Metadata + image download
# --------------------------------------------------------------------------
def fetch_leafmap(endpoint: str) -> dict:
    """Download the upstream PlantVillage leaf grouping map (2.4 MB)."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if not LEAFMAP_CACHE.exists():
        url = f"{endpoint}/datasets/{LEAFMAP_DATASET}/resolve/main/{LEAFMAP_PATH}"
        req = urllib.request.Request(url, headers={"User-Agent": "greenwise-fetch/1.0"})
        with urllib.request.urlopen(req, timeout=120) as r:
            data = r.read()
        LEAFMAP_CACHE.write_bytes(data)
    return json.loads(LEAFMAP_CACHE.read_text(encoding="utf-8"))


def recover_leaf_ids(meta: pd.DataFrame, leafmap: dict) -> pd.DataFrame:
    """Recover real leaf ids for rows where the Parquet re-release left
    leaf_grouped=False (notably Tomato___Target_Spot, all 1,404 images)."""
    lut = {}
    for k, v in leafmap.items():
        if not v:
            continue
        lab, leaf = v[0].split(":::", 1)
        if not lab.startswith("Tomato___"):
            continue
        mm = re.search(r"(\d+(?:\.\d+)?)$", k.strip())
        if not mm:
            continue
        pref = k[: mm.start()].strip().lower()
        pref = LEAFMAP_PREFIX_ALIAS.get(pref, pref)
        lut[(lab, pref, mm.group(1))] = leaf

    def parse(image_path: str):
        base = os.path.basename(image_path.replace("\\", "/"))
        b = base.split("___", 1)[1] if "___" in base else base
        b = re.sub(r"\.(JPG|JPEG|PNG)$", "", b, flags=re.I)
        mm = re.search(r"(\d+(?:\.\d+)?)$", b)
        if not mm:
            return None, None
        return b[: mm.start()].strip().lower(), mm.group(1)

    meta = meta.copy()
    if "leaf_source" not in meta.columns:
        meta["leaf_source"] = np.where(meta["leaf_grouped"], "upstream_leaf_id", "none")
    else:
        meta["leaf_source"] = meta["leaf_source"].fillna("none")
    # ids recovered in an earlier run keep their provenance label
    already = meta["leaf_id"].astype(str).str.contains("::leafmap_", regex=False)
    meta.loc[already, "leaf_source"] = "leafmap_recovered"
    recovered = 0
    for i, row in meta.iterrows():
        if row["leaf_grouped"]:
            continue
        pref, num = parse(row["image_path"])
        if pref is None:
            continue
        leaf = lut.get((row["class_label"], pref, num))
        if leaf is not None:
            meta.at[i, "leaf_id"] = f"{row['class_label']}::leafmap_{leaf}"
            meta.at[i, "leaf_grouped"] = True
            meta.at[i, "leaf_source"] = "leafmap_recovered"
            recovered += 1
    meta["leaf_grouped"] = meta["leaf_grouped"].astype(bool)
    print(f"  leafmap recovered leaf ids for {recovered} rows")
    return meta


def fetch_metadata(endpoint: str) -> pd.DataFrame:
    """Read tiny metadata columns for every row group that can contain Tomato."""
    frames = []
    for shard in SHARD_SIZES:
        pf, rf = open_parquet(endpoint, shard)
        md = pf.metadata
        cl_idx = list(md.schema.names).index("class_label")
        for rg in range(md.num_row_groups):
            stats = md.row_group(rg).column(cl_idx).statistics
            if stats is None or stats.min is None:
                continue
            if stats.max < "Tomato___" or stats.min > "Tomato___zzzz":
                continue
            t = pf.read_row_group(rg, columns=META_COLS)
            df = t.to_pandas()
            df["image_path"] = df["image"].apply(lambda x: x["path"])
            df = df.drop(columns=["image"])
            df["shard"] = shard
            df["row_group"] = rg
            df["row_in_shard"] = rg_start(md, rg) + np.arange(len(df))
            frames.append(df)
        print(f"  metadata shard {shard}: {md.num_rows} rows, {md.num_row_groups} row groups")
    meta = pd.concat(frames, ignore_index=True)
    meta = meta[meta["host"] == "Tomato"].reset_index(drop=True)
    meta["class_label"] = meta["class_label"].astype(str)
    meta = meta[meta["class_label"].isin(CLASS_MAP)].reset_index(drop=True)
    meta["label"] = meta["class_label"].map(CLASS_MAP)
    meta["leaf_grouped"] = meta["leaf_grouped"].astype(bool)
    leafmap = fetch_leafmap(endpoint)
    meta = recover_leaf_ids(meta, leafmap)
    return meta


def rg_start(md, rg: int) -> int:
    return sum(md.row_group(i).num_rows for i in range(rg))


def _safe_stem(image_path: str) -> str:
    base = os.path.basename(image_path.replace("\\", "/"))
    stem = base.split("___", 1)[0]
    stem = "".join(c for c in stem if c.isalnum() or c in "-_")
    if not stem:
        stem = hashlib.md5(base.encode()).hexdigest()
    return stem


def download_images(endpoint: str, meta: pd.DataFrame) -> pd.DataFrame:
    """Fetch image bytes for Tomato row groups and write data/tomato/<label>/<stem>.jpg."""
    import pyarrow.parquet as pq

    IMG_DIR.mkdir(parents=True, exist_ok=True)
    for lab in LABELS:
        (IMG_DIR / lab).mkdir(parents=True, exist_ok=True)

    meta = meta.copy().reset_index(drop=True)
    meta["path"] = meta.apply(
        lambda r: f"data/tomato/{r['label']}/{_safe_stem(r['image_path'])}.jpg", axis=1
    )
    meta["abs_path"] = meta["path"].map(lambda p: ROOT / p)
    todo = meta[~meta["abs_path"].map(lambda p: p.exists() and p.stat().st_size > 0)].copy()
    print(f"  images already present: {len(meta) - len(todo)}, to download: {len(todo)}")

    if len(todo) == 0:
        return meta

    by_shard_rg = defaultdict(dict)
    for row in todo.itertuples(index=False):
        by_shard_rg[(row.shard, row.row_group)][row.row_in_shard] = row.abs_path

    t0 = time.time()
    for shard in sorted({k[0] for k in by_shard_rg}):
        pf, rf = open_parquet(endpoint, shard)
        md = pf.metadata
        rgs = sorted(rg for (s, rg) in by_shard_rg if s == shard)
        for rg in rgs:
            start = rg_start(md, rg)
            t = pf.read_row_group(rg, columns=["image"])
            img_col = t.column("image")
            # struct<bytes, path>: extract bytes child without converting all rows
            import pyarrow.compute as pc

            bytes_col = pc.struct_field(img_col, "bytes").to_pylist()
            for row, dst_str in sorted(by_shard_rg[(shard, rg)].items()):
                local = row - start
                data = bytes_col[local]
                dst = Path(dst_str)
                if not data:
                    raise RuntimeError(f"empty image bytes for {dst.name}")
                tmp = dst.with_suffix(".tmp")
                tmp.write_bytes(bytes(data))
                os.replace(tmp, dst)
            done = sum(len(v) for (s, r), v in by_shard_rg.items() if s == shard and r <= rg)
            print(
                f"  shard {shard} rg {rg}: wrote {len(by_shard_rg[(shard, rg)])} images "
                f"({done}/{len(todo)}) elapsed {time.time()-t0:.0f}s "
                f"fetched {rf.bytes_fetched/1e6:.0f}MB in {rf.requests} reqs"
            )
    missing = meta[~meta["abs_path"].map(lambda p: p.exists() and p.stat().st_size > 0)]
    if len(missing):
        raise RuntimeError(f"{len(missing)} images missing after download")
    return meta


# --------------------------------------------------------------------------
# Hashing, grouping and splitting
# --------------------------------------------------------------------------
def dhash64_bytes(data: bytes) -> int:
    with Image.open(io.BytesIO(data)) as im:
        im = im.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
        a = np.asarray(im, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).reshape(-1)
    v = 0
    for b in bits:
        v = (v << 1) | int(b)
    return v


def _popcount64(x: np.ndarray) -> np.ndarray:
    # vectorized 64-bit popcount via byte lookup
    x = x.astype(np.uint64, copy=False)
    b = x.view(np.uint8).reshape(-1, 8)
    lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    return lut[b].sum(axis=1)


class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        p = self.parent
        while p[x] != x:
            p[x] = p[p[x]]
            x = p[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def build_groups(meta: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Group images by upstream leaf_id; for ungrouped rows, merge near-duplicates."""
    meta = meta.reset_index(drop=True)
    n = len(meta)
    hashes = np.empty(n, dtype=np.uint64)
    md5s = []
    t0 = time.time()
    hash_cache_path = CACHE_DIR / "hashes.csv"
    cache = None
    if hash_cache_path.exists():
        try:
            cdf = pd.read_csv(hash_cache_path)
            if len(cdf) == n:
                cache = dict(zip(cdf["path"], zip(cdf["dhash"], cdf["md5"])))
        except Exception:
            cache = None
    if cache is not None:
        for i, p in enumerate(meta["path"]):
            h, m = cache[p]
            hashes[i] = np.uint64(int(h, 16))
            md5s.append(m)
        print(f"  loaded {n} cached hashes")
    else:
        for i, p in enumerate(meta["abs_path"]):
            data = Path(p).read_bytes()
            hashes[i] = np.uint64(dhash64_bytes(data))
            md5s.append(hashlib.md5(data).hexdigest())
        print(f"  hashed {n} images in {time.time()-t0:.0f}s")
        pd.DataFrame(
            {"path": meta["path"], "dhash": [f"{int(h):016x}" for h in hashes], "md5": md5s}
        ).to_csv(hash_cache_path, index=False, encoding="utf-8")
    meta = meta.copy()
    meta["dhash"] = [f"{int(h):016x}" for h in hashes]
    meta["md5"] = md5s

    uf = UnionFind(n)
    # 1) upstream leaf_id groups (only rows with a real, non-synthetic leaf id)
    sub = meta[meta["leaf_grouped"]]
    for _, idx in sub.groupby(["label", "leaf_id"]).groups.items():
        idx = [meta.index.get_loc(i) for i in idx]
        for j in idx[1:]:
            uf.union(idx[0], j)
    # 2) exact byte duplicates within class
    for _, idx in meta.groupby(["label", "md5"]).groups.items():
        idx = [meta.index.get_loc(i) for i in idx]
        for j in idx[1:]:
            uf.union(idx[0], j)
    # 3) near-duplicate dHash pairs within class (catches ungrouped leaves)
    near_pairs = 0
    for lab, g in meta.groupby("label"):
        idxs = g.index.to_numpy()
        h = hashes[idxs]
        m = len(idxs)
        for i in range(m):
            # hamming distance of h[i] against the rest (only j > i)
            if i + 1 >= m:
                break
            d = _popcount64(h[i + 1 :] ^ h[i])
            js = np.nonzero(d <= DHASH_THRESHOLD)[0] + i + 1
            for j in js:
                uf.union(int(idxs[i]), int(idxs[j]))
                near_pairs += 1
    # assign group ids
    roots = [uf.find(i) for i in range(n)]
    root_to_gid = {}
    gids = []
    for r in roots:
        if r not in root_to_gid:
            root_to_gid[r] = len(root_to_gid)
        gids.append(root_to_gid[r])
    meta["group_id"] = gids

    # diagnostics
    grouped_by_leaf = meta[meta["leaf_grouped"]].groupby(["label", "leaf_id"]).size()
    src_counts = meta["leaf_source"].value_counts().to_dict() if "leaf_source" in meta else {}
    info = {
        "method": (
            "Primary grouping uses real leaf_id (leaf_grouped=true from the Parquet "
            "re-release; missing rows recovered from the upstream PlantVillage "
            "leaf-map.json by matching class + filename prefix + leaf number). "
            "Images still without a leaf id are additionally merged within class by "
            f"exact MD5 duplicates and 64-bit dHash Hamming distance <= {DHASH_THRESHOLD} "
            "(union-find), then combined with leaf_id groups so a group never crosses splits."
        ),
        "dhash_threshold": DHASH_THRESHOLD,
        "leaf_source_counts": {str(k): int(v) for k, v in src_counts.items()},
        "rows_with_real_leaf_id": int(meta["leaf_grouped"].sum()),
        "rows_without_real_leaf_id": int((~meta["leaf_grouped"]).sum()),
        "upstream_leaf_ids": int(grouped_by_leaf.size),
        "near_duplicate_pairs_merged": int(near_pairs),
        "total_groups": int(meta["group_id"].nunique()),
        "note_on_missing_ids": (
            "Rows without any upstream leaf id are mostly whole-image series with unique "
            "filenames (e.g. GHLB2/GHLB_PS late blight, JR_Sept/Keller septoria, "
            "UF.GRC_YLCV_Lab yellow curl, GH_HL healthy, PSU_CG mosaic). For them, "
            "near-identical images (exact MD5 or dHash Hamming <= "
            f"{DHASH_THRESHOLD}) are merged into one group; remaining single-image "
            "groups are split randomly with seed 42. No such image is left with an "
            "empty group id."
        ),
    }
    return meta, info


def assign_split(meta: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    """Group-aware stratified 70/15/15 split."""
    rng = np.random.RandomState(seed)
    ratios = {"train": 0.70, "val": 0.15, "test": 0.15}
    split_col = np.empty(len(meta), dtype=object)
    for lab in LABELS:
        g = meta[meta["label"] == lab]
        gids = g["group_id"].to_numpy()
        uniq, sizes = np.unique(gids, return_counts=True)
        items = list(zip(uniq.tolist(), sizes.tolist()))
        order = rng.permutation(len(items))
        items = [items[i] for i in order]
        counts = {k: 0 for k in ratios}
        total = int(sizes.sum())
        targets = {k: ratios[k] * total for k in ratios}
        gsplit = {}
        # greedy: place each group into split with largest remaining deficit
        for gid, size in items:
            deficit = {k: targets[k] - counts[k] for k in ratios}
            best = max(ratios, key=lambda k: (deficit[k], ratios[k]))
            counts[best] += size
            gsplit[gid] = best
        split_col[g.index.to_numpy()] = [gsplit[gid] for gid in gids]
    meta = meta.copy()
    meta["split"] = split_col
    return meta


def write_outputs(
    meta: pd.DataFrame, grouping_info: dict, endpoint: str, external_info: dict | None = None
) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    out = meta[["path", "label", "split"]].sort_values(["split", "label", "path"])
    out.to_csv(SPLIT_CSV, index=False, encoding="utf-8", lineterminator="\n")

    meta_cols = [
        "path", "label", "split", "class_label", "leaf_id", "leaf_grouped",
        "leaf_source", "group_id", "image_path", "upstream_split", "dhash", "md5",
    ]
    meta_out = meta.rename(columns={"split": "split"}).copy()
    # original re-release split kept for reference
    meta_out["upstream_split"] = meta["split_original"] if "split_original" in meta else meta["split"]
    meta_out[meta_cols].sort_values(["split", "label", "path"]).to_csv(
        META_CSV, index=False, encoding="utf-8", lineterminator="\n"
    )

    counts = (
        meta.groupby(["label", "split"]).size().unstack(fill_value=0)
        .reindex(LABELS)
        .reindex(columns=["train", "val", "test"], fill_value=0)
    )
    groups = (
        meta.groupby(["label", "split"])["group_id"].nunique().unstack(fill_value=0)
        .reindex(LABELS)
        .reindex(columns=["train", "val", "test"], fill_value=0)
    )
    # leakage check: no group appears in more than one split
    split_per_group = meta.groupby("group_id")["split"].nunique()
    leak_groups = int((split_per_group > 1).sum())
    group_sources = (
        meta.groupby("label")["leaf_grouped"].agg(["sum", "count"]).reindex(LABELS)
    )
    leaf_sources = (
        meta.groupby(["label", "leaf_source"]).size().unstack(fill_value=0).reindex(LABELS, fill_value=0)
        if "leaf_source" in meta
        else None
    )
    source = {
        "dataset": "PlantVillage RGB (tomato, 10 classes)",
        "n_images": int(len(meta)),
        "labels": LABELS,
        "sources": [
            {
                "role": "primary image + metadata source (Parquet re-release)",
                "hf_dataset": DATASET_ID,
                "revision": DATASET_REVISION,
                "url": f"https://huggingface.co/datasets/{DATASET_ID}",
                "mirror_url": f"https://hf-mirror.com/datasets/{DATASET_ID}",
                "endpoint_used": endpoint,
                "parquet_files": [
                    f"refs%2Fconvert%2Fparquet/default/train/{s:04d}.parquet" for s in sorted(SHARD_SIZES)
                ],
                "image_format": "256x256 RGB JPEG (identical to upstream raw/color)",
                "license": "CC0-1.0 (re-release); upstream PlantVillage CC-BY-SA-3.0",
            },
            {
                "role": "leaf grouping map used to recover leaf_id for rows left ungrouped by the re-release (all 1,404 Target_Spot images; 351 leaf groups)",
                "hf_dataset": LEAFMAP_DATASET,
                "revision": LEAFMAP_REVISION,
                "file": LEAFMAP_PATH,
                "url": f"https://huggingface.co/datasets/{LEAFMAP_DATASET}/resolve/main/{LEAFMAP_PATH}",
                "mapping_rule": "match class_label + lowercased filename prefix + trailing leaf number; alias com.g_fl -> Com.G_TgS_FL for Target_Spot (validated 1:1 against upstream leaf_id partitions for all other classes)",
            },
            {
                "role": "original upstream dataset",
                "repo": f"https://github.com/{UPSTREAM_REPO}",
                "commit": UPSTREAM_COMMIT,
                "paper": "Mohanty, Hughes, Salathé (2016), Using Deep Learning for Image-Based Plant Disease Detection, Frontiers in Plant Science",
            },
        ],
        "acquisition": (
            "HTTP Range reads of only the Parquet row groups containing Tomato rows "
            "(shard 1, row groups 1-4); metadata columns read separately to locate rows."
        ),
        "files": {
            "images_dir": "data/tomato/<label>/<uuid>.jpg",
            "n_images": int(len(meta)),
            "total_image_bytes": int(sum((ROOT / p).stat().st_size for p in meta["path"])),
            "split_csv": "data/split.csv",
            "metadata_csv": "data/metadata.csv",
            "external_csv": "data/external.csv",
        },
        "class_mapping": CLASS_MAP,
        "counts_by_label": {
            lab: int((meta["label"] == lab).sum()) for lab in LABELS
        },
        "split": {
            "seed": SEED,
            "scheme": "leaf-ID grouped, near-duplicate merged for missing IDs, stratified 70/15/15 per class",
            "counts_by_label_split": counts.to_dict(orient="index"),
            "groups_by_label_split": groups.to_dict(orient="index"),
            "group_leakage_groups": leak_groups,
            "leaf_grouped_rows_by_label": {
                lab: {
                    "with_leaf_id": int(group_sources.loc[lab, "sum"]),
                    "total": int(group_sources.loc[lab, "count"]),
                }
                for lab in LABELS
            },
        },
        "grouping": grouping_info,
        "external_test": external_info if external_info is not None else None,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    SOURCE_JSON.write_text(json.dumps(source, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nSplit counts by label/split:")
    print(counts.to_string())
    print(f"\nTotal groups: {meta['group_id'].nunique()}, leaking groups: {leak_groups}")
    print(f"Wrote {SPLIT_CSV}, {META_CSV}, {SOURCE_JSON}")


def _plantdoc_filename(name: str, label: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._")
    if not stem.lower().endswith((".jpg", ".jpeg", ".png")):
        stem += ".jpg"
    return f"{label}/{stem}"


def _http_bytes(url: str, timeout: int = 30, attempts: int = 2) -> bytes:
    last = None
    for attempt in range(attempts):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "greenwise-fetch/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except Exception as e:
            last = e
            time.sleep(1 + attempt)
    raise IOError(f"GET failed {url}: {last}")


def _plantdoc_urls(src_dir: str, name: str) -> list[str]:
    q_dir = urllib.parse.quote(src_dir)
    q_name = urllib.parse.quote(name)
    return [
        f"https://cdn.jsdelivr.net/gh/{PLANTDOC_REPO}@{PLANTDOC_BRANCH}/test/{q_dir}/{q_name}",
        f"https://raw.githubusercontent.com/{PLANTDOC_REPO}/{PLANTDOC_BRANCH}/test/{q_dir}/{q_name}",
    ]


def _download_plantdoc_one(src_dir: str, label: str, item: dict):
    name = item["name"]
    rel = f"data/plantdoc/{_plantdoc_filename(name, label)}"
    dst = ROOT / rel
    expected = item.get("size")
    if dst.exists() and dst.stat().st_size > 0 and (not expected or dst.stat().st_size == expected):
        return {"path": rel, "label": label, "split": "external"}
    for url in _plantdoc_urls(src_dir, name):
        try:
            data = _http_bytes(url, timeout=30, attempts=2)
            if expected and len(data) != expected:
                continue
            tmp = dst.with_suffix(".tmp")
            tmp.write_bytes(data)
            os.replace(tmp, dst)
            return {"path": rel, "label": label, "split": "external"}
        except Exception:
            continue
    print(f"  WARNING: failed to download PlantDoc {src_dir}/{name}")
    return None


def fetch_plantdoc() -> dict | None:
    """Download PlantDoc test images for overlapping tomato classes (8 classes, 69 images)."""
    from concurrent.futures import ThreadPoolExecutor

    out_dir = DATA_DIR / "plantdoc"
    rows = []
    for src_dir, label in PLANTDOC_DIRS.items():
        api = (
            f"https://api.github.com/repos/{PLANTDOC_REPO}/contents/test/"
            + urllib.parse.quote(src_dir)
        )
        try:
            listing = json.loads(_http_bytes(api, timeout=45, attempts=3).decode("utf-8"))
        except Exception as e:
            print(f"  WARNING: PlantDoc listing failed for {src_dir}: {e}")
            continue
        (out_dir / label).mkdir(parents=True, exist_ok=True)
        files = [it for it in listing if it.get("type") == "file"]
        with ThreadPoolExecutor(max_workers=6) as ex:
            for res in ex.map(lambda it: _download_plantdoc_one(src_dir, label, it), files):
                if res is not None:
                    rows.append(res)
        # write partial results after every class so progress is durable
        if rows:
            pd.DataFrame(rows).drop_duplicates(subset=["path"]).sort_values(["label", "path"]).to_csv(
                EXTERNAL_CSV, index=False, encoding="utf-8", lineterminator="\n"
            )
        print(f"  PlantDoc {label}: {len(rows)} images so far")
    if not rows:
        return None
    ext = pd.DataFrame(rows).drop_duplicates(subset=["path"]).sort_values(["label", "path"])
    ext.to_csv(EXTERNAL_CSV, index=False, encoding="utf-8", lineterminator="\n")
    counts = ext.groupby("label").size().reindex(LABELS, fill_value=0).to_dict()
    print(f"  PlantDoc external: {len(ext)} images -> {EXTERNAL_CSV}")
    return {
        "role": "real-world external test set (field photos, not seen in training)",
        "repo": f"https://github.com/{PLANTDOC_REPO}",
        "paper": "Singh et al. (2020), PlantDoc: A Dataset for Visual Plant Disease Detection, CoDS-COMAD 2020",
        "license": "CC-BY-4.0",
        "split": "test",
        "mapping": {k: v for k, v in PLANTDOC_DIRS.items()},
        "excluded_classes": ["target_spot", "mites"],
        "exclusion_reason": "PlantDoc test split has no target_spot class and no spider-mites class; only semantically overlapping classes were mapped.",
        "n_images": int(len(ext)),
        "counts_by_label": {k: int(v) for k, v in counts.items()},
        "file": "data/external.csv",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--resplit", action="store_true", help="skip network, reuse cached metadata/images")
    ap.add_argument("--no-external", action="store_true", help="skip PlantDoc external test download")
    ap.add_argument("--external-only", action="store_true", help="only (re)build data/external.csv")
    args = ap.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if args.external_only:
        info = fetch_plantdoc()
        if info is not None and SOURCE_JSON.exists():
            src = json.loads(SOURCE_JSON.read_text(encoding="utf-8"))
            src["external_test"] = info
            SOURCE_JSON.write_text(json.dumps(src, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(info, ensure_ascii=False, indent=2))
        return
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    meta_cache = CACHE_DIR / "tomato_meta.csv"

    endpoint = None
    if args.resplit and meta_cache.exists():
        meta = pd.read_csv(meta_cache, dtype={"leaf_id": str})
        meta["leaf_grouped"] = meta["leaf_grouped"].astype(bool)
        if "leaf_source" not in meta.columns or (meta["leaf_source"] == "none").any():
            endpoint = pick_endpoint()
            leafmap = fetch_leafmap(endpoint)
            meta = recover_leaf_ids(meta, leafmap)
            meta.to_csv(meta_cache, index=False, encoding="utf-8")
        meta["path"] = meta.apply(
            lambda r: f"data/tomato/{r['label']}/{_safe_stem(r['image_path'])}.jpg", axis=1
        )
        meta["abs_path"] = meta["path"].map(lambda p: ROOT / p)
    else:
        endpoint = pick_endpoint()
        print(f"Using endpoint: {endpoint}")
        print("Reading metadata columns ...")
        meta = fetch_metadata(endpoint)
        meta["path"] = meta.apply(
            lambda r: f"data/tomato/{r['label']}/{_safe_stem(r['image_path'])}.jpg", axis=1
        )
        meta["abs_path"] = meta["path"].map(lambda p: ROOT / p)
        meta["split_original"] = meta["split"]
        meta.to_csv(meta_cache, index=False, encoding="utf-8")

    if "split_original" not in meta:
        meta["split_original"] = meta["split"]

    print(f"Tomato rows: {len(meta)}")
    if endpoint is not None:
        meta = download_images(endpoint, meta)
    else:
        missing = meta[~meta["abs_path"].map(lambda p: p.exists() and p.stat().st_size > 0)]
        if len(missing):
            raise RuntimeError(f"{len(missing)} images missing; run without --resplit to download")
    meta = meta.drop(columns=["abs_path"])
    meta, grouping_info = build_groups(meta.assign(abs_path=meta["path"].map(lambda p: ROOT / p)))
    meta = assign_split(meta, SEED)
    external_info = None if args.no_external else fetch_plantdoc()
    write_outputs(meta, grouping_info, endpoint or "cache", external_info)


if __name__ == "__main__":
    main()

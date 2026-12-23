#!/usr/bin/env python3
"""Independent development/holdout hard negatives from PlantWild train only.

Reads official train rows (mode=1) from the local PlantWild zip, skipping
MD5/ZIP/URL/dHash<=5 overlaps with frozen V3, PlantDoc external and the 24
Wikimedia negatives. No predictions, downloads, test/val rows or tuning.
Default writes data/field_ood_dev; --holdout writes the remaining candidates
to data/field_ood_holdout after checking the frozen 150 dev paths.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import random
import shutil
import sys
import tempfile
import zipfile
from collections import defaultdict, namedtuple
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import fetch_data as fd  # noqa: E402
import fetch_field as ff  # noqa: E402

DATA_DIR = ROOT / "data"
ZIP_PATH = ROOT / ".cache" / "plantwild.zip"
V3_META_CSV = DATA_DIR / "field_v31" / "field_metadata.csv"
V3_EXTERNAL_CSV = DATA_DIR / "field_v31" / "field_external.csv"
NEGATIVE_CSV = DATA_DIR / "negative" / "sources.csv"
DEV_REL = Path("data/field_ood_dev")
DEFAULT_OUTPUT = ROOT / DEV_REL
HOLDOUT_OUTPUT = DATA_DIR / "field_ood_holdout"
DEV_MANIFEST_REL = DEV_REL / "negatives.csv"
DHASH_THRESHOLD = ff.DHASH_THRESHOLD
SEED, PER_CLASS, HOLDOUT_PER_CLASS = 42, 5, 2
CSV_FIELDS = ["path", "crop", "label", "source", "split"]
HOLDOUT_FIELDS = CSV_FIELDS + ["category", "url"]

# (crop, diseased class, healthy class, canonical label); crops near the six V3 crops.
PLAN = (
    ("potato", "potato early blight", "potato leaf", "potato__early_blight"),
    ("bell_pepper", "bell pepper leaf spot", "bell pepper leaf", "bell_pepper__leaf_spot"),
    ("eggplant", "eggplant cercospora leaf spot", "eggplant leaf", "eggplant__cercospora_leaf_spot"),
    ("tobacco", "tobacco mosaic virus", "tobacco leaf", "tobacco__mosaic_virus"),
    ("peach", "peach leaf curl", "peach leaf", "peach__leaf_curl"),
    ("plum", "plum pocket disease", "plum leaf", "plum__pocket_disease"),
    ("cherry", "cherry leaf spot", "cherry leaf", "cherry__leaf_spot"),
    ("strawberry", "strawberry anthracnose", "strawberry leaf", "strawberry__anthracnose"),
    ("squash", "squash powdery mildew", "squash leaf", "squash__powdery_mildew"),
    ("rice", "rice blast", "rice leaf", "rice__blast"),
    ("banana", "banana panama disease", "banana leaf", "banana__panama_disease"),
    ("blueberry", "blueberry rust", "blueberry leaf", "blueberry__rust"),
    ("coffee", "coffee leaf rust", "coffee leaf", "coffee__leaf_rust"),
    ("lettuce", "lettuce downy mildew", "lettuce leaf", "lettuce__downy_mildew"),
    ("basil", "basil downy mildew", "basil leaf", "basil__downy_mildew"),
)

References = namedtuple("References", "md5s dhashes urls zip_fps")
Candidate = namedtuple("Candidate", "rel crop label url data")


class Selected:
    def __init__(self):
        self.md5s, self.dhashes, self.urls, self.zip_fps = set(), [], set(), set()


def image_fingerprint(data: bytes):
    with Image.open(io.BytesIO(data)) as image:
        image.load()
    return hashlib.md5(data).hexdigest(), fd.dhash64_bytes(data)


def _csv_rows(path):
    with open(path, encoding="utf-8-sig", newline="") as handle:
        yield from csv.DictReader(handle)


def load_references(root=ROOT, v3_meta=V3_META_CSV, external=V3_EXTERNAL_CSV, negatives=NEGATIVE_CSV):
    md5s, dhashes, urls, zip_fps = set(), [], set(), set()
    for row in _csv_rows(v3_meta):
        md5s.add(row["md5"])
        dhashes.append(int(row["dhash"], 16))
        if (row.get("url") or "").strip():
            urls.add(row["url"].strip())
        crc, size = (row.get("zip_crc32") or "").strip(), (row.get("zip_size") or "").strip()
        if crc and size:
            zip_fps.add((int(crc, 16), int(size)))
    for path in (external, negatives):
        for row in _csv_rows(path):
            md5, dhash = image_fingerprint((root / row["path"]).read_bytes())
            md5s.add(md5)
            dhashes.append(dhash)
            if (row.get("url") or "").strip():
                urls.add(row["url"].strip())
    return References(frozenset(md5s), tuple(dhashes), frozenset(urls), frozenset(zip_fps))


def _zip_meta(zf):
    """Single real PlantWild zip layout: classes, trainval, url_record."""
    classes = {}
    for line in zf.read("plantwild/classes.txt").decode("utf-8-sig").splitlines():
        if line.strip():
            cid, name = line.strip().split(" ", 1)
            classes[int(cid)] = name.strip()
    train = {}
    for line in zf.read("plantwild/trainval.txt").decode("utf-8-sig").splitlines():
        if line.strip():
            rel, cid, mode = line.rsplit("=", 2)
            if int(mode) == 1:
                train[rel.replace("\\", "/")] = int(cid)
    raw = json.loads(zf.read("plantwild/url_record.json").decode("utf-8-sig"))
    # Same plantwild/images/ prefix normalization as fetch_field.read_url_map.
    urls = {key.removeprefix("plantwild/images/"): value.strip() for key, value in raw.items()}
    return classes, train, urls


def _near(dhash, hashes):
    return any((dhash ^ other).bit_count() <= DHASH_THRESHOLD for other in hashes)


def _rejected(md5, dhash, url, zip_fp, refs, chosen):
    return (
        md5 in refs.md5s or md5 in chosen.md5s
        or zip_fp in refs.zip_fps or zip_fp in chosen.zip_fps
        or bool(url) and (url in refs.urls or url in chosen.urls)
        or _near(dhash, refs.dhashes) or _near(dhash, chosen.dhashes)
    )


def _pick(zf, names, rels, urls, refs, chosen, crop, label, source_class, seed, limit):
    ordered = sorted(rels)
    random.Random(f"{seed}:{source_class}").shuffle(ordered)
    picked = []
    for rel in ordered:
        zip_name = f"plantwild/images/{rel}"
        if zip_name not in names:
            continue
        info = zf.getinfo(zip_name)
        url, data = urls.get(rel, ""), zf.read(zip_name)
        try:
            md5, dhash = image_fingerprint(data)
        except (OSError, ValueError, SyntaxError):
            continue
        if _rejected(md5, dhash, url, (int(info.CRC), int(info.file_size)), refs, chosen):
            continue
        chosen.md5s.add(md5)
        chosen.dhashes.append(dhash)
        chosen.zip_fps.add((int(info.CRC), int(info.file_size)))
        if url:
            chosen.urls.add(url)
        picked.append(Candidate(rel, crop, label, url, data))
        if len(picked) == limit:
            break
    return picked


def select_negatives(zip_path=ZIP_PATH, refs=None, plan=PLAN, seed=SEED, holdout=False):
    """Return (dev, held); dev takes 5/class, holdout continues in same order."""
    chosen = Selected()
    dev, held = [], []
    phases = [(PER_CLASS, dev, True)] + ([(HOLDOUT_PER_CLASS, held, False)] if holdout else [])
    with zipfile.ZipFile(zip_path) as zf:
        names = set(zf.namelist())
        classes, train, urls = _zip_meta(zf)
        by_class = defaultdict(list)
        for rel, cid in train.items():
            by_class[classes[cid]].append(rel)
        for limit, target, strict in phases:
            for crop, disease_class, healthy_class, disease_label in plan:
                for source_class, label in (
                    (disease_class, disease_label),
                    (healthy_class, f"{crop}__healthy"),
                ):
                    picked = _pick(
                        zf, names, by_class.get(source_class, []), urls, refs, chosen,
                        crop, label, source_class, seed, limit,
                    )
                    if strict and len(picked) != limit:
                        raise RuntimeError(f"{source_class} 仅选到 {len(picked)}/{limit} 张")
                    target.extend(picked)
    return dev, held


def _image_rel(record):
    return Path("images") / record.crop / record.label.split("__", 1)[1] / Path(record.rel).name


def write_dataset(root, output_dir, records, fields=CSV_FIELDS):
    root, output_dir = Path(root).resolve(), Path(output_dir).resolve()
    if output_dir.exists():
        raise FileExistsError(f"输出目录已存在，拒绝覆盖旧数据: {output_dir}")
    rel_out = output_dir.relative_to(root)
    if rel_out == Path("."):
        raise ValueError("输出目录不能是项目根目录")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".{output_dir.name}.tmp-", dir=output_dir.parent))
    try:
        rows = []
        for record in sorted(records, key=lambda item: (item.crop, item.label, item.rel)):
            rel_image = _image_rel(record)
            target = tmp / rel_image
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(record.data)
            row = {
                "path": (rel_out / rel_image).as_posix(), "crop": record.crop,
                "label": record.label, "source": "plantwild_train", "split": "train",
            }
            if "category" in fields:
                row.update(category=record.crop, url=record.url)
            rows.append(row)
        with open(tmp / "negatives.csv", "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        tmp.rename(output_dir)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return rows


def build(root=ROOT, output_dir=None, zip_path=ZIP_PATH, v3_meta=V3_META_CSV,
          external=V3_EXTERNAL_CSV, negatives=NEGATIVE_CSV, plan=PLAN, seed=SEED, holdout=False):
    root = Path(root)
    output_dir = Path(output_dir) if output_dir is not None else (HOLDOUT_OUTPUT if holdout else DEFAULT_OUTPUT)
    refs = load_references(root, v3_meta, external, negatives)
    dev, held = select_negatives(zip_path, refs, plan, seed, holdout)
    if not holdout:
        return write_dataset(root, output_dir, dev, CSV_FIELDS)
    frozen = [row["path"] for row in _csv_rows(root / DEV_MANIFEST_REL)]
    rel_out = (root / DEV_REL).relative_to(root)
    dev_paths = [
        (rel_out / _image_rel(r)).as_posix()
        for r in sorted(dev, key=lambda item: (item.crop, item.label, item.rel))
    ]
    if dev_paths != frozen:
        raise RuntimeError("选出的开发集路径与冻结 150 张清单不一致，拒绝生成 holdout")
    return write_dataset(root, output_dir, held, HOLDOUT_FIELDS)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--holdout", action="store_true", help="从开发集之后的剩余 train 候选取独立检查集")
    args = parser.parse_args(argv)
    rows = build(holdout=args.holdout)
    output = HOLDOUT_OUTPUT if args.holdout else DEFAULT_OUTPUT
    label = "holdout" if args.holdout else "dev"
    print(f"{label}: selected {len(rows)} images across {len({r['crop'] for r in rows})} crops")
    print(f"csv: {output.relative_to(ROOT).as_posix()}/negatives.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

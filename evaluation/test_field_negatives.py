#!/usr/bin/env python3
"""Boundary tests for evaluation/field_negatives.py using tiny temporary fixtures."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import random
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

from PIL import Image

EVAL_DIR = Path(__file__).resolve().parent
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

import field_negatives as fn  # noqa: E402

PLAN = (("potato", "potato early blight", "potato leaf", "potato__early_blight"),)
CLASSES = {0: "potato early blight", 1: "potato leaf", 2: "tomato healthy"}


def _jpeg(seed: int, quality: int = 95) -> bytes:
    rng = random.Random(seed)
    image = Image.new("RGB", (32, 32))
    image.putdata([(v, v, v) for v in (rng.randrange(256) for _ in range(32 * 32))])
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=quality)
    return buffer.getvalue()


def _write_zip(path: Path, entries) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines, urls = [], {}
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("plantwild/classes.txt", "\n".join(f"{cid} {name}" for cid, name in CLASSES.items()) + "\n")
        for rel, cid, mode, data, url in entries:
            lines.append(f"{rel}={cid}={mode}")
            if url:
                urls[f"plantwild/images/{rel}"] = url
            zf.writestr(f"plantwild/images/{rel}", data)
        zf.writestr("plantwild/trainval.txt", "\n".join(lines) + "\n")
        zf.writestr("plantwild/url_record.json", json.dumps(urls))


def _make_fixture(root: Path, entries=None) -> dict[str, Path]:
    v3_dir = root / "data" / "field_v31"
    v3_dir.mkdir(parents=True)
    (root / "data" / "negative").mkdir(parents=True)
    (root / "data" / "plantdoc").mkdir(parents=True)
    ref_bytes = _jpeg(400)
    external_bytes = _jpeg(500)
    negative_bytes = _jpeg(600)
    (root / "data" / "plantdoc" / "ext.jpg").write_bytes(external_bytes)
    (root / "data" / "negative" / "neg.jpg").write_bytes(negative_bytes)
    v3_meta = v3_dir / "field_metadata.csv"
    with open(v3_meta, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["path", "md5", "dhash", "url", "zip_crc32", "zip_size"])
        writer.writeheader()
        writer.writerow({
            "path": "data/plantwild/images/potato early blight/ref.jpg",
            "md5": hashlib.md5(ref_bytes).hexdigest(),
            "dhash": f"{fn.image_fingerprint(ref_bytes)[1]:016x}",
            "url": "http://example.invalid/v3-shared",
            "zip_crc32": "deadbeef", "zip_size": "123",
        })
    external_csv = v3_dir / "field_external.csv"
    external_csv.write_text("path,label\ndata/plantdoc/ext.jpg,tomato__healthy\n", encoding="utf-8")
    negatives_csv = root / "data" / "negative" / "sources.csv"
    negatives_csv.write_text("path,category,url\ndata/negative/neg.jpg,plant,http://example.invalid/neg-url\n", encoding="utf-8")
    if entries is None:
        entries = []
        for seed in range(100, 108):
            entries.append((f"potato early blight/good_{seed}.jpg", 0, 1, _jpeg(seed), f"http://example.invalid/good/{seed}"))
        for seed in range(200, 208):
            entries.append((f"potato leaf/good_{seed}.jpg", 1, 1, _jpeg(seed), f"http://example.invalid/good/{seed}"))
        entries.extend([
            ("potato early blight/test_only.jpg", 0, 0, _jpeg(300), "http://example.invalid/test"),
            ("potato early blight/val_only.jpg", 0, 2, _jpeg(301), "http://example.invalid/val"),
            ("potato early blight/ref_md5.jpg", 0, 1, ref_bytes, "http://example.invalid/ref-md5"),
            ("potato early blight/ref_dhash.jpg", 0, 1, _jpeg(400, quality=60), "http://example.invalid/ref-dhash"),
            ("potato early blight/ref_url.jpg", 0, 1, _jpeg(401), "http://example.invalid/v3-shared"),
            ("potato early blight/external_dup.jpg", 0, 1, external_bytes, "http://example.invalid/ext"),
            ("potato early blight/negative_dup.jpg", 0, 1, negative_bytes, "http://example.invalid/neg"),
            ("potato early blight/undecodable.jpg", 0, 1, b"not an image", "http://example.invalid/bad"),
        ])
    zip_path = root / ".cache" / "plantwild.zip"
    _write_zip(zip_path, entries)
    return {"zip": zip_path, "v3_meta": v3_meta, "external": external_csv, "negatives": negatives_csv}


def _build(root: Path, fixture, output: Path, holdout=False):
    return fn.build(
        root=root, output_dir=output, zip_path=fixture["zip"], v3_meta=fixture["v3_meta"],
        external=fixture["external"], negatives=fixture["negatives"], plan=PLAN, holdout=holdout,
    )


class FingerprintRulesTest(unittest.TestCase):
    def test_reject_reason_boundaries(self) -> None:
        refs = fn.References(
            md5s=frozenset({"ref-md5"}), dhashes=(0,),
            urls=frozenset({"http://example.invalid/ref"}), zip_fps=frozenset({(1, 2)}),
        )
        chosen = fn.Selected()
        self.assertTrue(fn._rejected("ref-md5", 0, "", (9, 9), refs, chosen))
        self.assertTrue(fn._rejected("x", 0, "", (1, 2), refs, chosen))
        self.assertTrue(fn._rejected("x", 0, "http://example.invalid/ref", (9, 9), refs, chosen))
        self.assertTrue(fn._rejected("x", 0b11111, "", (9, 9), refs, chosen))
        self.assertFalse(fn._rejected("x", 0b111111, "", (9, 9), refs, chosen))
        chosen.md5s.add("sel-md5")
        chosen.urls.add("http://example.invalid/sel")
        chosen.zip_fps.add((3, 4))
        chosen.dhashes.append(0)
        self.assertTrue(fn._rejected("sel-md5", 0b111111, "", (9, 9), refs, chosen))
        self.assertTrue(fn._rejected("x", 0b111111, "", (3, 4), refs, chosen))
        self.assertTrue(fn._rejected("x", 0b111111, "http://example.invalid/sel", (9, 9), refs, chosen))
        empty = fn.References(frozenset(), (), frozenset(), frozenset())
        self.assertTrue(fn._rejected("x", 0b11111, "", (9, 9), empty, chosen))


class EndToEndTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.fixture = _make_fixture(self.root)

    def test_dev_filters_train_only_and_writes_manifest(self) -> None:
        output = self.root / "data" / "field_ood_dev"
        rows = _build(self.root, self.fixture, output)
        self.assertEqual(len(rows), 10)
        self.assertTrue(all(r["split"] == "train" and r["source"] == "plantwild_train" for r in rows))
        self.assertTrue(all(r["path"].startswith("data/field_ood_dev/images/") for r in rows))
        names = {Path(r["path"]).name for r in rows}
        for blocked in (
            "test_only.jpg", "val_only.jpg", "ref_md5.jpg", "ref_dhash.jpg", "ref_url.jpg",
            "external_dup.jpg", "negative_dup.jpg", "undecodable.jpg",
        ):
            self.assertNotIn(blocked, names)
        with open(output / "negatives.csv", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            self.assertEqual(reader.fieldnames, fn.CSV_FIELDS)
            self.assertEqual(list(reader), rows)
        for row in rows:
            with Image.open(self.root / row["path"]) as image:
                image.load()

    def test_refuses_overwrite_and_reproduces(self) -> None:
        output = self.root / "data" / "field_ood_dev"
        first = _build(self.root, self.fixture, output)
        before = (output / "negatives.csv").read_bytes()
        with self.assertRaises(FileExistsError):
            _build(self.root, self.fixture, output)
        self.assertEqual((output / "negatives.csv").read_bytes(), before)
        other = self.root / "second"
        other.mkdir()
        fixture = _make_fixture(other)
        second = _build(other, fixture, other / "data" / "field_ood_dev")
        self.assertEqual(first, second)

    def test_dedups_same_url_and_bytes_within_candidates(self) -> None:
        root = self.root / "dedup"
        root.mkdir()
        entries = []
        for seed in range(100, 103):
            entries.append((f"potato early blight/good_{seed}.jpg", 0, 1, _jpeg(seed), f"http://example.invalid/good/{seed}"))
        for seed in range(200, 205):
            entries.append((f"potato leaf/good_{seed}.jpg", 1, 1, _jpeg(seed), f"http://example.invalid/good/{seed}"))
        entries.extend([
            ("potato early blight/same_url_a.jpg", 0, 1, _jpeg(700), "http://example.invalid/shared"),
            ("potato early blight/same_url_b.jpg", 0, 1, _jpeg(701), "http://example.invalid/shared"),
            ("potato early blight/same_bytes_a.jpg", 0, 1, _jpeg(702), "http://example.invalid/bytes-a"),
            ("potato early blight/same_bytes_b.jpg", 0, 1, _jpeg(702), "http://example.invalid/bytes-b"),
        ])
        fixture = _make_fixture(root, entries)
        rows = _build(root, fixture, root / "data" / "field_ood_dev")
        self.assertEqual(len(rows), 10)
        names = {Path(r["path"]).name for r in rows}
        self.assertEqual(len(names & {"same_url_a.jpg", "same_url_b.jpg"}), 1)
        self.assertEqual(len(names & {"same_bytes_a.jpg", "same_bytes_b.jpg"}), 1)

    def test_holdout_columns_dedup_and_dev_match(self) -> None:
        dev_dir = self.root / "data" / "field_ood_dev"
        dev_rows = _build(self.root, self.fixture, dev_dir)
        dev_before = (dev_dir / "negatives.csv").read_bytes()
        hold_dir = self.root / "data" / "field_ood_holdout"
        rows = _build(self.root, self.fixture, hold_dir, holdout=True)
        self.assertEqual(len(rows), 4)
        self.assertEqual(list(rows[0].keys()), fn.HOLDOUT_FIELDS)
        self.assertTrue(all(r["split"] == "train" and r["category"] == r["crop"] and r["url"] for r in rows))
        self.assertTrue(all(r["path"].startswith("data/field_ood_holdout/images/") for r in rows))
        self.assertEqual((dev_dir / "negatives.csv").read_bytes(), dev_before)
        dev_md5, dev_dh = [], []
        for row in dev_rows:
            md5, dh = fn.image_fingerprint((self.root / row["path"]).read_bytes())
            dev_md5.append(md5)
            dev_dh.append(dh)
        hold_md5, hold_dh = [], []
        for row in rows:
            self.assertTrue((self.root / row["path"]).is_file())
            md5, dh = fn.image_fingerprint((self.root / row["path"]).read_bytes())
            self.assertNotIn(md5, dev_md5)
            self.assertFalse(any((dh ^ other).bit_count() <= fn.DHASH_THRESHOLD for other in dev_dh))
            hold_md5.append(md5)
            hold_dh.append(dh)
        self.assertEqual(len(set(hold_md5)), 4)
        self.assertFalse(any(
            (hold_dh[i] ^ hold_dh[j]).bit_count() <= fn.DHASH_THRESHOLD
            for i in range(4) for j in range(i + 1, 4)
        ))
        # Frozen dev paths must match; a changed manifest blocks holdout output.
        with open(dev_dir / "negatives.csv", "a", encoding="utf-8") as handle:
            handle.write("data/field_ood_dev/images/fake.jpg,potato,potato__healthy,plantwild_train,train\n")
        with self.assertRaises(RuntimeError):
            _build(self.root, self.fixture, self.root / "data" / "field_ood_holdout_bad", holdout=True)


if __name__ == "__main__":
    unittest.main()

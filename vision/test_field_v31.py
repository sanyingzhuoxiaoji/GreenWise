import json
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import fetch_field  # noqa: E402

META_COLS = [
    "path", "label", "split", "crop", "crop_zh", "disease", "disease_zh", "zh",
    "source_path", "source_class_id", "source_class", "official_split", "split_source",
    "group_id", "zip_crc32", "zip_size", "md5", "dhash", "width", "height", "url",
]


class FieldV31Tests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(dir=".cache")
        self.root = Path(self._tmp.name)
        self.data = self.root / "data"
        self.data.mkdir(parents=True)
        (self.data / "plantdoc").mkdir()

        exact_path = self.data / "plantdoc" / "exact.png"
        Image.new("RGB", (9, 8), (128, 128, 128)).save(exact_path)
        near_img = Image.new("L", (9, 8))
        near_px = near_img.load()
        for y in range(8):
            for x in range(9):
                near_px[x, y] = min(255, x * 30)
        near_path = self.data / "plantdoc" / "near.png"
        near_img.save(near_path)
        keep_img = Image.new("L", (9, 8))
        keep_px = keep_img.load()
        for y in range(8):
            for x in range(9):
                keep_px[x, y] = 255 if (x + y) % 2 == 0 else 0
        keep_path = self.data / "plantdoc" / "keep.png"
        keep_img.save(keep_path)

        md5_exact, dhash_exact, _ = fetch_field.image_hashes(exact_path)
        md5_near, dhash_near, _ = fetch_field.image_hashes(near_path)
        self.md5_keep, dhash_keep, _ = fetch_field.image_hashes(keep_path)
        h_exact = int(dhash_exact, 16)
        h_near = int(dhash_near, 16)
        self.assertEqual(h_exact, 0)
        self.assertEqual(h_near, 0xFFFFFFFFFFFFFFFF)

        def field_row(name, label, split, md5, dhash, group_id, zip_crc):
            rel = f"data/plantwild/images/{name}.jpg"
            return {
                "path": rel,
                "label": label,
                "split": split,
                "crop": label.split("__")[0],
                "crop_zh": "作物",
                "disease": label.split("__")[1],
                "disease_zh": "病害",
                "zh": "中文名",
                "source_path": f"{name}.jpg",
                "source_class_id": "1",
                "source_class": label.split("__")[1],
                "official_split": split,
                "split_source": "official",
                "group_id": str(group_id),
                "zip_crc32": zip_crc,
                "zip_size": "100",
                "md5": md5,
                "dhash": f"{dhash:016x}",
                "width": "1920",
                "height": "1920",
                "url": "",
            }

        self.p1 = "data/plantwild/images/p1.jpg"
        self.p2 = "data/plantwild/images/p2.jpg"
        self.p3 = "data/plantwild/images/p3.jpg"
        self.p4 = "data/plantwild/images/p4.jpg"
        self.p5 = "data/plantwild/images/p5.jpg"
        self.p6 = "data/plantwild/images/p6.jpg"
        self.p7 = "data/plantwild/images/p7.jpg"
        rows = [
            # Cross-label pair p1-p2 (train/test, distance 5) and p1-p3 (train/train, distance 5).
            field_row("p1", "apple__healthy", "train", md5_exact, h_exact, 4, "a0000004"),
            field_row("p2", "apple__rust", "test", "m2", h_exact ^ 0x1F, 5, "a0000005"),
            field_row("p3", "corn__healthy", "train", "m3", h_exact ^ (0x1F << 5), 6, "a0000006"),
            # Same-label near pair (distance 1, same split) must stay retained.
            field_row("p4", "apple__healthy", "val", "m4", 0x5555555555555555, 1, "a0000001"),
            field_row("p5", "apple__healthy", "val", "m5", 0x5555555555555554, 1, "a0000002"),
            # Near match for external near image (distance 3), retained.
            field_row("p6", "corn__healthy", "test", "m6", h_near ^ 0x7, 2, "a0000003"),
            field_row("p7", "apple__rust", "train", "m7", 0x0F0F0F0F0F0F0F0F, 3, "a0000007"),
        ]
        meta = pd.DataFrame(rows, columns=META_COLS)
        meta.to_csv(self.data / "field_metadata.csv", index=False, encoding="utf-8")
        meta[["path", "label", "split"]].to_csv(
            self.data / "field_split.csv", index=False, encoding="utf-8"
        )
        classes = {
            "dataset": "PlantWild v1",
            "license": "CC BY-NC-ND 4.0",
            "license_url": "https://creativecommons.org/licenses/by-nc-nd/4.0/",
            "seed": 42,
            "classes": [
                {"code": "apple__healthy", "zh": "苹果健康叶片", "crop": "apple", "crop_zh": "苹果",
                 "disease": "healthy", "disease_zh": "健康", "plantwild_class": "apple leaf", "kind": "healthy"},
                {"code": "apple__rust", "zh": "苹果锈病", "crop": "apple", "crop_zh": "苹果",
                 "disease": "rust", "disease_zh": "锈病", "plantwild_class": "apple rust", "kind": "disease"},
                {"code": "corn__healthy", "zh": "玉米健康叶片", "crop": "corn", "crop_zh": "玉米",
                 "disease": "healthy", "disease_zh": "健康", "plantwild_class": "corn leaf", "kind": "healthy"},
            ],
        }
        self.classes_text = json.dumps(classes, ensure_ascii=False, indent=2) + "\n"
        (self.data / "field_classes.json").write_text(self.classes_text, encoding="utf-8")
        pd.DataFrame(
            [{"source_path": "data/plantwild/images/old.jpg", "label": "apple__healthy",
              "reason": "url_label_conflict", "detail": "old"}]
        ).to_csv(self.data / "field_excluded.csv", index=False, encoding="utf-8")
        pd.DataFrame([
            {"path": "data/plantdoc/exact.png", "label": "apple__rust"},
            {"path": "data/plantdoc/near.png", "label": "corn__healthy"},
            {"path": "data/plantdoc/keep.png", "label": "apple__healthy"},
        ]).to_csv(self.data / "field_external.csv", index=False, encoding="utf-8")
        (self.data / "field_source.json").write_text(json.dumps({
            "dataset": "PlantWild v1", "version": "v1", "revision": "main",
            "url": "https://huggingface.co/datasets/uqtwei2/PlantWild",
            "mirror_url": "https://hf-mirror.com/datasets/uqtwei2/PlantWild",
            "license": "CC BY-NC-ND 4.0",
            "license_url": "https://creativecommons.org/licenses/by-nc-nd/4.0/",
            "zip_sha256": "abc", "zip_size_bytes": 123, "seed": 42,
        }), encoding="utf-8")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _read(self, name: str) -> pd.DataFrame:
        return pd.read_csv(self.data / "field_v31" / name, dtype=str, keep_default_na=False)

    def test_isolates_both_ends_and_preserves_other_splits(self) -> None:
        frozen_names = [
            "field_metadata.csv", "field_split.csv", "field_classes.json",
            "field_excluded.csv", "field_external.csv", "field_source.json",
        ]
        before = {name: (self.data / name).read_bytes() for name in frozen_names}
        source = fetch_field.build_v31(root=self.root)
        after = {name: (self.data / name).read_bytes() for name in frozen_names}
        self.assertEqual(before, after)

        out = self.data / "field_v31"
        self.assertEqual((out / "field_classes.json").read_text(encoding="utf-8"), self.classes_text)
        split = self._read("field_split.csv")
        meta_out = self._read("field_metadata.csv")
        expected = {self.p4: "val", self.p5: "val", self.p6: "test", self.p7: "train"}
        self.assertEqual(set(split["path"]), set(expected))
        for row in split.itertuples(index=False):
            self.assertEqual(row.split, expected[row.path])
        self.assertEqual(list(meta_out.columns), META_COLS)
        self.assertEqual(len(meta_out), 4)
        self.assertEqual(
            set(meta_out["label"]),
            {"apple__healthy", "apple__rust", "corn__healthy"},
        )

        conflicts = self._read("field_conflicts.csv")
        self.assertEqual(len(conflicts), 2)
        pairs = {tuple(sorted((r.path_a, r.path_b))) for r in conflicts.itertuples(index=False)}
        self.assertEqual(pairs, {tuple(sorted((self.p1, self.p2))), tuple(sorted((self.p1, self.p3)))})
        self.assertEqual(int(conflicts["cross_split"].astype(str).eq("True").sum()), 1)
        self.assertTrue((conflicts["dhash_distance"].astype(int) == 5).all())
        self.assertTrue((conflicts["reason"] == fetch_field.CONFLICT_REASON).all())

        isolated = self._read("field_isolated.csv")
        field_iso = isolated[isolated["scope"] == "field"]
        self.assertEqual(set(field_iso["path"]), {self.p1, self.p2, self.p3})
        self.assertTrue((field_iso["reason"] == fetch_field.CONFLICT_REASON).all())
        self.assertEqual(int(field_iso.loc[field_iso["path"] == self.p1, "n_matches"].iloc[0]), 2)
        self.assertEqual(set(split["path"]) & set(isolated["path"]), set())
        self.assertEqual(set(meta_out["path"]) & set(isolated["path"]), set())

        excluded = self._read("field_excluded.csv")
        self.assertEqual(len(excluded), 4)
        self.assertEqual(int((excluded["reason"] == fetch_field.CONFLICT_REASON).sum()), 3)
        self.assertEqual(int((excluded["reason"] == "url_label_conflict").sum()), 1)

        leak = source["leakage_checks"]
        self.assertEqual(leak["cross_label_dhash_near_pairs_original"], 2)
        self.assertEqual(leak["cross_label_dhash_near_pairs_retained"], 0)
        self.assertEqual(leak["cross_label_dhash_pairs_cross_split_original"], 1)
        self.assertEqual(leak["retained_isolated_overlap"], 0)
        self.assertEqual(leak["groups_spanning_multiple_splits"], 0)
        self.assertEqual(leak["md5_cross_split_within_class"], 0)
        self.assertEqual(leak["zip_fingerprint_cross_split"], 0)
        self.assertEqual(source["n_images_original"], 7)
        self.assertEqual(source["n_images_kept"], 4)
        self.assertEqual(source["n_images_isolated"], 3)
        self.assertEqual(source["audit"]["n_conflict_pairs"], 2)
        self.assertEqual(source["audit"]["n_conflict_pairs_cross_split"], 1)
        self.assertEqual(source["audit"]["isolated_by_split"], {"test": 1, "train": 2})
        self.assertEqual(source["audit"]["label_changes"], 0)
        self.assertEqual(
            source["counts_by_class_split"]["apple__healthy"],
            {"train": 0, "val": 2, "test": 0},
        )
        self.assertEqual(source["split_source_counts"], {"official": 4})

    def test_external_uses_original_full_set_not_retained_only(self) -> None:
        source = fetch_field.build_v31(root=self.root)
        external = self._read("field_external.csv")
        self.assertEqual(len(external), 1)
        self.assertEqual(external.iloc[0]["path"], "data/plantdoc/keep.png")
        self.assertEqual(external.iloc[0]["label"], "apple__healthy")

        isolated = self._read("field_isolated.csv")
        ext_iso = isolated[isolated["scope"] == "external"]
        self.assertEqual(set(ext_iso["path"]), {"data/plantdoc/exact.png", "data/plantdoc/near.png"})
        exact = ext_iso[ext_iso["path"] == "data/plantdoc/exact.png"].iloc[0]
        near = ext_iso[ext_iso["path"] == "data/plantdoc/near.png"].iloc[0]
        self.assertEqual(exact["reason"], "external_exact_duplicate")
        self.assertEqual(exact["exact_md5"], "True")
        self.assertIn(self.p1, exact["matched_paths"].split(";"))
        self.assertEqual(near["reason"], "external_dhash_near_duplicate")
        self.assertEqual(int(near["min_dhash_distance"]), 3)
        self.assertEqual(near["matched_paths"], self.p6)

        ext = source["external"]
        self.assertEqual(ext["n_original"], 3)
        self.assertEqual(ext["n"], 1)
        self.assertEqual(ext["n_excluded"], 2)
        self.assertEqual(
            ext["excluded_by_reason"],
            {"external_dhash_near_duplicate": 1, "external_exact_duplicate": 1},
        )
        self.assertEqual(ext["labels"], {"apple__healthy": 1})
        self.assertEqual(ext["excluded_labels"], {"apple__rust": 1, "corn__healthy": 1})
        self.assertEqual(source["leakage_checks"]["external_near_duplicates_kept"], 0)

    def test_reproducible_and_refuses_foreign_output_dir(self) -> None:
        out = self.data / "field_v31"
        out.mkdir()
        (out / "foreign.txt").write_text("not ours", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            fetch_field.build_v31(root=self.root)

        (out / "foreign.txt").unlink()
        out.rmdir()
        fetch_field.build_v31(root=self.root)
        first = {p.name: p.read_bytes() for p in out.iterdir()}
        fetch_field.build_v31(root=self.root)
        second = {p.name: p.read_bytes() for p in out.iterdir()}
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()

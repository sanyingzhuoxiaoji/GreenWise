import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from vision.common import backbone_feature_dim
from vision.ood_lock import install_ood_lock

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = PROJECT_ROOT / ".cache"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_fixture(
    root: Path,
    *,
    backbone: str = "resnet18",
    seed: int = 42,
    paths: list[str] | None = None,
    labels: list[str] | None = None,
    dim: int | None = None,
    count: int | None = None,
    npz_threshold: float = 0.745,
    lock_threshold: float | None = None,
    split_rows: list[tuple[str, str, str]] | None = None,
    lock_overrides: dict | None = None,
    drop_fields: tuple[str, ...] = (),
) -> dict:
    root.mkdir(parents=True, exist_ok=True)
    lock_dir = root / "locked"
    lock_dir.mkdir(parents=True, exist_ok=True)

    if split_rows is None:
        split_rows = [
            ("data/fake_train/leaf_a.jpg", "apple__healthy", "train"),
            ("data/fake_train/leaf_b.jpg", "apple__healthy", "train"),
            ("data/fake_train/leaf_c.jpg", "tomato__late_blight", "train"),
            ("data/fake_val/leaf_v.jpg", "apple__healthy", "val"),
            ("data/fake_test/leaf_t.jpg", "tomato__late_blight", "test"),
        ]
    split_csv = root / "split.csv"
    split_csv.write_text(
        "path,label,split\n" + "".join(f"{p},{label},{split}\n" for p, label, split in split_rows),
        encoding="utf-8",
    )

    if paths is None:
        paths = [row[0] for row in split_rows if row[2] == "train"]
    if labels is None:
        labels = [row[1] for row in split_rows if row[2] == "train"]
    if dim is None:
        dim = backbone_feature_dim(backbone)
    emb = np.linspace(0.0, 1.0, len(paths) * dim, dtype=np.float32).reshape(len(paths), dim)
    bank_path = lock_dir / "ood_reference.npz"
    np.savez_compressed(
        bank_path,
        embeddings=emb,
        threshold=np.array([npz_threshold], dtype=np.float32),
        paths=np.array(paths, dtype=str),
        labels=np.array(labels, dtype=str),
    )

    lock = {
        "schema": 1,
        "data_sha256": _sha256(split_csv),
        "bank_sha256": _sha256(bank_path),
        "negatives_sha256": "a" * 64,
        "backbone": backbone,
        "seed": seed,
        "count": len(paths) if count is None else count,
        "threshold": npz_threshold if lock_threshold is None else lock_threshold,
        "val_p01_similarity": 0.86,
        "val_min_similarity": 0.81,
        "selection": {"positive_kept": 4, "negative_rejected": 7},
    }
    if lock_overrides:
        lock.update(lock_overrides)
    for field in drop_fields:
        lock.pop(field, None)
    lock_path = lock_dir / "ood_lock.json"
    lock_path.write_text(json.dumps(lock, ensure_ascii=False), encoding="utf-8")
    return {
        "root": root,
        "lock_dir": lock_dir,
        "lock_path": lock_path,
        "lock": lock,
        "bank_path": bank_path,
        "split_csv": split_csv,
        "out_npz": root / "out" / "ood_reference.npz",
    }


class OodLockTests(unittest.TestCase):
    def setUp(self) -> None:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        self._tmp = tempfile.TemporaryDirectory(prefix="test_ood_lock_", dir=str(CACHE_DIR))
        self.tmp = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _install(self, fixture: dict, *, backbone: str = "resnet18", seed: int = 42):
        return install_ood_lock(
            fixture["lock_path"],
            fixture["split_csv"],
            backbone,
            seed,
            fixture["out_npz"],
        )

    def test_success_copies_bank_and_returns_complete_lock(self) -> None:
        fixture = _write_fixture(self.tmp / "ok")
        result = self._install(fixture)

        self.assertEqual(result, fixture["lock"])
        self.assertEqual(result["selection"], {"positive_kept": 4, "negative_rejected": 7})
        self.assertEqual(result["negatives_sha256"], "a" * 64)
        self.assertTrue(fixture["out_npz"].is_file())
        self.assertEqual(fixture["out_npz"].read_bytes(), fixture["bank_path"].read_bytes())

    def test_tampered_bank_bytes_are_rejected(self) -> None:
        fixture = _write_fixture(self.tmp / "bank_tamper")
        fixture["bank_path"].write_bytes(fixture["bank_path"].read_bytes() + b"x")
        with self.assertRaisesRegex(ValueError, "bank_sha256"):
            self._install(fixture)
        self.assertFalse(fixture["out_npz"].exists())

    def test_tampered_lock_hash_or_data_hash_is_rejected(self) -> None:
        for name, overrides in (
            ("bank_hash", {"bank_sha256": "0" * 64}),
            ("data_hash", {"data_sha256": "0" * 64}),
        ):
            with self.subTest(name=name):
                fixture = _write_fixture(self.tmp / name, lock_overrides=overrides)
                with self.assertRaisesRegex(ValueError, "sha256"):
                    self._install(fixture)
                self.assertFalse(fixture["out_npz"].exists())

    def test_modified_split_csv_is_rejected(self) -> None:
        fixture = _write_fixture(self.tmp / "split_changed")
        fixture["split_csv"].write_text(
            fixture["split_csv"].read_text(encoding="utf-8") + "data/fake_train/new.jpg,apple__healthy,train\n",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "data_sha256"):
            self._install(fixture)

    def test_schema_backbone_seed_must_match_exactly(self) -> None:
        cases = (
            ("schema", {"schema": 2}, {}, "schema"),
            ("schema_bool", {"schema": True}, {}, "schema"),
            ("backbone", {"backbone": "efficientnet_b0"}, {}, "backbone"),
            ("seed", {"seed": 43}, {}, "seed"),
            ("seed_bool", {"seed": True}, {}, "seed"),
        )
        for name, overrides, kwargs, pattern in cases:
            with self.subTest(name=name):
                fixture = _write_fixture(self.tmp / name, lock_overrides=overrides)
                with self.assertRaisesRegex(ValueError, pattern):
                    self._install(fixture, **kwargs)

    def test_wrong_threshold_is_rejected_but_float32_equivalent_passes(self) -> None:
        bad = _write_fixture(self.tmp / "bad_threshold", npz_threshold=0.746, lock_threshold=0.745)
        with self.assertRaisesRegex(ValueError, "threshold"):
            self._install(bad)
        self.assertFalse(bad["out_npz"].exists())

        ok = _write_fixture(
            self.tmp / "float32_threshold",
            npz_threshold=0.745,
            lock_threshold=float(np.float32(0.745)),
        )
        result = self._install(ok)
        self.assertEqual(result["threshold"], float(np.float32(0.745)))

    def test_count_lengths_and_embedding_dimension_are_checked(self) -> None:
        bad_count = _write_fixture(self.tmp / "count", count=2)
        with self.assertRaisesRegex(ValueError, "count"):
            self._install(bad_count)

        bad_labels = _write_fixture(
            self.tmp / "labels_len",
            labels=["apple__healthy", "apple__healthy"],
        )
        with self.assertRaisesRegex(ValueError, "count"):
            self._install(bad_labels)

        bad_dim = _write_fixture(self.tmp / "dim", dim=128)
        with self.assertRaisesRegex(ValueError, "维度"):
            self._install(bad_dim)

    def test_reference_paths_must_be_unique_train_rows_with_matching_labels(self) -> None:
        cases = (
            ("val_path", ["data/fake_val/leaf_v.jpg", "data/fake_train/leaf_b.jpg", "data/fake_train/leaf_c.jpg"], None, "train"),
            ("test_path", ["data/fake_test/leaf_t.jpg", "data/fake_train/leaf_b.jpg", "data/fake_train/leaf_c.jpg"], None, "train"),
            ("missing_path", ["data/fake_train/missing.jpg", "data/fake_train/leaf_b.jpg", "data/fake_train/leaf_c.jpg"], None, "train"),
            ("duplicate", ["data/fake_train/leaf_a.jpg", "data/fake_train/leaf_a.jpg", "data/fake_train/leaf_c.jpg"], None, "重复"),
            ("label", None, ["apple__healthy", "apple__healthy", "apple__healthy"], "标签"),
        )
        for name, paths, labels, pattern in cases:
            with self.subTest(name=name):
                fixture = _write_fixture(self.tmp / name, paths=paths, labels=labels)
                with self.assertRaisesRegex(ValueError, pattern):
                    self._install(fixture)
                self.assertFalse(fixture["out_npz"].exists())

    def test_fixed_top_level_fields_are_required(self) -> None:
        for field in ("selection", "negatives_sha256", "val_p01_similarity", "val_min_similarity"):
            with self.subTest(field=field):
                fixture = _write_fixture(self.tmp / f"missing_{field}", drop_fields=(field,))
                with self.assertRaisesRegex(ValueError, field):
                    self._install(fixture)

        bad_selection = _write_fixture(
            self.tmp / "selection_type",
            lock_overrides={"selection": ["not", "dict"]},
        )
        with self.assertRaisesRegex(ValueError, "selection"):
            self._install(bad_selection)

        empty_negatives = _write_fixture(
            self.tmp / "negatives_empty",
            lock_overrides={"negatives_sha256": ""},
        )
        with self.assertRaisesRegex(ValueError, "negatives_sha256"):
            self._install(empty_negatives)

    def test_bank_is_only_loaded_from_lock_directory(self) -> None:
        fixture = _write_fixture(self.tmp / "sibling")
        fixture["bank_path"].rename(fixture["root"] / "ood_reference.npz")
        with self.assertRaises(FileNotFoundError):
            self._install(fixture)


if __name__ == "__main__":
    unittest.main()

#!/usr/bin/env python3
"""evaluation/rejection.py 的独立回归测试（全部使用临时最小清单，不依赖 gitignored 数据）。"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

EVAL_DIR = Path(__file__).resolve().parent
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

import rejection  # noqa: E402

FIELD_CODES = ["apple__healthy", "apple__rust", "tomato__healthy"]
FULL_CODES = ["apple__apple_scab", "tomato__healthy", "tomato__mosaic_virus"]
LEGACY_CODES = list(rejection.CLASSES)


def _write_label_map(model_dir: Path, codes: list[str]) -> None:
    payload = {"classes": [{"index": i, "code": code} for i, code in enumerate(codes)]}
    (model_dir / "label_map.json").write_text(
        json.dumps(payload, ensure_ascii=False), encoding="utf-8"
    )


def _write_metrics(model_dir: Path, data_csv: str) -> None:
    payload = {"config": {"data_csv": data_csv}}
    (model_dir / "metrics.json").write_text(
        json.dumps(payload, ensure_ascii=False), encoding="utf-8"
    )


def _write_classes(path: Path, codes: list[str]) -> None:
    payload = {"classes": [{"index": i, "code": code} for i, code in enumerate(codes)]}
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def _write_split(path: Path, codes: list[str], split: str = "test") -> None:
    rows = ["path,label,split"]
    rows.extend(f"img/{code}.jpg,{code},{split}" for code in codes)
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


class _TempManifestsCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.data_dir = self.tmp / "data"
        self.data_dir.mkdir()
        self.field_split = self.data_dir / "field_split.csv"
        self.field_classes = self.data_dir / "field_classes.json"
        self.full_split = self.data_dir / "full_split.csv"
        self.full_classes = self.data_dir / "full_classes.json"
        self.v1_split = self.data_dir / "split.csv"
        self.negative_csv = self.data_dir / "negative_sources.csv"
        _write_split(self.field_split, FIELD_CODES)
        _write_classes(self.field_classes, FIELD_CODES)
        _write_split(self.full_split, FULL_CODES)
        _write_classes(self.full_classes, FULL_CODES)
        _write_split(self.v1_split, LEGACY_CODES)
        self.negative_csv.write_text(
            "path,category,url\nnegative/other.jpg,other,https://example.invalid/other.jpg\n",
            encoding="utf-8",
        )
        patcher = mock.patch.multiple(
            rejection,
            DATA_DIR=self.data_dir,
            SPLIT_CSV=self.v1_split,
            FULL_SPLIT_CSV=self.full_split,
            FULL_CLASSES_JSON=self.full_classes,
            FIELD_SPLIT_CSV=self.field_split,
            FIELD_CLASSES_JSON=self.field_classes,
            NEGATIVE_CSV=self.negative_csv,
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        self._model_seq = 0

    def _fake_model(self, codes: list[str], data_csv: str | None) -> Path:
        self._model_seq += 1
        model_dir = self.tmp / f"model_{self._model_seq}"
        model_dir.mkdir()
        _write_label_map(model_dir, codes)
        if data_csv is not None:
            _write_metrics(model_dir, data_csv)
        return model_dir


class ModelBindingTest(_TempManifestsCase):
    def test_v3_binds_field_manifests_from_windows_absolute_path(self) -> None:
        model_dir = self._fake_model(
            FIELD_CODES, r"C:\work\GreenWise\data\field_split.csv"
        )
        split_csv, classes_json, codes, label = rejection._model_manifest_binding(model_dir)
        self.assertEqual(split_csv, self.field_split)
        self.assertEqual(classes_json, self.field_classes)
        self.assertEqual(codes, FIELD_CODES)
        self.assertEqual(label, "V3")
        self.assertEqual(
            rejection._model_split_defaults(model_dir),
            (self.field_split, self.field_classes),
        )
        self.assertNotEqual(split_csv, self.full_split)

    def test_v3_missing_manifest_fails_explicitly(self) -> None:
        model_dir = self._fake_model(FIELD_CODES, "data/field_split.csv")
        with mock.patch.object(rejection, "FIELD_SPLIT_CSV", self.tmp / "missing.csv"):
            with self.assertRaises(FileNotFoundError):
                rejection._model_split_defaults(model_dir)

    def test_v3_split_label_not_in_classes_fails(self) -> None:
        rows = [{"path": "img/a.jpg", "label": "not_a_class", "split": "test"}]
        rows.extend(
            {"path": f"img/{code}.jpg", "label": code, "split": "test"}
            for code in FIELD_CODES
        )
        with self.assertRaises(ValueError):
            rejection._validate_selected_manifest(rows, FIELD_CODES, FIELD_CODES, "V3")

    def test_v3_label_map_mismatch_with_classes_fails(self) -> None:
        rows = [
            {"path": f"img/{code}.jpg", "label": code, "split": "test"}
            for code in FIELD_CODES
        ]
        with self.assertRaises(ValueError):
            rejection._validate_selected_manifest(rows, FIELD_CODES, FIELD_CODES[:-1], "V3")

    def test_v31_explicit_path_binds_same_directory_classes(self) -> None:
        v31 = self.data_dir / "field_v31"
        v31.mkdir()
        _write_split(v31 / "field_split.csv", FIELD_CODES)
        _write_classes(v31 / "field_classes.json", FIELD_CODES)
        model_dir = self._fake_model(
            FIELD_CODES, r"D:\work\data\field_v31\field_split.csv"
        )
        split_csv, classes_json, _codes, label = rejection._model_manifest_binding(model_dir)
        self.assertEqual(split_csv, v31 / "field_split.csv")
        self.assertEqual(classes_json, v31 / "field_classes.json")
        self.assertEqual(label, "V3.1")

    def test_v2_and_v1_bindings_preserved(self) -> None:
        v2_dir = self._fake_model(FULL_CODES, r"D:\work\data\full_split.csv")
        self.assertEqual(
            rejection._model_split_defaults(v2_dir),
            (self.full_split, self.full_classes),
        )
        v1_dir = self._fake_model(LEGACY_CODES, r"D:\work\data\split.csv")
        self.assertEqual(
            rejection._model_split_defaults(v1_dir),
            (self.v1_split, None),
        )

    def test_multi_codes_without_recognized_data_csv_fails(self) -> None:
        for data_csv in (None, "data/unknown_split.csv"):
            with self.subTest(data_csv=data_csv):
                model_dir = self._fake_model(["apple__healthy", "apple__rust"], data_csv)
                with self.assertRaises(ValueError):
                    rejection._model_split_defaults(model_dir)


class MainBoundaryTest(_TempManifestsCase):
    def setUp(self) -> None:
        super().setUp()
        self.model_dir = self._fake_model(FIELD_CODES, r"D:\work\data\field_split.csv")

    def _run_main(self, *extra: str) -> int:
        output = self.tmp / "out.json"
        with mock.patch.dict(os.environ, {"GREENWISE_VISION_DIR": str(self.model_dir)}):
            code = rejection.main(
                ["--per-class", "1", "--split", "test", "--output", str(output), *extra]
            )
        self.assertFalse(output.exists())
        return code

    def test_ambiguous_field_version_fails(self) -> None:
        _write_metrics(self.model_dir, "field_split.csv")
        self.assertEqual(self._run_main(), 1)

    def test_development_negatives_cannot_substitute_for_holdout(self) -> None:
        directory = self.data_dir / "field_ood_holdout"
        directory.mkdir()
        (directory / "negatives.csv").write_text(
            "path,crop\ndata/field_ood_dev/images/banana/1.jpg,banana\n", encoding="utf-8"
        )
        self.assertEqual(self._run_main("--field-holdout"), 1)

    def test_v2_must_not_reject_its_own_crops_as_field_negatives(self) -> None:
        self.model_dir = self._fake_model(FULL_CODES, "data/full_split.csv")
        self.assertEqual(self._run_main("--field-holdout"), 1)

    def test_empty_negatives_fail(self) -> None:
        self.negative_csv.write_text("path,category,url\n", encoding="utf-8")
        self.assertEqual(self._run_main(), 1)

    def test_split_overlap_fails_before_inference(self) -> None:
        code = FIELD_CODES[0]
        with self.field_split.open("a", encoding="utf-8") as handle:
            handle.write(f"img/{code}.jpg,{code},train\n")
        self.assertEqual(self._run_main(), 1)

    def test_explicit_split_override_not_matching_model_fails(self) -> None:
        code = self._run_main("--split-csv", str(self.full_split))
        self.assertEqual(code, 1)

    def test_explicit_classes_override_not_matching_model_fails(self) -> None:
        code = self._run_main("--classes-json", str(self.full_classes))
        self.assertEqual(code, 1)

    def test_missing_split_with_only_negatives_fails(self) -> None:
        code = self._run_main("--split", "__no_such_split__")
        self.assertEqual(code, 1)


class WorkerContractTest(unittest.TestCase):
    def test_worker_env_binds_model_and_isolates_images(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            model_dir = Path(raw) / "model"
            formal_images = str(rejection.ROOT / "artifacts" / "images")
            with mock.patch.dict(os.environ, {"GREENWISE_IMAGE_DIR": formal_images}):
                env = rejection._worker_env(model_dir)
        self.assertEqual(env["GREENWISE_VISION_DIR"], str(model_dir))
        self.assertNotEqual(env["GREENWISE_IMAGE_DIR"], formal_images)
        self.assertIn("rejection", Path(env["GREENWISE_IMAGE_DIR"]).name)

    def test_errors_are_not_a_pass(self) -> None:
        self.assertEqual(rejection._exit_code({"complete": True, "errors": 0}), 0)
        self.assertEqual(rejection._exit_code({"complete": False, "errors": 1}), 1)
        self.assertEqual(rejection._exit_code({"complete": True, "errors": 2}), 1)


if __name__ == "__main__":
    unittest.main()

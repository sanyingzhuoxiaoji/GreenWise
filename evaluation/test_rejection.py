#!/usr/bin/env python3
"""evaluation/rejection.py 的独立回归测试（不启动视觉 worker、不读图片）。"""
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


class ModelBindingTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _fake_model(self, codes: list[str], data_csv: str | None) -> Path:
        model_dir = self.tmp / "model"
        model_dir.mkdir()
        _write_label_map(model_dir, codes)
        if data_csv is not None:
            _write_metrics(model_dir, data_csv)
        return model_dir

    def test_v3_final_models_bind_field_manifests(self) -> None:
        for name in ("M1_resnet18_final", "M2_efficientnet_b0_final"):
            model_dir = rejection.ROOT / "artifacts" / "experiments" / name
            if not model_dir.is_dir():
                continue
            with self.subTest(model=name):
                split_csv, classes_json = rejection._model_split_defaults(model_dir)
                self.assertEqual(split_csv, rejection.FIELD_SPLIT_CSV)
                self.assertEqual(classes_json, rejection.FIELD_CLASSES_JSON)
                self.assertNotEqual(split_csv, rejection.FULL_SPLIT_CSV)

    def test_v3_windows_absolute_data_csv_identifies_field_split(self) -> None:
        codes = rejection._load_class_codes(rejection.FIELD_CLASSES_JSON)
        model_dir = self._fake_model(
            codes, r"C:\work\GreenWise\data\field_split.csv"
        )
        split_csv, classes_json = rejection._model_split_defaults(model_dir)
        self.assertEqual(split_csv, rejection.FIELD_SPLIT_CSV)
        self.assertEqual(classes_json, rejection.FIELD_CLASSES_JSON)

    def test_v3_missing_manifest_fails_explicitly(self) -> None:
        codes = rejection._load_class_codes(rejection.FIELD_CLASSES_JSON)
        model_dir = self._fake_model(codes, "data/field_split.csv")
        with mock.patch.object(rejection, "FIELD_SPLIT_CSV", self.tmp / "missing.csv"):
            with self.assertRaises(FileNotFoundError):
                rejection._model_split_defaults(model_dir)

    def test_v3_split_label_not_in_classes_fails(self) -> None:
        codes = rejection._load_class_codes(rejection.FIELD_CLASSES_JSON)
        rows = [{"path": "img/a.jpg", "label": "not_a_class", "split": "test"}]
        rows.extend({"path": f"img/{code}.jpg", "label": code, "split": "test"} for code in codes)
        with self.assertRaises(ValueError):
            rejection._validate_selected_manifest(rows, codes, codes, "V3")

    def test_v3_label_map_mismatch_with_classes_fails(self) -> None:
        codes = rejection._load_class_codes(rejection.FIELD_CLASSES_JSON)
        rows = [{"path": f"img/{code}.jpg", "label": code, "split": "test"} for code in codes]
        with self.assertRaises(ValueError):
            rejection._validate_selected_manifest(rows, codes, codes[:-1], "V3")

    def test_v31_explicit_path_binds_same_directory_classes(self) -> None:
        data_dir = self.tmp / "data"
        v31 = data_dir / "field_v31"
        v31.mkdir(parents=True)
        (v31 / "field_split.csv").write_text("path,label,split\n", encoding="utf-8")
        (v31 / "field_classes.json").write_text('{"classes": []}', encoding="utf-8")
        codes = rejection._load_class_codes(rejection.FIELD_CLASSES_JSON)
        model_dir = self._fake_model(codes, r"D:\work\data\field_v31\field_split.csv")
        with mock.patch.object(rejection, "DATA_DIR", data_dir):
            split_csv, classes_json, _codes, label = rejection._model_manifest_binding(model_dir)
        self.assertEqual(split_csv, v31 / "field_split.csv")
        self.assertEqual(classes_json, v31 / "field_classes.json")
        self.assertEqual(label, "V3.1")

    def test_existing_v3_path_still_binds_original_manifests(self) -> None:
        codes = rejection._load_class_codes(rejection.FIELD_CLASSES_JSON)
        model_dir = self._fake_model(codes, r"D:\work\data\field_split.csv")
        split_csv, classes_json, _codes, label = rejection._model_manifest_binding(model_dir)
        self.assertEqual(split_csv, rejection.FIELD_SPLIT_CSV)
        self.assertEqual(classes_json, rejection.FIELD_CLASSES_JSON)
        self.assertEqual(label, "V3")

    def test_v2_and_v1_bindings_preserved(self) -> None:
        v2_codes = rejection._load_class_codes(rejection.FULL_CLASSES_JSON)
        v2_dir = self._fake_model(v2_codes, r"D:\work\data\full_split.csv")
        self.assertEqual(
            rejection._model_split_defaults(v2_dir),
            (rejection.FULL_SPLIT_CSV, rejection.FULL_CLASSES_JSON),
        )

        v1_dir = self.tmp / "v1"
        v1_dir.mkdir()
        _write_label_map(v1_dir, list(rejection.CLASSES))
        _write_metrics(v1_dir, r"D:\work\data\split.csv")
        self.assertEqual(
            rejection._model_split_defaults(v1_dir),
            (rejection.SPLIT_CSV, None),
        )

    def test_multi_codes_without_recognized_data_csv_fails(self) -> None:
        for index, data_csv in enumerate((None, "data/unknown_split.csv")):
            with self.subTest(data_csv=data_csv):
                model_dir = self.tmp / f"model_{index}"
                model_dir.mkdir()
                _write_label_map(model_dir, ["apple__healthy", "apple__rust"])
                if data_csv is not None:
                    _write_metrics(model_dir, data_csv)
                with self.assertRaises(ValueError):
                    rejection._model_split_defaults(model_dir)


class MainBoundaryTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.model_dir = self.tmp / "model"
        self.model_dir.mkdir()
        codes = rejection._load_class_codes(rejection.FIELD_CLASSES_JSON)
        _write_label_map(self.model_dir, codes)
        _write_metrics(self.model_dir, r"D:\work\data\field_split.csv")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _run_main(self, *extra: str) -> int:
        output = self.tmp / "out.json"
        with mock.patch.dict(os.environ, {"GREENWISE_VISION_DIR": str(self.model_dir)}):
            code = rejection.main(
                ["--per-class", "1", "--split", "test", "--output", str(output), *extra]
            )
        self.assertFalse(output.exists())
        return code

    def test_explicit_split_override_not_matching_model_fails(self) -> None:
        code = self._run_main("--split-csv", str(rejection.FULL_SPLIT_CSV))
        self.assertEqual(code, 1)

    def test_explicit_classes_override_not_matching_model_fails(self) -> None:
        code = self._run_main("--classes-json", str(rejection.FULL_CLASSES_JSON))
        self.assertEqual(code, 1)

    def test_missing_split_with_only_negatives_fails(self) -> None:
        code = self._run_main("--split", "__no_such_split__")
        self.assertEqual(code, 1)


class WorkerContractTest(unittest.TestCase):
    def test_worker_env_binds_model_and_isolates_images(self) -> None:
        formal_images = str(rejection.ROOT / "artifacts" / "images")
        model_dir = rejection.ROOT / "artifacts" / "experiments" / "M2_efficientnet_b0_final"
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

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

import vision.worker as worker
from vision.common import (
    OPTIONAL_PUBLISH_ARTIFACTS,
    PUBLISH_ARTIFACTS,
    GradCAM,
    build_model,
    is_field_split_metrics,
    resolve_backbone,
    verify_artifact_manifest,
    verify_manifest_entry,
    write_artifact_manifest,
)


class MetadataTests(unittest.TestCase):
    def test_v3_identity_handles_windows_paths(self) -> None:
        metrics = {
            "config": {
                "backbone": "efficientnet_b0",
                "data_csv": r"D:\通识\智能数据分析\期末综合作业\GreenWise\data\field_split.csv",
            }
        }
        self.assertEqual(resolve_backbone(metrics), "efficientnet_b0")
        self.assertTrue(is_field_split_metrics(metrics))

    def test_legacy_metrics_default_to_resnet18(self) -> None:
        metrics = {"config": {"data_csv": r"D:\data\split.csv"}}
        self.assertEqual(resolve_backbone(metrics), "resnet18")
        self.assertFalse(is_field_split_metrics(metrics))
        self.assertTrue(is_field_split_metrics({"config": {"data_csv": "data/field_split.csv"}}))

    def test_unsupported_backbone_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            resolve_backbone({"config": {"backbone": "vit_b16"}})


class GradCamTests(unittest.TestCase):
    def test_resnet_and_efficientnet_target_layers(self) -> None:
        import torch

        cases = (("resnet18", "layer4"), ("efficientnet_b0", "features[-1]"))
        for backbone, expected_name in cases:
            model = build_model(3, pretrained=False, backbone=backbone)
            cam = GradCAM(model)
            try:
                self.assertEqual(cam.target_name, expected_name)
                heat, idx = cam.generate(torch.randn(1, 3, 64, 64), 1)
            finally:
                cam.close()
            self.assertEqual(idx, 1)
            self.assertEqual(heat.shape, (224, 224))
            self.assertTrue(np.isfinite(heat).all())


class CropConflictTests(unittest.TestCase):
    CLASSES = ["apple__healthy", "apple__rust", "tomato__healthy", "tomato__late_blight"]
    ZH = {"apple__rust": "苹果锈病", "tomato__late_blight": "番茄晚疫病"}

    def test_v3_crop_conflict_keeps_global_confidence_and_conditional_distribution(self) -> None:
        logits = np.array([0.1, 5.0, 0.2, 1.0])
        plan = worker._diagnose_probabilities(
            self.CLASSES, self.ZH, logits, 1.0, "tomato", is_field_model=True
        )
        crop_info = plan["crop_info"]
        self.assertTrue(crop_info["global_conflict"])
        self.assertTrue(crop_info["warning"])
        self.assertEqual(crop_info["global_label"], "apple__rust")
        self.assertEqual(crop_info["global_label_zh"], "苹果锈病")
        self.assertAlmostEqual(crop_info["global_confidence"], round(float(plan["global_probs"][1]), 4))
        self.assertEqual(plan["top_idx"], 3)
        self.assertLess(plan["global_probs"][3], plan["global_probs"][1])
        self.assertAlmostEqual(float(plan["conditional_probs"].sum()), 1.0, places=6)
        self.assertAlmostEqual(plan["cond_map"][3], float(plan["conditional_probs"].max()))

    def test_v2_crop_output_unchanged(self) -> None:
        logits = np.array([0.1, 5.0, 0.2, 1.0])
        plan = worker._diagnose_probabilities(
            self.CLASSES, self.ZH, logits, 1.0, "tomato", is_field_model=False
        )
        self.assertEqual(set(plan["crop_info"]), {"code", "class_count", "warning"})
        self.assertIsNone(plan["crop_info"]["warning"])
        self.assertEqual(plan["top_idx"], 3)

    def test_unknown_crop_rejected(self) -> None:
        with self.assertRaises(ValueError):
            worker._diagnose_probabilities(
                self.CLASSES, self.ZH, np.zeros(4), 1.0, "grape", is_field_model=True
            )

    def test_classify_logits_exposes_shared_fields(self) -> None:
        engine = worker.VisionEngine.__new__(worker.VisionEngine)
        engine.classes = list(self.CLASSES)
        engine.labels_zh = dict(self.ZH)
        engine.temperature = 1.0
        engine.threshold = 0.6
        engine.is_field_model = True
        result = engine.classify_logits(np.array([0.1, 5.0, 0.2, 1.0]), crop="tomato")
        for key in (
            "label",
            "confidence",
            "conditional_confidence",
            "uncertain",
            "top3",
            "distribution",
            "crop",
            "threshold",
        ):
            self.assertIn(key, result)
        self.assertTrue(result["uncertain"])
        self.assertTrue(result["crop"]["warning"])
        self.assertEqual(result["label"], "tomato__late_blight")
        self.assertAlmostEqual(result["confidence"], round(result["distribution"][0]["confidence"], 4))


class ManifestAndOodTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(dir=".cache")
        self.dir = Path(self._tmp.name).resolve() / "artifacts"
        self.dir.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _engine(self) -> worker.VisionEngine:
        with mock.patch.dict(os.environ, {"GREENWISE_VISION_DIR": str(self.dir)}):
            return worker.VisionEngine()

    def test_manifest_with_ood_is_verified_and_legacy_six_still_work(self) -> None:
        for name in PUBLISH_ARTIFACTS:
            (self.dir / name).write_text(f"content-{name}", encoding="utf-8")
        write_artifact_manifest(self.dir, PUBLISH_ARTIFACTS)
        self.assertTrue(verify_artifact_manifest(self.dir, required=True))
        self.assertIsNone(verify_manifest_entry(self.dir, OPTIONAL_PUBLISH_ARTIFACTS[0]))

        ood = self.dir / OPTIONAL_PUBLISH_ARTIFACTS[0]
        ood.write_bytes(b"ood-reference")
        write_artifact_manifest(self.dir, (*PUBLISH_ARTIFACTS, ood.name))
        self.assertTrue(verify_artifact_manifest(self.dir, required=True))
        self.assertTrue(verify_manifest_entry(self.dir, ood.name))
        ood.write_bytes(b"tampered")
        self.assertFalse(verify_artifact_manifest(self.dir, required=True))
        self.assertFalse(verify_manifest_entry(self.dir, ood.name))

    def test_ood_dimension_mismatch_fails_before_loading_backbone(self) -> None:
        (self.dir / "metrics.json").write_text(
            json.dumps({"config": {"backbone": "efficientnet_b0", "data_csv": "data/field_split.csv"}}),
            encoding="utf-8",
        )
        np.savez(
            self.dir / "ood_reference.npz",
            embeddings=np.zeros((4, 512), dtype=np.float16),
            threshold=np.array([0.6], dtype=np.float32),
        )
        engine = self._engine()
        with mock.patch.object(
            worker, "build_imagenet_backbone", side_effect=AssertionError("must not load backbone")
        ):
            with self.assertRaisesRegex(RuntimeError, "不匹配"):
                engine._ensure_ood()

    def test_corrupt_ood_reference_fails_explicitly(self) -> None:
        (self.dir / "metrics.json").write_text(
            json.dumps({"config": {"backbone": "resnet18", "data_csv": "data/split.csv"}}),
            encoding="utf-8",
        )
        (self.dir / "ood_reference.npz").write_bytes(b"not a npz file")
        engine = self._engine()
        with self.assertRaisesRegex(RuntimeError, "损坏"):
            engine._ensure_ood()

    def test_quality_checks_ood_before_loading_classifier(self) -> None:
        (self.dir / "metrics.json").write_text(
            json.dumps({"config": {"backbone": "efficientnet_b0", "data_csv": "data/field_split.csv"}}),
            encoding="utf-8",
        )
        np.savez(
            self.dir / "ood_reference.npz",
            embeddings=np.zeros((4, 512), dtype=np.float16),
            threshold=np.array([0.6], dtype=np.float32),
        )
        image_path = Path(self._tmp.name) / "leaf.jpg"
        arr = np.zeros((128, 128, 3), dtype=np.uint8)
        arr[..., 1] = 180
        arr[::8, ::8, 0] = 120
        Image.fromarray(arr, mode="RGB").save(image_path, format="JPEG")
        rel_path = image_path.resolve().relative_to(worker.ROOT).as_posix()
        engine = self._engine()
        with mock.patch.object(worker, "load_checkpoint", side_effect=AssertionError("classifier loaded")):
            with self.assertRaisesRegex(RuntimeError, "不匹配"):
                engine.op_quality(rel_path)


class FieldScopeTests(unittest.TestCase):
    SCOPE = worker._load_field_scope()
    EXTRA = [
        "apple__mosaic_virus",
        "bean__mosaic_virus",
        "corn__gray_leaf_spot",
        "cucumber__bacterial_wilt",
        "grape__leaf_spot",
        "tomato__bacterial_leaf_spot",
        "tomato__late_blight",
        "tomato__septoria_leaf_spot",
    ]
    CLASSES = SCOPE + EXTRA
    ZH = {code: code for code in CLASSES}

    def _engine(self) -> worker.VisionEngine:
        engine = worker.VisionEngine.__new__(worker.VisionEngine)
        engine.classes = list(self.CLASSES)
        engine.labels_zh = dict(self.ZH)
        engine.temperature = 1.0
        engine.threshold = 0.6
        engine.is_field_model = True
        engine.scope_enabled = True
        engine.scope_codes = list(self.SCOPE)
        return engine

    def _logits(self, *ranked: str) -> np.ndarray:
        values = np.zeros(len(self.CLASSES), dtype=np.float64)
        for score, code in zip((9.0, 6.0, 3.0, 1.0), ranked):
            values[self.CLASSES.index(code)] = score
        return values

    def test_scope_file_is_eighteen_classes_across_six_crops(self) -> None:
        self.assertEqual(len(self.SCOPE), 18)
        crops: dict[str, int] = {}
        for code in self.SCOPE:
            crops[code.split("__", 1)[0]] = crops.get(code.split("__", 1)[0], 0) + 1
        self.assertEqual(len(crops), 6)
        self.assertTrue(all(count == 3 for count in crops.values()))

    def test_global_unsupported_top_is_rejected_without_label(self) -> None:
        engine = self._engine()
        result = engine.classify_logits(self._logits("tomato__late_blight", "tomato__healthy"))
        self.assertTrue(result["out_of_scope"])
        self.assertTrue(result["uncertain"])
        self.assertEqual(result["top3"], [])
        self.assertEqual(result["distribution"], [])
        self.assertNotIn("label", result)
        self.assertNotIn("label_zh", result)
        self.assertNotIn("heatmap", result)
        self.assertTrue(result["reason"])
        self.assertNotIn("late_blight", result["reason"])
        self.assertNotIn("晚疫", result["reason"])

    def test_crop_unsupported_top_is_rejected_even_with_scoped_runner_up(self) -> None:
        engine = self._engine()
        result = engine.classify_logits(
            self._logits("tomato__late_blight", "tomato__healthy"), crop="tomato"
        )
        self.assertTrue(result["out_of_scope"])
        self.assertNotIn("label", result)
        self.assertEqual(result["distribution"], [])

    def test_scoped_global_distribution_only_contains_supported_classes(self) -> None:
        engine = self._engine()
        logits = self._logits("apple__rust", "apple__mosaic_virus", "tomato__late_blight")
        result = engine.classify_logits(logits)
        self.assertFalse(result.get("out_of_scope"))
        self.assertEqual(result["label"], "apple__rust")
        self.assertEqual(len(result["distribution"]), 18)
        self.assertEqual(len(result["top3"]), 3)
        self.assertTrue(all(item["label"] in self.SCOPE for item in result["distribution"]))
        probs = worker.softmax_np(logits[None, :], 1.0)[0]
        self.assertAlmostEqual(result["confidence"], round(float(probs[self.CLASSES.index("apple__rust")]), 4))

    def test_crop_conflict_keeps_global_confidence_and_three_class_conditional(self) -> None:
        engine = self._engine()
        logits = self._logits("apple__rust", "tomato__healthy", "tomato__early_blight")
        result = engine.classify_logits(logits, crop="tomato")
        self.assertFalse(result.get("out_of_scope"))
        self.assertTrue(result["crop"]["global_conflict"])
        self.assertTrue(result["crop"]["warning"])
        self.assertTrue(result["uncertain"])
        self.assertEqual(result["crop"]["class_count"], 3)
        self.assertEqual(result["label"], "tomato__healthy")
        self.assertEqual(result["global_label"], "apple__rust")
        self.assertEqual(len(result["distribution"]), 3)
        self.assertTrue(all(item["label"] in self.SCOPE for item in result["distribution"]))
        self.assertTrue(all(item["label"].startswith("tomato__") for item in result["distribution"]))
        self.assertAlmostEqual(
            sum(item["conditional_confidence"] for item in result["distribution"]), 1.0, places=3
        )
        probs = worker.softmax_np(logits[None, :], 1.0)[0]
        self.assertAlmostEqual(
            result["confidence"], round(float(probs[self.CLASSES.index("tomato__healthy")]), 4)
        )
        self.assertAlmostEqual(result["confidence"], result["distribution"][0]["confidence"])

    def test_unsupported_global_top_rejects_even_with_supported_crop_top(self) -> None:
        engine = self._engine()
        logits = self._logits("apple__mosaic_virus", "tomato__healthy", "tomato__early_blight")
        result = engine.classify_logits(logits, crop="tomato")
        self.assertTrue(result["out_of_scope"])
        self.assertTrue(result["uncertain"])
        self.assertEqual(result["top3"], [])
        self.assertEqual(result["distribution"], [])
        self.assertNotIn("label", result)
        self.assertNotIn("mosaic", result["reason"])
        self.assertNotIn("healthy", result["reason"])

    def test_scope_class_table_mismatch_fails_explicitly(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "不一致"):
            worker._validate_scope_classes(self.SCOPE[:-1], self.SCOPE)
        with self.assertRaisesRegex(RuntimeError, "不一致"):
            worker._validate_scope_classes(self.SCOPE + ["apple__rust"], self.SCOPE)

    def test_model_class_table_mismatch_fails_before_checkpoint_load(self) -> None:
        with tempfile.TemporaryDirectory(dir=".cache") as tmp:
            d = Path(tmp).resolve() / "artifacts"
            d.mkdir(parents=True)
            (d / "metrics.json").write_text(
                json.dumps({"config": {"backbone": "efficientnet_b0", "data_csv": "data/field_split.csv"}}),
                encoding="utf-8",
            )
            (d / "best.pt").write_bytes(b"x")
            (d / "calibration.json").write_text("{}", encoding="utf-8")
            (d / "label_map.json").write_text(
                json.dumps({"classes": [{"code": c, "zh": c} for c in self.SCOPE[:-1]]}),
                encoding="utf-8",
            )
            with mock.patch.dict(
                os.environ,
                {"GREENWISE_VISION_DIR": str(d), "GREENWISE_FIELD_SCOPE": "1"},
            ), mock.patch.object(worker, "_artifacts_complete", return_value=True), mock.patch.object(
                worker, "load_checkpoint", side_effect=AssertionError("checkpoint must not load")
            ):
                engine = worker.VisionEngine()
                with self.assertRaisesRegex(RuntimeError, "不一致"):
                    engine._ensure_model()

    def test_scope_rejects_wrong_backbone_or_non_field_model(self) -> None:
        with tempfile.TemporaryDirectory(dir=".cache") as tmp:
            d = Path(tmp).resolve() / "artifacts"
            d.mkdir(parents=True)
            with mock.patch.dict(
                os.environ,
                {"GREENWISE_VISION_DIR": str(d), "GREENWISE_FIELD_SCOPE": "1"},
            ):
                (d / "metrics.json").write_text(
                    json.dumps({"config": {"backbone": "resnet18", "data_csv": "data/field_split.csv"}}),
                    encoding="utf-8",
                )
                engine = worker.VisionEngine()
                with self.assertRaisesRegex(RuntimeError, "主干"):
                    engine._ensure_metadata()
                with self.assertRaisesRegex(RuntimeError, "主干"):
                    engine._ensure_metadata()
                (d / "metrics.json").write_text(
                    json.dumps({"config": {"backbone": "efficientnet_b0", "data_csv": "data/split.csv"}}),
                    encoding="utf-8",
                )
                engine = worker.VisionEngine()
                with self.assertRaisesRegex(RuntimeError, "田间"):
                    engine._ensure_metadata()

    def test_scope_disabled_keeps_legacy_behaviour(self) -> None:
        logits = self._logits("tomato__late_blight", "tomato__healthy")
        plan = worker._diagnose_probabilities(self.CLASSES, self.ZH, logits, 1.0, None, True)
        self.assertFalse(plan["out_of_scope"])
        self.assertEqual(plan["top_idx"], self.CLASSES.index("tomato__late_blight"))
        self.assertEqual(len(plan["distribution"] if "distribution" in plan else plan["order"]), 26)

    def test_similar_cases_only_include_scoped_labels(self) -> None:
        import torch

        engine = self._engine()
        engine.case_emb = np.array(
            [[1.0, 0.0], [0.8, 0.6], [0.0, 1.0], [0.6, 0.8]], dtype=np.float32
        )
        engine.case_labels = [
            "tomato__late_blight",
            "apple__healthy",
            "apple__mosaic_virus",
            "tomato__healthy",
        ]
        engine.case_paths = ["a.jpg", "b.jpg", "c.jpg", "d.jpg"]
        engine.device = torch.device("cpu")
        engine.model = object()
        image = Image.new("RGB", (32, 32), (40, 160, 40))
        with mock.patch.object(worker, "resolve_project_path", return_value=Path("dummy.jpg")), mock.patch.object(
            worker, "load_image_rgb", return_value=image
        ), mock.patch.object(worker, "center_crop_rgb", return_value=image), mock.patch.object(
            worker, "image_to_tensor", return_value=torch.zeros(1, 3, 224, 224)
        ), mock.patch.object(
            worker, "forward_features", return_value=torch.tensor([[1.0, 0.0]])
        ), mock.patch.object(
            worker, "atomic_save_image"
        ), mock.patch.object(
            worker.VisionEngine, "_ensure_model", lambda self: None
        ), mock.patch.object(
            worker.VisionEngine, "_ensure_cases", lambda self: None
        ):
            result = engine.op_similar("dummy.jpg", k=2)
        self.assertEqual([m["label"] for m in result["matches"]], ["apple__healthy", "tomato__healthy"])

    def test_diagnose_out_of_scope_skips_gradcam_and_heatmap(self) -> None:
        import torch

        engine = self._engine()
        engine.device = torch.device("cpu")
        logits = self._logits("tomato__late_blight", "tomato__healthy")
        engine.model = mock.Mock(return_value=torch.tensor(np.asarray([logits]), dtype=torch.float32))
        engine.gradcam = mock.Mock()
        engine.gradcam.generate.side_effect = AssertionError("GradCAM must not run")
        image = Image.new("RGB", (32, 32), (40, 160, 40))
        with mock.patch.object(worker, "resolve_project_path", return_value=Path("dummy.jpg")), mock.patch.object(
            worker, "load_image_rgb", return_value=image
        ), mock.patch.object(worker, "center_crop_rgb", return_value=image), mock.patch.object(
            worker, "image_to_tensor", return_value=torch.zeros(1, 3, 224, 224)
        ), mock.patch.object(
            worker.VisionEngine,
            "_assess",
            lambda self, img: {"pass": True, "reason": "图像质量合格"},
        ), mock.patch.object(
            worker.VisionEngine, "_ensure_model", lambda self: None
        ), mock.patch.object(
            worker, "atomic_save_image"
        ) as save:
            result = engine.op_diagnose("dummy.jpg")
        self.assertTrue(result["ok"])
        self.assertTrue(result["out_of_scope"])
        self.assertTrue(result["uncertain"])
        self.assertEqual(result["top3"], [])
        self.assertEqual(result["distribution"], [])
        self.assertNotIn("label", result)
        self.assertNotIn("heatmap", result)
        engine.gradcam.generate.assert_not_called()
        save.assert_not_called()


if __name__ == "__main__":
    unittest.main()

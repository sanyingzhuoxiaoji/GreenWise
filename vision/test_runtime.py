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


if __name__ == "__main__":
    unittest.main()

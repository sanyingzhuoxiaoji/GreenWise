import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from vision.common import CLASSES, write_artifact_manifest
from vision.train import (
    build_final_config,
    ensure_final_output_dir,
    load_dev_provenance,
    main,
    publish_artifact_names,
    validate_final_lock,
)

ROOT = Path(__file__).resolve().parent.parent


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _dev_config(architecture: str = "efficientnet_b0") -> dict:
    return {
        "mode": "dev",
        "backbone": architecture,
        "freeze_epochs": 3,
        "head_lr": 0.001,
        "epochs": 30,
        "patience": 7,
        "batch_size": 32,
        "lr": 0.0001,
        "weight_decay": 0.0001,
        "optimizer": "AdamW",
        "scheduler": "CosineAnnealingLR",
        "loss": "weighted CrossEntropyLoss",
        "amp": True,
        "img_size": 224,
        "seed": 42,
        "workers": 2,
        "device": "cuda",
        "temperature_limit_c": 90.0,
        "temperature_interval_s": 1.0,
        "data_csv": "data/field_split.csv",
        "external_csv": None,
        "best_epoch": 17,
        "epochs_completed": 24,
        "early_stopped": True,
    }


def _dev_history(epochs: int = 24) -> list[dict]:
    return [
        {
            "epoch": epoch + 1,
            "train_loss": 2.0 - epoch * 0.02,
            "val_loss": 1.8 - epoch * 0.02,
            "val_accuracy": 0.5 + epoch * 0.01,
            "val_macro_f1": 0.45 + epoch * 0.01,
        }
        for epoch in range(epochs)
    ]


def _write_dev_fixture(
    tmp: Path,
    *,
    architecture: str = "efficientnet_b0",
    classes: list[str] | None = None,
    config: dict | None = None,
    history: list[dict] | None = None,
    early_stopped: bool = True,
    epochs_no_improve: int = 7,
    embed_provenance: bool = False,
) -> dict:
    classes = list(CLASSES if classes is None else classes)
    dev_dir = tmp / "dev"
    dev_dir.mkdir(parents=True, exist_ok=True)
    data_csv = tmp / "field_split.csv"
    data_csv.write_text("path,label,split\n", encoding="utf-8")
    weights = dev_dir / "best.pt"
    weights.write_bytes(b"dev-weights-v1")
    cfg = _dev_config(architecture) if config is None else dict(config)
    if config is None:
        cfg["data_csv"] = str(data_csv)
    hist = _dev_history() if history is None else history
    metrics = {
        "mode": "dev",
        "classes": classes,
        "config": cfg,
        "history": hist,
        "early_stopped": early_stopped,
        "epochs_without_improvement": epochs_no_improve,
        "best_epoch": cfg.get("best_epoch", 17),
        "epochs_completed": cfg.get("epochs_completed", 24),
        "best_val_macro_f1": 0.6955,
    }
    (dev_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False), encoding="utf-8")
    lock = {
        "mode": "dev",
        "architecture": architecture,
        "img_size": 224,
        "classes": classes,
        "data_csv": str(data_csv),
        "data_sha256": _sha256(data_csv),
        "weights_path": str(weights),
        "weights_sha256": _sha256(weights),
        "best_epoch": metrics["best_epoch"],
        "epochs_completed": metrics["epochs_completed"],
        "val_macro_f1": 0.6955,
        "calibration": {"temperature": 1.5, "confidence_threshold": 0.5},
    }
    if embed_provenance:
        lock.update(
            {
                "config": cfg,
                "history": hist,
                "early_stopped": early_stopped,
                "epochs_without_improvement": epochs_no_improve,
            }
        )
    lock_path = dev_dir / "dev_lock.json"
    lock_path.write_text(json.dumps(lock, ensure_ascii=False), encoding="utf-8")
    return {
        "dev_dir": dev_dir,
        "metrics_path": dev_dir / "metrics.json",
        "lock_path": lock_path,
        "lock": lock,
        "weights": weights,
        "data_csv": data_csv,
        "config": cfg,
        "history": hist,
    }


class ProvenanceTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(dir=str(ROOT / ".cache"))
        self.tmp = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_old_lock_inherits_real_provenance_from_sibling_metrics(self) -> None:
        fx = _write_dev_fixture(self.tmp, embed_provenance=False)
        lock, weights = validate_final_lock(
            fx["lock_path"], list(CLASSES), fx["data_csv"], architecture="efficientnet_b0"
        )
        self.assertEqual(weights.resolve(), fx["weights"].resolve())
        provenance = load_dev_provenance(lock, fx["lock_path"], weights)
        self.assertEqual(provenance["config"], fx["config"])
        self.assertEqual(provenance["history"], fx["history"])
        self.assertTrue(provenance["early_stopped"])
        self.assertEqual(provenance["epochs_without_improvement"], 7)

    def test_new_lock_is_self_contained_without_metrics_file(self) -> None:
        fx = _write_dev_fixture(self.tmp, embed_provenance=True)
        fx["metrics_path"].unlink()
        provenance = load_dev_provenance(fx["lock"], fx["lock_path"], fx["weights"])
        self.assertEqual(provenance["config"], fx["config"])
        self.assertEqual(provenance["history"], fx["history"])
        self.assertTrue(provenance["early_stopped"])
        self.assertEqual(provenance["epochs_without_improvement"], 7)

    def test_missing_provenance_everywhere_raises(self) -> None:
        fx = _write_dev_fixture(self.tmp, embed_provenance=False)
        fx["metrics_path"].unlink()
        with self.assertRaisesRegex(ValueError, "无法继承训练配置"):
            load_dev_provenance(fx["lock"], fx["lock_path"], fx["weights"])

    def test_real_m2_artifacts_regression_metadata(self) -> None:
        dev_dir = ROOT / "artifacts" / "experiments" / "M2_efficientnet_b0"
        lock_path = dev_dir / "dev_lock.json"
        weights = dev_dir / "best.pt"
        if not (lock_path.is_file() and weights.is_file() and (dev_dir / "metrics.json").is_file()):
            self.skipTest("M2 dev artifacts not present")
        lock = json.loads(lock_path.read_text(encoding="utf-8"))
        self.assertNotIn("history", lock)  # old lock compatibility path
        provenance = load_dev_provenance(lock, lock_path, weights)
        cfg = provenance["config"]
        self.assertEqual(cfg["freeze_epochs"], 3)
        self.assertEqual(cfg["head_lr"], 0.001)
        self.assertEqual(cfg["epochs"], 30)
        self.assertEqual(cfg["patience"], 7)
        self.assertEqual(cfg["lr"], 0.0001)
        self.assertEqual(cfg["workers"], 2)
        self.assertEqual(len(provenance["history"]), 24)
        self.assertTrue(provenance["early_stopped"])
        self.assertEqual(provenance["epochs_without_improvement"], 7)

        external = ROOT / "data" / "field_external.csv"
        args = SimpleNamespace(
            mode="final",
            data=str(ROOT / "data" / "field_split.csv"),
            external=str(external),
            epochs=25,
            patience=5,
            lr=3e-4,
            workers=0,
            freeze_epochs=0,
            head_lr=None,
            backbone="efficientnet_b0",
        )
        final_cfg = build_final_config(provenance["config"], args, 17, 24, provenance["early_stopped"])
        for key in ("freeze_epochs", "head_lr", "epochs", "patience", "lr", "workers", "batch_size", "seed"):
            self.assertEqual(final_cfg[key], cfg[key])
        self.assertEqual(final_cfg["mode"], "final")
        self.assertEqual(final_cfg["external_csv"], str(external))
        self.assertEqual(final_cfg["best_epoch"], 17)
        self.assertEqual(final_cfg["epochs_completed"], 24)
        self.assertTrue(final_cfg["early_stopped"])

    def test_real_m1_old_config_without_backbone_still_inherits(self) -> None:
        dev_dir = ROOT / "artifacts" / "experiments" / "M1_resnet18"
        lock_path = dev_dir / "dev_lock.json"
        weights = dev_dir / "best.pt"
        if not (lock_path.is_file() and weights.is_file() and (dev_dir / "metrics.json").is_file()):
            self.skipTest("M1 dev artifacts not present")
        lock = json.loads(lock_path.read_text(encoding="utf-8"))
        provenance = load_dev_provenance(lock, lock_path, weights)
        self.assertEqual(provenance["config"]["epochs"], 25)
        self.assertEqual(len(provenance["history"]), 25)
        self.assertFalse(provenance["early_stopped"])
        self.assertEqual(provenance["epochs_without_improvement"], 2)

    def test_final_config_does_not_use_final_cli_defaults(self) -> None:
        fx = _write_dev_fixture(self.tmp)
        external = self.tmp / "field_external.csv"
        external.write_text("path,label\n", encoding="utf-8")
        args = SimpleNamespace(
            mode="final",
            data=str(fx["data_csv"]),
            external=str(external),
            epochs=25,
            patience=5,
            batch_size=16,
            lr=3e-4,
            workers=0,
            freeze_epochs=0,
            head_lr=None,
            backbone="efficientnet_b0",
        )
        final_cfg = build_final_config(fx["config"], args, 17, 24, True)
        self.assertEqual(final_cfg["epochs"], 30)
        self.assertEqual(final_cfg["patience"], 7)
        self.assertEqual(final_cfg["batch_size"], 32)
        self.assertEqual(final_cfg["lr"], 0.0001)
        self.assertEqual(final_cfg["workers"], 2)
        self.assertEqual(final_cfg["freeze_epochs"], 3)
        self.assertEqual(final_cfg["head_lr"], 0.001)
        self.assertEqual(final_cfg["mode"], "final")
        self.assertEqual(final_cfg["external_csv"], str(external))
        self.assertTrue(final_cfg["early_stopped"])

    def test_validate_final_lock_rejects_mismatches(self) -> None:
        fx = _write_dev_fixture(self.tmp)
        lock_path = fx["lock_path"]
        lock = dict(fx["lock"])

        other_csv = self.tmp / "other.csv"
        other_csv.write_text("path,label,split\nother,healthy,train\n", encoding="utf-8")
        other_weights = self.tmp / "other.pt"
        other_weights.write_bytes(b"other-weights")

        cases = [
            ("architecture", {**lock, "architecture": "resnet18"}, "架构"),
            ("data_csv", {**lock, "data_csv": str(other_csv)}, "data_csv"),
            ("data_sha256", {**lock, "data_sha256": "0" * 64}, "data_sha256"),
            ("weights_sha256", {**lock, "weights_sha256": "0" * 64}, "weights_sha256"),
            ("weights_path", {**lock, "weights_path": str(other_weights)}, "weights_sha256"),
        ]
        for name, payload, pattern in cases:
            with self.subTest(name=name):
                path = self.tmp / f"lock_{name}.json"
                path.write_text(json.dumps(payload), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, pattern):
                    validate_final_lock(path, list(CLASSES), fx["data_csv"], architecture="efficientnet_b0")

    def test_lock_metrics_mismatch_rejected(self) -> None:
        fx = _write_dev_fixture(self.tmp)
        metrics = json.loads(fx["metrics_path"].read_text(encoding="utf-8"))
        metrics["config"] = {**metrics["config"], "backbone": "resnet18"}
        fx["metrics_path"].write_text(json.dumps(metrics), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "架构与对应 metrics"):
            load_dev_provenance(fx["lock"], fx["lock_path"], fx["weights"])

        fx2 = _write_dev_fixture(self.tmp / "second")
        metrics2 = json.loads(fx2["metrics_path"].read_text(encoding="utf-8"))
        metrics2["best_epoch"] = 3
        fx2["metrics_path"].write_text(json.dumps(metrics2), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "best_epoch"):
            load_dev_provenance(fx2["lock"], fx2["lock_path"], fx2["weights"])

    def test_final_output_dir_same_as_dev_rejected(self) -> None:
        fx = _write_dev_fixture(self.tmp)
        with self.assertRaisesRegex(ValueError, "不能与 dev 目录相同"):
            ensure_final_output_dir(fx["dev_dir"], fx["lock_path"], fx["weights"])
        # Target containing dev_lock.json is also a dev directory.
        other_dev = self.tmp / "other_dev"
        other_dev.mkdir()
        (other_dev / "dev_lock.json").write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "dev_lock.json"):
            ensure_final_output_dir(other_dev, fx["lock_path"], fx["weights"])
        # Target containing dev metrics.json is refused too.
        other_metrics = self.tmp / "other_metrics"
        other_metrics.mkdir()
        (other_metrics / "metrics.json").write_text(json.dumps({"mode": "dev"}), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "dev metrics"):
            ensure_final_output_dir(other_metrics, fx["lock_path"], fx["weights"])
        final_dir = self.tmp / "final"
        ensure_final_output_dir(final_dir, fx["lock_path"], fx["weights"])

    def test_main_final_refuses_same_directory_before_writing(self) -> None:
        fx = _write_dev_fixture(self.tmp)
        before_metrics = fx["metrics_path"].read_bytes()
        before_weights = fx["weights"].read_bytes()
        with self.assertRaisesRegex(ValueError, "不能与 dev 目录相同"):
            main(
                [
                    "--mode",
                    "final",
                    "--lock",
                    str(fx["lock_path"]),
                    "--artifacts",
                    str(fx["dev_dir"]),
                    "--data",
                    str(fx["data_csv"]),
                    "--backbone",
                    "efficientnet_b0",
                    "--device",
                    "cpu",
                    "--no-temp-monitor",
                ]
            )
        self.assertEqual(fx["metrics_path"].read_bytes(), before_metrics)
        self.assertEqual(fx["weights"].read_bytes(), before_weights)
        self.assertFalse((fx["dev_dir"] / "manifest.json").exists())

    def test_publish_names_include_ood_only_when_generated(self) -> None:
        names_with_ood = publish_artifact_names({"count": 1040})
        self.assertIn("ood_reference.npz", names_with_ood)
        names_without_ood = publish_artifact_names(None)
        self.assertNotIn("ood_reference.npz", names_without_ood)

        out = self.tmp / "publish"
        out.mkdir()
        for name in names_with_ood:
            (out / name).write_text(f"content-{name}", encoding="utf-8")
        write_artifact_manifest(out, names_with_ood)
        manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
        self.assertIn("ood_reference.npz", manifest["files"])
        for name in names_without_ood:
            self.assertIn(name, manifest["files"])


if __name__ == "__main__":
    unittest.main()

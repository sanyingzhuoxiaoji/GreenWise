import json
import tempfile
import unittest
from pathlib import Path

from vision.common import PUBLISH_ARTIFACTS, verify_artifact_manifest, write_artifact_manifest


class ArtifactManifestTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(dir=".cache")
        self.dir = Path(self._tmp.name) / "vision_multi"
        self.dir.mkdir(parents=True, exist_ok=True)
        for name in PUBLISH_ARTIFACTS:
            (self.dir / name).write_text(f"content-{name}", encoding="utf-8")
        write_artifact_manifest(self.dir, PUBLISH_ARTIFACTS)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_valid_manifest(self) -> None:
        self.assertTrue(verify_artifact_manifest(self.dir, required=True))

    def test_missing_required_entry_is_rejected(self) -> None:
        manifest = self.dir / "manifest.json"
        payload = json.loads(manifest.read_text(encoding="utf-8"))
        payload["files"].pop("best.pt")
        manifest.write_text(json.dumps(payload), encoding="utf-8")
        self.assertFalse(verify_artifact_manifest(self.dir, required=True))

    def test_empty_files_is_rejected(self) -> None:
        manifest = self.dir / "manifest.json"
        manifest.write_text(json.dumps({"schema": 1, "files": {}}), encoding="utf-8")
        self.assertFalse(verify_artifact_manifest(self.dir, required=True))

    def test_absolute_multi_dir_without_manifest_is_rejected(self) -> None:
        (self.dir / "manifest.json").unlink()
        self.assertFalse(verify_artifact_manifest(self.dir.resolve(), required=True))


if __name__ == "__main__":
    unittest.main()

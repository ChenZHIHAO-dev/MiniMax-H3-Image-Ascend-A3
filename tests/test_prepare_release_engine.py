import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import prepare_release_engine as release


def digest(data):
    return hashlib.sha256(data).hexdigest()


class ReleaseEngineTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.repo = self.root / "release"
        self.source = self.root / "upstream"
        self.source.mkdir()
        self.git("init", "--quiet")
        self.git("config", "user.name", "Release fixture")
        self.git("config", "user.email", "release@example.invalid")
        self.git("config", "core.autocrlf", "false")
        self.base_data = b"MASTER_DTYPE = 'bf16'\n"
        self.final_data = b"MASTER_DTYPE = 'fp32'\n"
        model = self.source / release.IMAGE_VAE
        model.parent.mkdir(parents=True)
        model.write_bytes(self.base_data)
        pipeline = self.source / release.IMAGE_PIPELINE
        pipeline.write_bytes(b"return hidden.cpu(), tags\n")
        package = self.source / "vllm_omni/__init__.py"
        package.write_bytes(b"raise RuntimeError('Import must only resolve the file')\n")
        self.git("add", ".")
        self.git("commit", "--quiet", "-m", "Fixture base")
        self.pipeline_data = b"return hidden, tags\n"
        pipeline.write_bytes(self.pipeline_data)
        model.write_bytes(self.final_data)
        self.patch_file = self.repo / release.PATCH_DIR / release.PATCH_NAME
        self.patch_file.parent.mkdir(parents=True)
        self.patch_file.write_bytes(self.git("diff", "--", release.IMAGE_VAE, release.IMAGE_PIPELINE))
        model.write_bytes(self.base_data)
        pipeline.write_bytes(b"return hidden.cpu(), tags\n")
        self.manifest = {
            "pipeline_sha256": digest(self.pipeline_data),
            "engine_base_sha": self.git("rev-parse", "HEAD").decode().strip(),
            "patch_sha256": digest(self.patch_file.read_bytes()),
            "image_vae_sha256": digest(self.final_data),
        }
        self.write_manifest()
        self.target = self.repo / "local/engines/release-fp32/vllm-omni"

    def git(self, *args):
        return subprocess.check_output(["git", "-C", str(self.source), *args])

    def write_manifest(self):
        self.patch_file.with_name("release.json").write_text(json.dumps(self.manifest), encoding="utf-8")

    def prepare(self, verify_only=False):
        return release.prepare(self.repo, self.source, verify_only, expected=self.manifest)

    def test_clone_apply_verify_and_reuse(self):
        engine = self.prepare()
        self.assertEqual(self.target, engine)
        self.assertEqual((engine / release.IMAGE_VAE).read_bytes(), self.final_data)
        self.assertEqual(self.prepare(verify_only=True), engine)
        self.assertEqual(self.prepare(), engine)
        self.assertEqual((self.source / release.IMAGE_VAE).read_bytes(), self.base_data)
        self.assertEqual(self.git("status", "--porcelain"), b"")

    def test_rejects_pipeline_tampering(self):
        engine = self.prepare()
        path = engine / release.IMAGE_PIPELINE
        self.assertEqual(path.read_bytes(), self.pipeline_data)
        path.write_bytes(b"unexpected\\n")
        with self.assertRaisesRegex(ValueError, "expected SHA256"):
            self.prepare(verify_only=True)

    def test_verify_only_does_not_create_checkout(self):
        with self.assertRaisesRegex(ValueError, "missing release preparation marker"):
            self.prepare(verify_only=True)
        self.assertFalse(self.target.parent.exists())

    def test_refuses_unknown_existing_checkout(self):
        self.target.mkdir(parents=True)
        sentinel = self.target / "unrelated.txt"
        sentinel.write_bytes(b"keep")
        with self.assertRaisesRegex(ValueError, "missing release preparation marker"):
            self.prepare()
        self.assertEqual(sentinel.read_bytes(), b"keep")

    def test_rejects_patch_tampering_and_partial_preparation(self):
        original = self.patch_file.read_bytes()
        self.patch_file.write_bytes(b"broken patch")
        with self.assertRaisesRegex(ValueError, "expected SHA256"):
            self.prepare()
        self.manifest["patch_sha256"] = digest(b"broken patch")
        self.write_manifest()
        with self.assertRaises(subprocess.CalledProcessError):
            self.prepare()
        self.assertFalse(self.target.exists())
        self.assertEqual(list(self.target.parent.glob(".prepare-*")), [])
        self.patch_file.write_bytes(original)
        self.manifest["patch_sha256"] = digest(original)
        self.write_manifest()
        self.assertEqual(self.prepare(), self.target)

    def test_rejects_modified_image_and_other_worktree_changes(self):
        engine = self.prepare()
        model = engine / release.IMAGE_VAE
        model.write_bytes(self.base_data)
        with self.assertRaisesRegex(ValueError, "expected SHA256"):
            self.prepare(verify_only=True)
        model.write_bytes(self.final_data)
        (engine / "unexpected.py").write_bytes(b"# leftover\n")
        with self.assertRaisesRegex(ValueError, "unexpected working-tree changes"):
            self.prepare()

    def test_find_spec_resolves_expected_engine_without_importing_it(self):
        engine = self.prepare()
        # find_spec returns the cached spec once another test has imported vllm_omni
        with patch.object(sys, "path", [str(engine)]), patch.dict(sys.modules):
            sys.modules.pop("vllm_omni", None)
            self.assertEqual(release.verify_import(engine), engine / "vllm_omni/__init__.py")
        with patch.object(sys, "path", [str(self.source)]), patch.dict(sys.modules):
            sys.modules.pop("vllm_omni", None)
            with self.assertRaisesRegex(ValueError, "resolves to"):
                release.verify_import(engine)


if __name__ == "__main__":
    unittest.main()

"""vendor.py: module closure, lock writing and --check. Stdlib only, no network.

    python3 -m unittest discover -s tests -p 'test_*.py'
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import vendor  # noqa: E402

FILES = {f: (ROOT / f).read_bytes() for f in vendor.MODULES + vendor.EXTRA}
SHA = "0123456789abcdef0123456789abcdef01234567"


class Vendor(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dest = Path(self.tmp.name) / "web" / "webgpu-kit"
        self._real = vendor.from_release
        vendor.from_release = lambda v: (FILES, SHA)

    def tearDown(self):
        vendor.from_release = self._real
        self.tmp.cleanup()

    def test_closure_follows_imports(self):
        self.assertEqual(vendor.closure(["kernels.js"], FILES), ["runtime.js", "kernels.js"])
        self.assertEqual(vendor.closure(["train/kernels.js"], FILES), ["train/spec.js", "train/kernels.js", "train/nce.js"])
        self.assertEqual(vendor.closure(["train/convnorm.js"], FILES), ["train/spec.js", "train/convnorm.js"])
        self.assertEqual(vendor.closure(["train/conv.js"], FILES), ["train/conv.js"])
        self.assertEqual(vendor.closure(["train/lpips.js"], FILES), ["train/spec.js", "train/lpips.js"])
        self.assertEqual(vendor.closure(["train/mpgan.js"], FILES), ["train/spec.js", "train/mpgan.js"])
        self.assertEqual(vendor.closure(["onnx/gpu.js"], FILES), ["onnx/onnx.js", "onnx/graph.js", "onnx/gpu.js"])
        self.assertEqual(vendor.closure(["onnx/graph.js"], FILES), ["onnx/onnx.js", "onnx/graph.js"])
        self.assertEqual(vendor.closure(None, FILES), vendor.MODULES)

    def test_every_module_import_is_a_module(self):
        for m in vendor.MODULES:
            for dep in vendor.closure([m], FILES):
                self.assertIn(dep, vendor.MODULES)

    def test_vendor_then_check(self):
        lock = vendor.vendor(self.dest, "v9.9.9", ["kernels.js"])
        self.assertEqual(sorted(lock["files"]), ["LICENSE", "kernels.js", "runtime.js"])
        self.assertEqual(json.loads((self.dest / vendor.LOCK).read_text())["commit"], SHA)
        self.assertEqual(vendor.check(self.dest), [])

    def test_check_catches_an_edit_an_extra_file_and_a_missing_one(self):
        vendor.vendor(self.dest, "v9.9.9", None)
        (self.dest / "kernels.js").write_text("// edited\n")
        (self.dest / "mine.js").write_text("")
        (self.dest / "train" / "nce.js").unlink()
        errs = "\n".join(vendor.check(self.dest))
        self.assertIn("kernels.js: differs", errs)
        self.assertIn("mine.js: not part of", errs)
        self.assertIn("nce.js: in the lock, missing", errs)

    def test_revendor_replaces_the_old_set(self):
        vendor.vendor(self.dest, "v9.9.9", None)
        vendor.vendor(self.dest, "v9.9.9", ["runtime.js"])
        self.assertFalse((self.dest / "train").exists() and any((self.dest / "train").iterdir()))
        self.assertEqual(vendor.check(self.dest), [])

    def test_refuses_a_directory_without_a_lock(self):
        self.dest.mkdir(parents=True)
        (self.dest / "x.js").write_text("")
        with self.assertRaises(SystemExit):
            vendor.vendor(self.dest, "v9.9.9", None)

    def test_rejects_a_non_release_version(self):
        vendor.vendor(self.dest, "v9.9.9", None)
        lf = self.dest / vendor.LOCK
        lock = json.loads(lf.read_text())
        lock["version"] = "main"
        lf.write_text(json.dumps(lock))
        self.assertTrue(any("not a release tag" in e for e in vendor.check(self.dest)))


if __name__ == "__main__":
    unittest.main()

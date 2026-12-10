"""Fast unit tests that need no network and no torch:  python -m unittest tests/test_units.py"""
import importlib.util, os, sys, tempfile, unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
os.environ.setdefault("VESUVIUS_READER_HOME", tempfile.mkdtemp())
os.environ.setdefault("VESUVIUS_READER_OUT", tempfile.mkdtemp())
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root: read_segment_cpu.py (the CLI)
import reader_core as core  # noqa: E402
import read_segment_cpu as cli  # noqa: E402
import vesuvius_reader_app as app  # noqa: E402

# The CI "unit tests" step runs on a plain Python without numpy/tifffile/Pillow; those tests are skipped there
# (the bundle's self-test and smoke test cover the reader with the bundled packages).
needs_arrays = unittest.skipUnless(all(importlib.util.find_spec(m) for m in ("numpy", "tifffile", "PIL")),
                                   "needs numpy, tifffile and Pillow")

META = {"samples": {"PHerc1447": {
    "sample": {"properties": {"type": "scroll"}},
    "volumes": {"V9": {"properties": {"pixel_size_um": 8.64}}, "V2": {"properties": {"pixel_size_um": 2.4}}},
    "segments": {"1": {"suffix": "w058", "long_id": "1-w058", "data": [
        {"type": "layers-zarr", "origins": [{"path": "PHerc1447/segments/1-w058/sv/a.zarr/"}], "parameters": {"target_volume": "V9"}},
        {"type": "layers-zarr", "origins": [{"path": "PHerc1447/segments/1-w058/sv/b.zarr/"}], "parameters": {"target_volume": "V2"}},
        {"type": "ink-detection-downsampled", "origins": [{"path": "PHerc1447/x-ds8.jpg"}], "parameters": {"target_volume": "V9"}},
    ]}}}}}


class T(unittest.TestCase):
    def test_catalog(self):
        cat = app.build_catalog(META)
        self.assertEqual(len(cat), 2)
        a = [c for c in cat if c["pixel_um"] == 8.64][0]
        self.assertTrue(a["good_res"])
        self.assertEqual(a["url"], "s3://vesuvius-challenge-open-data/PHerc1447/segments/1-w058/sv/a.zarr")
        self.assertTrue(a["official_preview"].endswith("PHerc1447/x-ds8.jpg"))
        b = [c for c in cat if c["pixel_um"] == 2.4][0]
        self.assertFalse(b["good_res"]); self.assertIsNone(b["official_preview"])

    def test_threads(self):
        self.assertEqual(core.auto_threads({"logical": 8, "physical": 4, "idle": None, "avail_gb": None}), 4)
        self.assertEqual(core.auto_threads({"logical": 8, "physical": 4, "idle": 2.1, "avail_gb": 8}), 2)
        self.assertEqual(core.auto_threads({"logical": 8, "physical": 4, "idle": 0.1, "avail_gb": 8}), 1)
        self.assertEqual(core.auto_batch({"avail_gb": 2.0}), 1)
        self.assertEqual(core.auto_batch({"avail_gb": 8.0}), 2)

    def test_validate(self):
        self.assertTrue(app.validate_volume(" s3://b/x.zarr ").startswith("s3://"))
        with self.assertRaises(ValueError):
            app.validate_volume("")
        with self.assertRaises(ValueError):
            app.validate_volume("/definitely/not/here.zarr")
        d = tempfile.mkdtemp()
        self.assertEqual(app.validate_volume(f'"{d}"'), str(Path(d).resolve()))

    def test_safe_name(self):
        self.assertEqual(app.safe_name("PHerc1447 w058/../x"), "PHerc1447_w058_.._x")
        self.assertEqual(app.safe_name("///"), "segment")

    def test_models_table(self):
        self.assertEqual(core.DEFAULT_MODEL, "reader-v3")
        self.assertEqual(core.CKPT_SHA256, core.MODELS["reader-v3"]["sha256"])
        self.assertEqual(core.model_path().name, "reader-v3.pth")  # default file name unchanged
        files = [m["file"] for m in core.MODELS.values()]
        self.assertEqual(len(files), len(set(files)))  # each model has its own file
        for m in core.MODELS.values():
            self.assertTrue(m["url"].startswith("https://huggingface.co/"))
            self.assertEqual(len(m["sha256"]), 64)
            self.assertIn("MIT", m["credit"])
        with self.assertRaises(ValueError):
            core.model_info("nope")

    def test_own_checkpoint_never_overwritten(self):
        d = Path(tempfile.mkdtemp())
        own = d / "my_model.pth"; own.write_bytes(b"not reader v3")
        got = core.fetch_checkpoint(own)            # used as is, no download
        self.assertEqual(got, own)
        self.assertEqual(own.read_bytes(), b"not reader v3")
        got = core.fetch_checkpoint(own, "argus-v3")
        self.assertEqual(own.read_bytes(), b"not reader v3")

    def test_start_run_args(self):
        seen = []
        orig = app.JOB.start
        app.JOB.start = lambda args, name: seen.append((args, name))
        try:
            app.start_run({"volume": "s3://b/x.zarr", "label": "w058"})
            app.start_run({"volume": "s3://b/x.zarr", "label": "w058", "model": "argus-v3"})
            with self.assertRaises(ValueError):
                app.start_run({"volume": "s3://b/x.zarr", "model": "bogus"})
        finally:
            app.JOB.start = orig
        (a0, n0), (a1, n1) = seen
        self.assertNotIn("--model", a0); self.assertEqual(n0, "w058")      # default run: same arguments as v1.0.0
        self.assertEqual(a1[-2:], ["--model", "argus-v3"]); self.assertEqual(n1, "w058_argus-v3")

    def test_payload_drops_unknown_training_loss(self):
        raw = {"config": {"loss": {"terms": [
            {"name": "BrierNNPULoss", "weight": 1.0},
            {"name": "LabelSmoothedDCAndBCELoss", "weight": 0.25},
        ]}}}
        out = core._payload_for_inference(raw)
        self.assertEqual([t["name"] for t in out["config"]["loss"]["terms"]], ["LabelSmoothedDCAndBCELoss"])
        self.assertEqual(out["config"]["loss"]["terms"][0]["weight"], 0.25)
        self.assertIsNot(out, raw)  # original checkpoint payload is not rewritten in place
        v3 = {"config": {"loss": {"terms": [{"name": "LabelSmoothedDCAndBCELoss", "weight": 1.0}]}}}
        self.assertIs(core._payload_for_inference(v3), v3)
        only = core._payload_for_inference({"config": {"loss": {"terms": [{"name": "BrierNNPULoss"}]}}})
        self.assertEqual(only["config"]["loss"]["terms"][0]["name"], "LabelSmoothedDCAndBCELoss")

    @needs_arrays
    def test_back_check_uses_the_front_scale(self):
        import numpy as np
        rng = np.random.default_rng(1)
        fwd = rng.integers(60, 200, (40, 50)).astype("uint8")
        rev = (fwd // 3 + 5).astype("uint8")          # a dim, soft back
        lo, hi, p95 = core.back_check_scale(fwd.astype("float32"))
        self.assertAlmostEqual(lo, float(np.median(fwd)), places=3)
        st = core.back_check_stats(fwd, rev)
        self.assertEqual((st["lo"], st["hi"], st["p95"]), (lo, hi, p95))   # scale comes from the front only
        self.assertLess(st["back_above_p95"], 0.001)                       # nothing on the back reaches the front's p95
        self.assertLessEqual(st["front_above_p95"], 0.06)
        self.assertLess(st["back_mean"], st["front_mean"])
        # Stretching the back on its own range would make it look as bright as the front; we never do that.
        flipped = core.back_check_stats(rev, fwd)                          # swap roles: now the dim map sets the scale
        self.assertGreater(flipped["back_above_p95"], 0.5)
        # a back identical to the front gives identical numbers
        same = core.back_check_stats(fwd, fwd)
        self.assertEqual(same["front_above_p95"], same["back_above_p95"])
        self.assertEqual(same["front_mean"], same["back_mean"])

    @needs_arrays
    def test_back_check_ignores_unwritten_area(self):
        import numpy as np
        fwd = np.zeros((20, 20), "uint8"); fwd[:, :10] = np.arange(1, 11) * 20
        rev = np.full((20, 20), 255, "uint8")
        st = core.back_check_stats(fwd, rev)
        self.assertEqual(st["pixels"], 200)                                # only where the front wrote something
        self.assertEqual(core.back_check_stats(np.zeros((4, 4), "uint8"), rev[:4, :4])["pixels"], 0)

    @needs_arrays
    def test_back_check_png_and_cli_agree(self):
        import numpy as np, tifffile
        from PIL import Image
        d = Path(tempfile.mkdtemp())
        rng = np.random.default_rng(2)
        fwd = rng.integers(1, 255, (64, 96)).astype("uint8"); rev = rng.integers(0, 120, (64, 96)).astype("uint8")
        tifffile.imwrite(str(d / "f.tif"), fwd); tifffile.imwrite(str(d / "r.tif"), rev)
        st = core.back_check_png(d / "f.tif", d / "r.tif", d / "check.png")
        st2 = cli.back_check_png(d / "f.tif", d / "r.tif", d / "check_cli.png")
        self.assertEqual(st, st2)
        self.assertEqual(core.back_check_sentence(st), cli.back_check_sentence(st2))
        im = Image.open(d / "check.png"); im.load()
        self.assertGreater(im.size[0], 2 * 96); self.assertGreater(im.size[1], 64)    # two panels plus labels
        with Image.open(d / "check_cli.png") as im2:
            self.assertEqual(im2.size, im.size)
        self.assertIn("front", core.back_check_sentence(st)); self.assertIn("%", core.back_check_sentence(st))

    @needs_arrays
    def test_back_check_text_wraps_on_small_areas(self):
        import numpy as np, tifffile
        from PIL import Image
        d = Path(tempfile.mkdtemp())
        for w in (40, 400):
            a = (np.arange(30 * w).reshape(30, w) % 250 + 1).astype("uint8")
            tifffile.imwrite(str(d / f"f{w}.tif"), a); tifffile.imwrite(str(d / f"r{w}.tif"), a)
            core.back_check_png(d / f"f{w}.tif", d / f"r{w}.tif", d / f"c{w}.png")
        small, big = Image.open(d / "c40.png"), Image.open(d / "c400.png")
        self.assertGreater(small.size[1] - 30, big.size[1] - 30)   # more lines of text when the picture is narrow
        small.close(); big.close()

    def test_back_check_off_by_default(self):
        seen = []
        orig = app.JOB.start
        app.JOB.start = lambda args, name: seen.append(args)
        try:
            app.start_run({"volume": "s3://b/x.zarr", "label": "w058"})
            app.start_run({"volume": "s3://b/x.zarr", "label": "w058", "reverse_check": True})
        finally:
            app.JOB.start = orig
        self.assertNotIn("--reverse-check", seen[0])
        self.assertIn("--reverse-check", seen[1])
        import inspect
        self.assertFalse(inspect.signature(core.run).parameters["reverse_check"].default)  # off unless asked

    def test_cli_has_reverse_check_flag(self):
        import subprocess
        out = subprocess.run([sys.executable, str(Path(cli.__file__)), "--help"], capture_output=True, text=True).stdout
        self.assertIn("--reverse-check", out)

    def test_fast_back_check_only_changes_the_back_pass(self):
        import argparse, types
        calls = []
        def orig(*, args, layer_direction="forward", **kw):
            calls.append((layer_direction, args.overlap, args.stride, args.blend_mode, getattr(args, "tta_mirror", None)))
        fake = types.SimpleNamespace(infer_single_zarr=orig)
        core.use_fast_back_pass(fake)
        shared = argparse.Namespace(overlap=0.5, stride=None, blend_mode="hann", tta_mirror=False)
        fake.infer_single_zarr(args=shared, layer_direction="forward")
        fake.infer_single_zarr(args=shared, layer_direction="reverse")
        self.assertEqual(calls[0], ("forward", 0.5, None, "hann", False))      # front unchanged
        self.assertEqual(calls[1], ("reverse", 0.0, None, "constant", False))  # back: one pass, no overlap
        self.assertEqual((shared.overlap, shared.blend_mode), (0.5, "hann"))   # caller's settings not touched

    def test_fast_back_check_is_a_separate_option_off_by_default(self):
        seen = []
        orig = app.JOB.start
        app.JOB.start = lambda args, name: seen.append(args)
        try:
            app.start_run({"volume": "s3://b/x.zarr", "label": "w058", "reverse_check": True})
            app.start_run({"volume": "s3://b/x.zarr", "label": "w058", "reverse_check": True, "fast_back_check": True})
        finally:
            app.JOB.start = orig
        self.assertNotIn("--fast-back-check", seen[0])   # the usual back check stays as it was
        self.assertIn("--fast-back-check", seen[1])
        import inspect
        self.assertFalse(inspect.signature(core.run).parameters["fast_back"].default)

    def test_cli_has_fast_back_check_flag(self):
        import subprocess
        for script in (Path(cli.__file__), Path(core.__file__)):
            extra = ["run"] if script.name == "reader_core.py" else []  # reader_core keeps its flags under "run"
            out = subprocess.run([sys.executable, str(script), *extra, "--help"], capture_output=True, text=True).stdout
            self.assertIn("--fast-back-check", out)


if __name__ == "__main__":
    unittest.main()

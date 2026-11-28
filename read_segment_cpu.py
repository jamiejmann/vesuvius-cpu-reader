#!/usr/bin/env python3
"""Read a Vesuvius Challenge segment with Reader V3 (or --model argus-v3 / scribblepu / reader-v4) on a CPU-only machine, in one command.

    python read_segment_cpu.py <surface-volume.zarr URL or path> [--roi Y0 Y1 X0 X1] [--out out/name]

What it does
  1. Downloads the Reader V3 checkpoint (Domenico Russo, huggingface.co/domenicor046/reader-v3) once and checks its sha256.
  2. Runs villa's flat ink inference (`vesuvius.ink_detection.inference.infer`) on the CPU, streaming only the chunks
     it needs from the public open-data bucket (or reading a local Zarr).
  3. Writes the 8-bit ink TIFF(s) and a contrast-stretched PNG preview (median -> 99.5th percentile, as in Reader V3's README).

Needs: CPU torch, villa's `vesuvius` package on PYTHONPATH (or installed with --no-deps), and either the native
`vc_reader` or the pure-Python `vc-reader-lite` from this repo. See README.md.
"""
from __future__ import annotations

import argparse, hashlib, os, sys, time, urllib.request
from pathlib import Path

# Same network and file layout; each has its own file and sha256 (see README, "Other ink models").
MODELS = {
    "reader-v3": ("Reader V3 (Domenico Russo, MIT)",
                  "https://huggingface.co/domenicor046/reader-v3/resolve/main/reader-v3.pth",
                  "ea405417450abd8ace1b8ff79ebce3adb646c5e48ab95da46844d77efe984d8a"),
    "argus-v3": ("Argus V3 (ruiconte / Louis De Puyfontaine, MIT; built on Reader V3)",
                 "https://huggingface.co/ruiconte/argus-v3/resolve/main/argus-v3.pth",
                 "2d887d2bffaadcefae1507bea269e04e1e79c47a6320cce6071d701b4089bbe3"),
    "scribblepu": ("ScribblePU / Reader-PU (Domenico Russo, MIT)",
                   "https://huggingface.co/domenicor046/scribble-pu/resolve/main/reader-pu-deconly-soup50.pth",
                   "5a966b29ec5ff8eabc23315ac2bffa56525c575537f1b4dc807801ded569130b"),
    "reader-v4": ("Reader V4 (Domenico Russo, MIT)",
                  "https://huggingface.co/domenicor046/reader-v4/resolve/main/reader-v4.pth",
                  "d3bf96b910916d0a9653aaaf11d6033cbc17b3db32c0130a56084917fab8fecb"),
}
CKPT_URL, CKPT_SHA256 = MODELS["reader-v3"][1], MODELS["reader-v3"][2]


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch_checkpoint(dest: Path, model: str = "reader-v3") -> Path:
    label, url, sha = MODELS[model]
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        print(f"downloading {label} -> {dest}", flush=True)
        tmp = dest.with_name(dest.name + ".part")
        urllib.request.urlretrieve(url, tmp)
        if sha256_of(tmp) != sha:
            tmp.unlink(missing_ok=True)
            sys.exit(f"downloaded {label} checkpoint failed its sha256 check; please retry")
        tmp.replace(dest)
    elif sha256_of(dest) != sha:
        sys.exit(f"{dest} is not the {label} checkpoint (sha256 mismatch). Delete it, or pass --checkpoint with another path")
    return dest


def auto_threads() -> int:
    """Threads = cores that are idle right now. Oversubscribing a busy CPU made PyTorch 5-8x slower in our tests."""
    try:
        cpus = len(os.sched_getaffinity(0))
    except AttributeError:
        cpus = os.cpu_count() or 1
    try:  # Linux: sample /proc/stat for half a second
        def snap():
            with open("/proc/stat") as f:
                v = [int(x) for x in f.readline().split()[1:]]
            return v[3] + v[4], sum(v)  # idle + iowait, total
        i0, t0 = snap(); time.sleep(0.5); i1, t1 = snap()
        idle = cpus * (i1 - i0) / max(1, t1 - t0)
        return max(1, min(cpus, int(idle + 0.25)))
    except OSError:  # Windows/macOS: physical cores is the usual sweet spot; leave one for the OS
        return max(1, (os.cpu_count() or 2) // 2)


def preview_png(tif: Path, png: Path) -> None:
    import numpy as np, tifffile
    from PIL import Image
    a = tifffile.imread(str(tif)).astype("float32")
    valid = a[a > 0]
    lo, hi = (float(np.median(valid)), float(np.percentile(valid, 99.5))) if valid.size else (0.0, 255.0)
    Image.fromarray((np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype("uint8")).save(png)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("surface_volume", help="surface-volume Zarr: s3://..., https://... or a local path")
    ap.add_argument("--roi", nargs=4, type=int, metavar=("Y0", "Y1", "X0", "X1"), help="pixel rectangle (half-open); default: whole segment")
    ap.add_argument("--out", default="out/ink", help="output prefix (default out/ink -> out/ink.tif, out/ink.png)")
    ap.add_argument("--direction", choices=("forward", "reverse", "both"), default="forward",
                    help="layer order; try 'both' once per segment and keep the one that shows letters")
    ap.add_argument("--overlap", type=float, default=0.5, help="0.5 = Reader V3 default; 0.25 is ~1.5x faster, slightly blockier")
    ap.add_argument("--threads", type=int, default=0,
                    help="torch CPU threads; 0 = auto (idle cores). More threads than idle cores is MUCH slower")
    ap.add_argument("--batch-size", type=int, default=2, help="patches per forward pass (2-4 is a little faster on CPU)")
    ap.add_argument("--compile", action="store_true", help="torch.compile the model (~30 s warm-up, ~1.25x faster after; exact)")
    ap.add_argument("--bf16", action="store_true",
                    help="EXPERIMENTAL: bfloat16 autocast on CPU (~1.7x faster on CPUs with AMX/AVX512-BF16; "
                         "small output differences, see README). villa only autocasts on CUDA, so this patches that one call.")
    ap.add_argument("--model", choices=tuple(MODELS), default="reader-v3",
                    help="ink model (default reader-v3); others download on demand into their own file")
    ap.add_argument("--checkpoint", default=None,
                    help="checkpoint path (default: ~/.cache/reader-v3/<model file>, i.e. reader-v3.pth for Reader V3)")
    ap.add_argument("--villa", default=os.environ.get("VILLA_DIR"), help="path to a villa checkout (adds villa/vesuvius/src to sys.path)")
    a = ap.parse_args()

    if a.villa:
        sys.path.insert(0, str(Path(a.villa) / "vesuvius" / "src"))
    import torch
    torch.set_num_threads(a.threads or auto_threads())
    try:
        import vc_reader
        backend = "vc-reader-lite (pure Python)" if getattr(vc_reader, "LITE", False) else "native vc_reader"
    except ImportError:
        sys.exit("vc_reader is missing: `pip install ./vcr_lite` (no compiler) or build villa/vc_reader (see README)")
    from vesuvius.ink_detection.inference import infer
    if a.bf16:
        # villa's flat loop uses `torch.autocast("cuda") if cuda else nullcontext()`; give CPU a bf16 autocast instead.
        infer.nullcontext = lambda: torch.autocast("cpu", dtype=torch.bfloat16)

    ckpt_path = Path(a.checkpoint) if a.checkpoint else \
        Path.home() / ".cache" / "reader-v3" / MODELS[a.model][1].rsplit("/", 1)[1]
    ckpt = fetch_checkpoint(ckpt_path, a.model)
    # Inference does not use the training loss, but villa still parses it. Reader V4 stores BrierNNPULoss.
    _load = infer.load_checkpoint
    def _load_for_infer(path, *a, **kw):
        payload = _load(path, *a, **kw)
        cfg = payload.get("config") if isinstance(payload, dict) else None
        loss = cfg.get("loss") if isinstance(cfg, dict) else None
        terms = loss.get("terms") if isinstance(loss, dict) else None
        if isinstance(terms, list) and any(isinstance(t, dict) and t.get("name") not in (None, "LabelSmoothedDCAndBCELoss") for t in terms):
            kept = [t for t in terms if not isinstance(t, dict) or t.get("name") == "LabelSmoothedDCAndBCELoss"]
            if not kept:
                kept = [{"name": "LabelSmoothedDCAndBCELoss", "weight": 1.0}]
            payload = dict(payload)
            payload["config"] = {**cfg, "loss": {**loss, "terms": kept}}
        return payload
    infer.load_checkpoint = _load_for_infer
    if a.model == "argus-v3" and sha256_of(ckpt) == MODELS["argus-v3"][2]:
        # Argus V3 was fine-tuned on 256 px tiles (its card; ink-sdk runs it the same way), but its file stores 384.
        import dataclasses
        _orig = infer.configure_model
        infer.configure_model = lambda args: dataclasses.replace(_orig(args), patch_size=256)
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    argv = [a.surface_volume, str(ckpt), str(out.with_suffix(".tif")), "--device", "cpu",
            "--overlap", str(a.overlap), "--blend-mode", "hann", "--direction", a.direction,
            "--batch-size", str(a.batch_size)] + ([] if a.compile else ["--no-compile"])
    if a.roi:
        argv += ["--roi", *map(str, a.roi)]
    print(f"backend: {backend}; torch {torch.__version__}, {torch.get_num_threads()} threads, "
          f"batch {a.batch_size}, compile={a.compile}, bf16={a.bf16}; model: {MODELS[a.model][0]}", flush=True)
    t0 = time.time()
    infer.main(argv)
    secs = time.time() - t0
    tifs = [out.with_suffix(".tif")] if a.direction != "both" else [out.with_suffix(".tif"), out.with_name(out.name + "_reverse.tif")]
    for tif in tifs:
        if tif.exists():
            preview_png(tif, tif.with_suffix(".png"))
            print(f"wrote {tif} and {tif.with_suffix('.png')}")
    print(f"inference took {secs:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

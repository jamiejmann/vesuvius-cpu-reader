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


# "Back of the sheet" check. Idea from Manaf (github.com/Manaf-ship-it/vesuvius-lowram-unwrap, MIT): read the same layers
# in the opposite order (as if looking at the back of the papyrus) and show that next to the front on the FRONT's
# brightness scale. If the front shows strokes and the back only soft blobs, the strokes are a little more likely to be
# real ink. This is our own small version of his idea, so any mistakes are ours. It is a hint, never proof.
# The scale: the front's median -> 0, its 99.5th percentile -> 1, and the same mapping for the back (never stretched alone).
def back_check_stats(fwd, rev) -> dict:
    import numpy as np
    fwd = np.asarray(fwd, dtype="float32"); rev = np.asarray(rev, dtype="float32")
    h, w = min(fwd.shape[0], rev.shape[0]), min(fwd.shape[1], rev.shape[1])
    fwd, rev = fwd[:h, :w], rev[:h, :w]
    valid = fwd[fwd > 0]
    if not valid.size:
        return {"pixels": 0, "lo": 0.0, "hi": 255.0, "p95": 255.0, "front_above_p95": 0.0, "back_above_p95": 0.0,
                "front_mean": 0.0, "back_mean": 0.0}
    lo, hi, p95 = float(np.median(valid)), float(np.percentile(valid, 99.5)), float(np.percentile(valid, 95))
    mask = fwd > 0
    scale = lambda a: np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1)
    return {"pixels": int(mask.sum()), "lo": lo, "hi": hi, "p95": p95,
            "front_above_p95": float((fwd[mask] > p95).mean()), "back_above_p95": float((rev[mask] > p95).mean()),
            "front_mean": float(scale(fwd[mask]).mean()), "back_mean": float(scale(rev[mask]).mean())}


def back_check_sentence(st: dict) -> str:
    return (f"Pixels brighter than the front's 95th-percentile level: front {st['front_above_p95']*100:.1f}%, "
            f"back {st['back_above_p95']*100:.1f}%. Average brightness on the same scale: front {st['front_mean']:.2f}, "
            f"back {st['back_mean']:.2f}.")


def back_check_png(fwd_tif: Path, rev_tif: Path, png: Path, fast_back: bool = False) -> dict:
    """Save front | back side by side, both on the front's scale, with short labels and the numbers."""
    import numpy as np, tifffile
    from PIL import Image, ImageDraw, ImageFont
    fwd = tifffile.imread(str(fwd_tif)).astype("float32"); rev = tifffile.imread(str(rev_tif)).astype("float32")
    st = back_check_stats(fwd, rev)
    h, w = min(fwd.shape[0], rev.shape[0]), min(fwd.shape[1], rev.shape[1])
    lo, hi = st["lo"], st["hi"]
    to8 = lambda a: (np.clip((a[:h, :w] - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype("uint8")
    size = int(max(12, min(40, w // 28)))
    try:
        font = ImageFont.load_default(size=size)
    except TypeError:  # old Pillow: fixed small font
        font = ImageFont.load_default()
    gap, head = max(6, size // 2), size * 2
    total_w = w * 2 + gap * 3
    text = back_check_sentence(st) + " A hint, not proof. Both sides use the front's scale (its median to its 99.5th percentile)."
    lines, cur = [], ""
    for word in text.split():  # wrap to the picture's width so nothing is cut off on a small area
        trial = (cur + " " + word).strip()
        if cur and (font.getlength(trial) if hasattr(font, 'getlength') else 6 * len(trial)) > total_w - 2 * gap:
            lines.append(cur); cur = word
        else:
            cur = trial
    lines.append(cur)
    line_h = int(size * 1.4)
    canvas = Image.new("L", (total_w, head + h + gap * 2 + line_h * len(lines)), 32)
    canvas.paste(Image.fromarray(to8(fwd)), (gap, head))
    canvas.paste(Image.fromarray(to8(rev)), (gap * 2 + w, head))
    d = ImageDraw.Draw(canvas)
    d.text((gap, gap), "FRONT (normal order)", fill=255, font=font)
    d.text((gap * 2 + w, gap), "BACK (reversed, quick pass), same scale" if fast_back else "BACK (reversed), same scale",
           fill=255, font=font)
    for i, line in enumerate(lines):
        d.text((gap, head + h + gap + i * line_h), line, fill=255 if i < 2 else 210, font=font)
    png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(png)
    return st


def _use_fast_back_pass(infer) -> None:
    """Quicker back reading (Manaf's follow-up tip): the reversed pass only, one plain pass, bigger steps between patches
    (no overlap, about a quarter of the patches) and no mirror repeats. The forward pass keeps its settings."""
    import copy
    orig = infer.infer_single_zarr

    def infer_single_zarr(*, args, layer_direction="forward", **kw):
        if layer_direction == "reverse":
            args = copy.copy(args)
            args.overlap, args.stride = 0.0, None  # stride = one full tile (villa allows no bigger step)
            args.blend_mode = "constant"  # tiles no longer overlap, so no blending weights are needed
            if hasattr(args, "tta_mirror"):
                args.tta_mirror = False
        return orig(args=args, layer_direction=layer_direction, **kw)

    infer.infer_single_zarr = infer_single_zarr


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("surface_volume", help="surface-volume Zarr: s3://..., https://... or a local path")
    ap.add_argument("--roi", nargs=4, type=int, metavar=("Y0", "Y1", "X0", "X1"), help="pixel rectangle (half-open); default: whole segment")
    ap.add_argument("--out", default="out/ink", help="output prefix (default out/ink -> out/ink.tif, out/ink.png)")
    ap.add_argument("--direction", choices=("forward", "reverse", "both"), default="forward",
                    help="layer order; try 'both' once per segment and keep the one that shows letters")
    ap.add_argument("--reverse-check", action="store_true",
                    help="also read the back of the sheet (same layers, reversed) and save <out>_back_check.png: front | back on the "
                         "FRONT's brightness scale, plus two plain numbers (about twice as long; a hint, not proof; idea from Manaf)")
    ap.add_argument("--fast-back-check", action="store_true",
                    help="same back-of-the-sheet check, but the back is read with one quicker pass and bigger steps between patches "
                         "(no overlap), so the check adds less time; the front is unchanged (Manaf's follow-up tip)")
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

    if a.fast_back_check:
        a.reverse_check = True
    if a.reverse_check:
        if a.direction != "forward":
            print(f"note: --reverse-check reads the normal order and the back, so --direction {a.direction} is not used", flush=True)
        a.direction = "both"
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
    if a.fast_back_check:
        _use_fast_back_pass(infer)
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
            if a.reverse_check and tif is not tifs[0]:
                continue  # the back is only shown on the front's scale (below), never stretched on its own
            preview_png(tif, tif.with_suffix(".png"))
            print(f"wrote {tif} and {tif.with_suffix('.png')}")
    if a.reverse_check and all(t.exists() for t in tifs):
        chk = out.with_name(out.name + "_back_check.png")
        st = back_check_png(tifs[0], tifs[1], chk, fast_back=a.fast_back_check)
        print(f"wrote {chk}\n{back_check_sentence(st)}\nA hint, not proof.")
    print(f"inference took {secs:.0f} s" + (" (front and back)" if a.reverse_check else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

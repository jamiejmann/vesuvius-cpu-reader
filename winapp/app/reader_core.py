#!/usr/bin/env python3
"""Vesuvius Reader (desktop app) - the part that does the actual work.

Runs in its own process so the window stays responsive and "Stop" can simply end it.
It prints one JSON object per line, prefixed with "@@ ", which the app turns into the
progress bar and status text. Anything else it prints is ordinary log text.

    python reader_core.py run   <surface-volume> --out <prefix> [--roi Y0 Y1 X0 X1] [--model argus-v3] [...]
    python reader_core.py models                                       (list the ink models and credits)
    python reader_core.py preview <surface-volume> --out preview.png   (fast low-res look)
    python reader_core.py selftest                                     (tiny end-to-end check)

Based on read_segment_cpu.py from github.com/jamiejmann/vesuvius-cpu-reader (MIT).
"""
from __future__ import annotations

import argparse, hashlib, json, os, sys, time, urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent

# The ink models the app can use. They share villa's ink_9um "3D stem + 2D U-Net" (17 layers of a ~9 um surface
# volume), so villa's inference code runs them; it reads the tile size and normalisation stored inside each checkpoint.
# Each is downloaded on demand into its own file and checked against its own sha256, so one model never replaces another.
MODELS: dict[str, dict] = {
    "reader-v3": {
        "label": "Reader V3",
        "file": "reader-v3.pth",
        "url": "https://huggingface.co/domenicor046/reader-v3/resolve/main/reader-v3.pth",
        "sha256": "ea405417450abd8ace1b8ff79ebce3adb646c5e48ab95da46844d77efe984d8a",
        "size_mb": 140,
        "tile": 384,
        "credit": "Reader V3 by Domenico Russo (MIT), built on the Vesuvius Challenge team's ink_9um network.",
        "about": "The default. The 9 um ink model used in many First Letters submissions.",
        "page": "https://huggingface.co/domenicor046/reader-v3",
    },
    "argus-v3": {
        "label": "Argus V3",
        "file": "argus-v3.pth",
        "url": "https://huggingface.co/ruiconte/argus-v3/resolve/main/argus-v3.pth",
        "sha256": "2d887d2bffaadcefae1507bea269e04e1e79c47a6320cce6071d701b4089bbe3",
        "size_mb": 273,
        "tile": 256,
        "credit": "Argus V3 by ruiconte (Louis De Puyfontaine) (MIT): an average of four fine-tunes of Domenico Russo's "
                  "Reader V3, on the Vesuvius Challenge team's ink_9um network.",
        "about": "Reader V3 tuned on native 8-9 um scans. Its authors report a little less false ink on scrolls it "
                 "never saw.",
        "page": "https://huggingface.co/ruiconte/argus-v3",
    },
    "scribblepu": {
        "label": "ScribblePU (Reader-PU)",
        "file": "reader-pu-deconly-soup50.pth",
        "url": "https://huggingface.co/domenicor046/scribble-pu/resolve/main/reader-pu-deconly-soup50.pth",
        "sha256": "5a966b29ec5ff8eabc23315ac2bffa56525c575537f1b4dc807801ded569130b",
        "size_mb": 273,
        "tile": 384,
        "credit": "ScribblePU / Reader-PU by Domenico Russo (MIT): Reader V3 retuned from thin hand-drawn lines "
                  "(the balanced 'deconly-soup50' checkpoint), on the Vesuvius Challenge team's ink_9um network.",
        "about": "A sharper second look: its author reports thinner strokes and clearer gaps between letters in "
                 "crowded rows.",
        "page": "https://huggingface.co/domenicor046/scribble-pu",
    },
    "reader-v4": {
        "label": "Reader V4",
        "file": "reader-v4.pth",
        "url": "https://huggingface.co/domenicor046/reader-v4/resolve/main/reader-v4.pth",
        "sha256": "d3bf96b910916d0a9653aaaf11d6033cbc17b3db32c0130a56084917fab8fecb",
        "size_mb": 140,
        "tile": 384,
        "credit": "Reader V4 by Domenico Russo (MIT), trained from scratch with ScribblePU on the Vesuvius Challenge team's ink_9um network.",
        "about": "A newer reader from the same author as Reader V3. He reports thinner, better-separated letters at the same speed. Its scores sit a little differently, so the usual preview may look dimmer; he suggests stretching from about the 60th-75th percentile to the 99th. Reader V3 stays the default for now.",
        "page": "https://huggingface.co/domenicor046/reader-v4",
    },
}
DEFAULT_MODEL = "reader-v3"
# Kept for anything that still imports the old names (always Reader V3).
CKPT_URL = MODELS[DEFAULT_MODEL]["url"]
CKPT_SHA256 = MODELS[DEFAULT_MODEL]["sha256"]
SELFTEST_VOLUME = ("s3://vesuvius-challenge-open-data/PHerc1447/segments/20260928183143-w058/"
                   "surface-volumes/8.64um-1.2m-116keV-volume-20250521151220.zarr")
SELFTEST_ROI = (2200, 2584, 2200, 2968)  # 384 x 768 px, a few patches, inside written area


def emit(**kw) -> None:
    print("@@ " + json.dumps(kw), flush=True)


def data_dir() -> Path:
    """Per-user folder for the model and caches (%LOCALAPPDATA%\\VesuviusReader on Windows)."""
    base = os.environ.get("VESUVIUS_READER_HOME")
    if base:
        p = Path(base)
    elif os.name == "nt":
        p = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local")) / "VesuviusReader"
    else:
        p = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "vesuvius-reader"
    p.mkdir(parents=True, exist_ok=True)
    return p


def setup_paths() -> None:
    """Find villa's `vesuvius` package and vc_reader(-lite) next to the app (bundle layout) or via env."""
    cands = [os.environ.get("VILLA_DIR"), HERE.parent / "villa", HERE / "villa"]
    for c in cands:
        if c and (Path(c) / "vesuvius" / "src" / "vesuvius").is_dir():
            sys.path.insert(0, str(Path(c) / "vesuvius" / "src"))
            break
    lite = HERE.parent / "vcr_lite" / "src"
    if lite.is_dir():
        sys.path.append(str(lite))


# ---------------------------------------------------------------- model download
def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def model_info(model: str = DEFAULT_MODEL) -> dict:
    if model not in MODELS:
        raise ValueError(f"Unknown model '{model}'. Choose one of: {', '.join(MODELS)}")
    return MODELS[model]


def model_path(model: str = DEFAULT_MODEL) -> Path:
    return data_dir() / model_info(model)["file"]


def model_ready(model: str = DEFAULT_MODEL) -> bool:
    return model_path(model).exists()


def models_summary() -> list[dict]:
    return [{"id": k, "default": k == DEFAULT_MODEL, "ready": model_ready(k),
             **{f: v[f] for f in ("label", "size_mb", "tile", "credit", "about", "page")}} for k, v in MODELS.items()]


def _download(url: str, sha: str, dest: Path, label: str, size_mb: int) -> None:
    emit(stage="download", msg=f"Downloading the {label} model (about {size_mb} MB, first time only)...", frac=0.0)
    tmp = dest.with_name(dest.name + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "vesuvius-reader"})
    with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        got, last = 0, 0.0
        while True:
            buf = r.read(1 << 20)
            if not buf:
                break
            f.write(buf); got += len(buf)
            if total and time.time() - last > 0.5:
                last = time.time()
                emit(stage="download", msg=f"Downloading the {label} model: {got/1e6:.0f} of {total/1e6:.0f} MB",
                     frac=got / total)
    if sha256_of(tmp) != sha:
        tmp.unlink(missing_ok=True)
        raise RuntimeError("The downloaded model file looks damaged (checksum mismatch). Please try again.")
    tmp.replace(dest)


def fetch_checkpoint(dest: Path | None = None, model: str = DEFAULT_MODEL) -> Path:
    """Return a checkpoint file for `model`, downloading it on demand.

    - No `dest`: the model's own file in the app folder (reader-v3.pth for Reader V3, as before). It is checked
      against that model's sha256 and downloaded again only if missing or damaged.
    - A `dest` that already exists (e.g. --checkpoint my_model.pth) is used as it is and never overwritten.
      (Before: a file that wasn't Reader V3 was silently replaced with Reader V3.)
    - A `dest` that doesn't exist yet: the chosen model is downloaded into it.
    """
    m = model_info(model)
    if dest is not None and Path(dest).exists():
        dest = Path(dest)
        sha = sha256_of(dest)
        if sha != m["sha256"]:
            known = next((v["label"] for v in MODELS.values() if v["sha256"] == sha), None)
            what = f"it is the {known} checkpoint" if known else "not one of the app's checked models"
            emit(stage="note", msg=f"Using your own checkpoint {dest.name} as it is ({what}).")
        return dest
    dest = Path(dest) if dest is not None else model_path(model)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and sha256_of(dest) == m["sha256"]:
        return dest
    _download(m["url"], m["sha256"], dest, m["label"], m["size_mb"])
    return dest


# ---------------------------------------------------------------- machine sizing
def cpu_info() -> dict:
    logical = os.cpu_count() or 2
    physical = None
    idle = None
    avail_gb = None
    try:
        import psutil
        physical = psutil.cpu_count(logical=False)
        busy = psutil.cpu_percent(interval=0.5)
        idle = logical * (1 - busy / 100.0)
        avail_gb = psutil.virtual_memory().available / 1024**3
    except Exception:
        pass
    if physical is None:
        physical = max(1, logical // 2) if logical > 2 else logical
    return {"logical": logical, "physical": physical, "idle": idle, "avail_gb": avail_gb}


def auto_threads(info: dict | None = None) -> int:
    """Physical cores, but never more than are idle right now.

    Oversubscribing a CPU that is busy with other things made PyTorch 5-8x slower in our tests
    (13x end to end), so it is better to use fewer threads than too many."""
    info = info or cpu_info()
    n = info["physical"]
    if info["idle"] is not None:
        n = min(n, int(info["idle"] + 0.25))
    return max(1, n)


def auto_batch(info: dict | None = None) -> int:
    info = info or cpu_info()
    return 1 if (info["avail_gb"] is not None and info["avail_gb"] < 3.0) else 2


# ---------------------------------------------------------------- outputs
def preview_png(tif: Path, png: Path) -> None:
    import numpy as np, tifffile
    from PIL import Image
    a = tifffile.imread(str(tif)).astype("float32")
    valid = a[a > 0]
    lo, hi = (float(np.median(valid)), float(np.percentile(valid, 99.5))) if valid.size else (0.0, 255.0)
    Image.fromarray((np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype("uint8")).save(png)


# ---------------------------------------------------------------- "back of the sheet" check
# Idea from Manaf (github.com/Manaf-ship-it/vesuvius-lowram-unwrap, MIT): read the same layers in the opposite order
# (as if looking at the back of the papyrus) and show that next to the front on the FRONT's brightness scale.
# If the front shows strokes and the back shows only soft blobs, the strokes are a little more likely to be real ink.
# This is our own small version of his idea, so any mistakes in it are ours. It is a hint, never proof.
# The scale: the front's median (p50) -> 0 and its 99.5th percentile -> 1, and exactly the same mapping for the back.
# The back is never stretched on its own range (that would make blobs look like ink).
# Quicker back reading (Manaf's follow-up tip): read the BACK only with one plain pass and bigger steps between patches
# (no overlap: each patch is one tile wide apart, so about a quarter of the patches), and no mirror repeats (villa's
# optional --tta-mirror, which this app never turns on). The front is read exactly as before.
def use_fast_back_pass(infer) -> None:
    """Make villa's reversed pass (the back of the sheet) a single quick pass with no overlap. The forward pass is untouched."""
    import copy
    orig = infer.infer_single_zarr
    if getattr(orig, "_fast_back", False):
        return

    def infer_single_zarr(*, args, layer_direction="forward", **kw):
        if layer_direction == "reverse":
            args = copy.copy(args)  # the forward pass keeps its own settings
            args.overlap, args.stride = 0.0, None  # stride = one full tile (villa allows no bigger step)
            args.blend_mode = "constant"  # tiles no longer overlap, so no blending weights are needed
            if hasattr(args, "tta_mirror"):
                args.tta_mirror = False
        return orig(args=args, layer_direction=layer_direction, **kw)

    infer_single_zarr._fast_back = True
    infer.infer_single_zarr = infer_single_zarr


def back_check_scale(fwd):
    """(lo, hi, p95) from the front map's written pixels (value > 0), as in the usual preview."""
    import numpy as np
    valid = fwd[fwd > 0]
    if not valid.size:
        return 0.0, 255.0, 255.0
    return (float(np.median(valid)), float(np.percentile(valid, 99.5)), float(np.percentile(valid, 95)))


def back_check_stats(fwd, rev) -> dict:
    """Two plain numbers over the area the front map wrote: the share of pixels brighter than the front's own
    95th-percentile level (front vs back), and the average brightness on the shared 0-1 scale."""
    import numpy as np
    fwd = np.asarray(fwd, dtype="float32"); rev = np.asarray(rev, dtype="float32")
    h, w = min(fwd.shape[0], rev.shape[0]), min(fwd.shape[1], rev.shape[1])
    fwd, rev = fwd[:h, :w], rev[:h, :w]
    lo, hi, p95 = back_check_scale(fwd)
    mask = fwd > 0
    n = int(mask.sum())
    if not n:
        return {"pixels": 0, "lo": lo, "hi": hi, "p95": p95, "front_above_p95": 0.0, "back_above_p95": 0.0,
                "front_mean": 0.0, "back_mean": 0.0}
    scale = lambda a: np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1)
    return {"pixels": n, "lo": lo, "hi": hi, "p95": p95,
            "front_above_p95": float((fwd[mask] > p95).mean()), "back_above_p95": float((rev[mask] > p95).mean()),
            "front_mean": float(scale(fwd[mask]).mean()), "back_mean": float(scale(rev[mask]).mean())}


def back_check_sentence(st: dict) -> str:
    return (f"Pixels brighter than the front's 95th-percentile level: front {st['front_above_p95']*100:.1f}%, "
            f"back {st['back_above_p95']*100:.1f}%. Average brightness on the same scale: front {st['front_mean']:.2f}, "
            f"back {st['back_mean']:.2f}.")


def back_check_png(fwd_tif: Path, rev_tif: Path, png: Path, fast_back: bool = False) -> dict:
    """Write front | back side by side, both on the front's scale, with short labels and the numbers. Returns the stats."""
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


def segment_preview(volume: str, out_png: Path, max_side: int = 1400) -> dict:
    """A quick low-resolution look at the segment (middle layer of a coarse pyramid level)."""
    import numpy as np
    from PIL import Image
    from vc_reader.reader import open_node
    root = open_node(volume) if "://" in volume else open_node(str(Path(volume)))
    full = root["0"].shape if not hasattr(root, "shape") else root.shape
    if hasattr(root, "shape"):
        arr, level = root, 0
    else:
        arr, level = None, 0
        for lv in range(6, -1, -1):
            try:
                a = root[str(lv)]
            except Exception:
                continue
            if max(a.shape[1:]) >= 600 or lv == 0:
                arr, level = a, lv
                break
        arr = arr if arr is not None else root["0"]
    z = arr.shape[0] // 2
    im = np.asarray(arr[z]).astype("float32")
    v = im[im > 0]
    lo, hi = (float(np.percentile(v, 1)), float(np.percentile(v, 99.5))) if v.size else (0.0, 255.0)
    img = Image.fromarray((np.clip((im - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype("uint8"))
    if max(img.size) > max_side:
        s = max_side / max(img.size)
        img = img.resize((max(1, int(img.size[0] * s)), max(1, int(img.size[1] * s))))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_png)
    return {"full_h": int(full[1]), "full_w": int(full[2]), "layers": int(full[0]), "level": level}


def scan_crop_png(volume: str, roi, out_png: Path, like_tif: Path, max_pixels: int = 40_000_000) -> Path | None:
    """Save the middle CT layer for the same area as the ink image (display aid for the overlay view only)."""
    try:
        import numpy as np, tifffile
        from PIL import Image
        from vc_reader.reader import open_node
        h, w = tifffile.imread(str(like_tif)).shape[:2]
        root = open_node(volume)
        full = root if hasattr(root, "shape") else root["0"]
        y0, y1, x0, x1 = roi if roi else (0, full.shape[1], 0, full.shape[2])
        level, arr = 0, full
        if not hasattr(root, "shape"):
            while (y1 - y0) * (x1 - x0) / 4 ** level > max_pixels and level < 5:
                level += 1
            arr = root[str(level)]
        f = 2 ** level
        im = np.asarray(arr[arr.shape[0] // 2, y0 // f: -(-y1 // f), x0 // f: -(-x1 // f)]).astype("float32")
        v = im[im > 0]
        lo, hi = (float(np.percentile(v, 1)), float(np.percentile(v, 99.5))) if v.size else (0.0, 255.0)
        img = Image.fromarray((np.clip((im - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype("uint8"))
        if img.size != (w, h):
            img = img.resize((w, h))
        img.save(out_png)
        return out_png
    except Exception as e:  # never fail a finished read over the display aid
        print(f"(could not save the scan layer for the overlay view: {e})", flush=True)
        return None


# ---------------------------------------------------------------- the run
class _Progress:
    """Wraps villa's patch loader so we can count finished patches and estimate time left."""

    def __init__(self, loader, phase: str, total_patches: int | None):
        self.loader, self.phase, self.total = loader, phase, total_patches
        try:
            self.total = self.total or len(loader.dataset)
        except Exception:
            pass

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        done, t0, last = 0, time.time(), 0.0
        emit(stage="infer", phase=self.phase, done=0, total=self.total, frac=0.0,
             msg="Reading the scroll... (the first patches are the slowest)")
        for batch in self.loader:
            yield batch
            try:
                done += int(batch[1].shape[0])
            except Exception:
                done += 1
            now = time.time()
            if now - last > 1.0 or (self.total and done >= self.total):
                last = now
                frac = done / self.total if self.total else None
                eta = (now - t0) / done * (self.total - done) if self.total and done else None
                emit(stage="infer", phase=self.phase, done=done, total=self.total, frac=frac, eta_s=eta,
                     msg=f"Reading the scroll: {done} of {self.total or '?'} patches")


# villa at the commit this app pins only accepts one training-loss name when it reads a checkpoint.
# Inference never uses that loss. Reader V4 (and other ScribblePU models) store BrierNNPULoss, so we drop
# unknown loss terms and, if none remain, put a dummy supported name in their place. The weights are unchanged.
_VILLA_INFER_LOSS = "LabelSmoothedDCAndBCELoss"


def _payload_for_inference(payload):
    if not isinstance(payload, dict):
        return payload
    cfg = payload.get("config")
    if not isinstance(cfg, dict):
        return payload
    loss = cfg.get("loss")
    terms = loss.get("terms") if isinstance(loss, dict) else None
    if not isinstance(terms, list) or all(not isinstance(t, dict) or t.get("name") == _VILLA_INFER_LOSS for t in terms):
        return payload
    kept = [t for t in terms if not isinstance(t, dict) or t.get("name") == _VILLA_INFER_LOSS]
    if not kept:
        kept = [{"name": _VILLA_INFER_LOSS, "metric_name": "unused-at-inference", "weight": 1.0}]
    payload = dict(payload)
    payload["config"] = {**cfg, "loss": {**loss, "terms": kept}}
    return payload


def _allow_scribblepu_checkpoints(infer) -> None:
    orig = infer.load_checkpoint
    if getattr(orig, "_vesuvius_reader_loss_shim", False):
        return
    def load_checkpoint(path, *a, **kw):
        return _payload_for_inference(orig(path, *a, **kw))
    load_checkpoint._vesuvius_reader_loss_shim = True
    infer.load_checkpoint = load_checkpoint


def _use_model_tile(infer, model: str, ckpt: Path) -> None:
    """Run each checked model at the tile size its authors used (Argus V3: 256 px; ink-sdk does the same).

    villa takes the tile size from the checkpoint's stored crop size (384 px in the current files), so this only
    changes anything for a model whose table entry says otherwise. Reader V3 is never touched."""
    tile = model_info(model).get("tile")
    if model == DEFAULT_MODEL or not tile or sha256_of(ckpt) != model_info(model)["sha256"]:
        return
    import dataclasses
    orig = infer.configure_model
    def configure_model(args):
        cm = orig(args)
        return cm if cm.patch_size == tile else dataclasses.replace(cm, patch_size=int(tile))
    infer.configure_model = configure_model


def run(volume: str, out_prefix: Path, roi=None, direction="forward", threads=0, batch=0,
        overlap=0.5, loader_threads=4, checkpoint: Path | None = None, model: str = DEFAULT_MODEL,
        reverse_check: bool = False, fast_back: bool = False) -> list[Path]:
    if fast_back:
        reverse_check = True  # the quick back reading is a kind of back check
    if reverse_check:  # normal order plus the back; the "Layer order" choice is not used for this check
        direction = "both"
    setup_paths()
    info = cpu_info()
    threads = threads or auto_threads(info)
    batch = batch or auto_batch(info)
    import torch
    torch.set_num_threads(threads)
    try:
        import vc_reader
    except ImportError as e:
        raise RuntimeError("vc_reader is missing from this install") from e
    from vesuvius.ink_detection.inference import infer

    ckpt = fetch_checkpoint(checkpoint, model)
    _allow_scribblepu_checkpoints(infer)
    _use_model_tile(infer, model, ckpt)
    if fast_back:
        use_fast_back_pass(infer)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    phases = ["forward", "reverse"] if direction == "both" else [direction]
    phase_iter = iter(phases)
    total_holder: dict = {}

    import logging
    class _Grab(logging.Handler):  # villa logs "Selected N patches for inference"
        def emit(self, record):
            try:
                if record.msg.startswith("Selected %d patches"):
                    total_holder["n"] = int(record.args[0])
            except Exception:
                pass
    logging.getLogger(infer.__name__).addHandler(_Grab())

    orig = infer.run_block_inference
    def wrapped(**kw):
        kw["loader"] = _Progress(kw["loader"], next(phase_iter, "forward"), total_holder.get("n"))
        return orig(**kw)
    infer.run_block_inference = wrapped

    argv = [volume, str(ckpt), str(out_prefix.with_suffix(".tif")), "--device", "cpu",
            "--overlap", str(overlap), "--blend-mode", "hann", "--direction", direction,
            "--batch-size", str(batch), "--no-compile"]
    if loader_threads > 0:
        # Threads instead of spawned worker processes: less RAM, no extra torch imports (slow on Windows).
        argv += ["--num-workers", "0", "--loader-threads", str(loader_threads)]
    if roi:
        argv += ["--roi", *map(str, roi)]
    emit(stage="start", msg=f"Using {threads} CPU threads, batch {batch}, model {model_info(model)['label']}",
         threads=threads, batch=batch, model=model, model_label=model_info(model)["label"],
         torch=torch.__version__, backend="lite" if getattr(vc_reader, "LITE", False) else "native", cpu=info)
    t0 = time.time()
    infer.main(argv)
    secs = time.time() - t0
    tifs = [out_prefix.with_suffix(".tif")]
    if direction == "both":
        tifs.append(out_prefix.with_name(out_prefix.name + "_reverse.tif"))
    pngs = []
    for tif in tifs:
        if tif.exists():
            if reverse_check and tif is not tifs[0]:
                continue  # the back is only shown on the front's scale (below), never stretched on its own
            png = tif.with_suffix(".png")
            preview_png(tif, png)
            pngs.append(png)
    back = None
    if reverse_check and all(t.exists() for t in tifs):
        try:
            png = out_prefix.with_name(out_prefix.name + "_back_check.png")
            st = back_check_png(tifs[0], tifs[1], png, fast_back=fast_back)
            back = {"image": str(png), "stats": st, "text": back_check_sentence(st), "fast_back": bool(fast_back)}
        except Exception as e:  # never fail a finished read over the check
            print(f"(could not make the back-of-the-sheet check: {e})", flush=True)
    scan = scan_crop_png(volume, roi, out_prefix.with_name(out_prefix.name + "_scan_layer.png"), tifs[0]) if pngs else None
    emit(stage="done", msg=f"Done in {secs/60:.1f} minutes", seconds=secs, images=[str(p) for p in pngs],
         back_check=back,
         model=model, model_label=model_info(model)["label"],
         scan=str(scan) if scan else None,
         tifs=[str(t) for t in tifs if t.exists()])
    return pngs


def exit_with_parent() -> None:
    """If the app window is closed, stop too (otherwise a closed window could leave the CPU busy)."""
    ppid = int(os.environ.get("VESUVIUS_READER_PARENT", "0") or 0)
    if not ppid:
        return
    try:
        import psutil
        parent = psutil.Process(ppid)
        created = parent.create_time()
    except Exception:
        return
    import threading
    def watch():
        while True:
            time.sleep(2)
            try:
                alive = parent.is_running() and parent.create_time() == created
            except Exception:
                alive = False
            if not alive:
                os._exit(3)
    threading.Thread(target=watch, daemon=True).start()


def main(argv=None) -> int:
    exit_with_parent()
    ap = argparse.ArgumentParser(description="Vesuvius Reader worker")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("volume")
    r.add_argument("--out", required=True)
    r.add_argument("--roi", nargs=4, type=int)
    r.add_argument("--direction", choices=("forward", "reverse", "both"), default="forward")
    r.add_argument("--threads", type=int, default=0)
    r.add_argument("--batch-size", type=int, default=0)
    r.add_argument("--overlap", type=float, default=0.5)
    r.add_argument("--loader-threads", type=int, default=4)
    r.add_argument("--checkpoint")
    r.add_argument("--reverse-check", action="store_true",
                   help="also read the back of the sheet (reversed layers) and save front | back on the front's scale")
    r.add_argument("--fast-back-check", action="store_true",
                   help="back-of-the-sheet check with a quicker back reading (one pass, no overlap); turns on --reverse-check")
    r.add_argument("--model", choices=tuple(MODELS), default=DEFAULT_MODEL,
                   help="which ink model to use (downloaded on demand; default reader-v3)")
    p = sub.add_parser("preview")
    p.add_argument("volume")
    p.add_argument("--out", required=True)
    s = sub.add_parser("selftest")
    s.add_argument("--out", default=str(data_dir() / "selftest" / "selftest"))
    sub.add_parser("info")
    sub.add_parser("models")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "run":
            run(a.volume, Path(a.out), a.roi, a.direction, a.threads, a.batch_size, a.overlap,
                a.loader_threads, Path(a.checkpoint) if a.checkpoint else None, a.model,
                a.reverse_check or a.fast_back_check, a.fast_back_check)
        elif a.cmd == "preview":
            setup_paths()
            meta = segment_preview(a.volume, Path(a.out))
            emit(stage="preview", image=a.out, **meta)
        elif a.cmd == "selftest":
            pngs = run(SELFTEST_VOLUME, Path(a.out), SELFTEST_ROI)
            import numpy as np, tifffile
            t = tifffile.imread(str(Path(a.out).with_suffix(".tif")))
            ref = tifffile.imread(str(HERE / "selftest_reference.tif"))  # Linux CPU run, 2026-11-21
            ok = t.shape == ref.shape
            same = float((t == ref).mean()) if ok else 0.0
            maxdiff = int(np.abs(t.astype(int) - ref.astype(int)).max()) if ok else 255
            ok = ok and same >= 0.95 and maxdiff <= 2  # float rounding differs a little between CPUs/threads
            emit(stage="selftest", ok=bool(ok), shape=list(t.shape), identical_frac=same, max_diff=maxdiff,
                 images=[str(x) for x in pngs])
            return 0 if ok else 1
        elif a.cmd == "models":
            emit(stage="models", models=models_summary(), data_dir=str(data_dir()))
        elif a.cmd == "info":
            info = cpu_info()
            emit(stage="info", cpu=info, threads=auto_threads(info), batch=auto_batch(info), data_dir=str(data_dir()))
    except Exception as e:  # show a friendly message in the app, full traceback in the log
        import traceback
        traceback.print_exc()
        emit(stage="error", msg=f"{type(e).__name__}: {e}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

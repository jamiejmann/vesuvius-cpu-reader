# Read a Herculaneum scroll segment on a laptop CPU — no GPU, no compiler

> Tested with villa @ c8f3ba4 (Nov 20, 2026). Numbers are from one Linux box (8 vCPU Xeon with AMX, 16 GB RAM, no GPU,
> shared with other jobs). Tested on Linux and Windows (AMD Ryzen 5 7520U laptop, no GPU, no compiler: the 2048×4096 example ran in 681 s); macOS not yet tested.

One command turns a published Vesuvius Challenge surface volume into an ink image with **Reader V3**, the 9 µm ink model
now used in most First Letters submissions. It streams just the chunks it needs from the public open-data bucket, runs on
the CPU in ≤ 2 GB of RAM, and produces the same ink map as a GPU run of the same model (98.4 % of pixels identical,
all within 1/255).

![PHerc1447 w058, Reader V3 on CPU (top) vs the team's published Reader V3 map (bottom)](figures/1447_w058_cpu_vs_team_gpu.png)

*PHerc1447 segment w058 (8.64 µm), a 2048 × 4096 px area (≈18 × 35 mm). Top: this script on CPU. Bottom: the Reader V3
prediction published in the open-data bucket for the same segment. Display: median → 99.5th percentile stretch.*

## Quick start (any OS with Python 3.10+; nothing to compile)

```bash
# 1. Environment with CPU-only PyTorch (≈1 GB; no CUDA wheels)
python -m venv .venv && source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-cpu.txt
pip install ./vcr_lite                                      # pure-Python stand-in for villa's vc_reader (see below)

# 2. villa's ink-inference code, without the rest of the monorepo (≈30 MB, a few seconds)
git clone --depth 1 --filter=blob:none --sparse https://github.com/ScrollPrize/villa.git
git -C villa sparse-checkout set vesuvius/src/vesuvius

# 3. Read a segment (downloads the Reader V3 checkpoint once and checks its sha256)
python read_segment_cpu.py \
  s3://vesuvius-challenge-open-data/PHerc1447/segments/20260928183143-w058/surface-volumes/8.64um-1.2m-116keV-volume-20250521151220.zarr \
  --roi 1500 3548 800 4896 --out out/w058 --villa villa
# -> out/w058.tif (8-bit ink score, white = ink) and out/w058.png (preview)
```
Drop `--roi` to read the whole segment. Use `--direction both` once per new segment and keep the order that shows letters.

## How fast?

Same 2048 × 4096 area of PHerc1447 w058 (299 patches of 17 × 384 × 384), streamed from S3, forward direction:

| Setting | Time | Peak RAM | Output vs team's GPU map |
|---|---|---|---|
| villa defaults on CPU (torch uses all 8 threads on a busy box) | 2,096 s | 1.3 GB | 98.4 % identical, max diff 1/255 |
| **this script, default** (threads = idle cores, batch 2) | **161 s** | 1.8 GB | same |
| `--compile` | 155 s (incl. ~30 s warm-up) | 1.9 GB | same |
| `--bf16` (experimental, AMX CPUs) | 115 s | 1.5 GB | 69 % identical, 97 % within 2/255, letters unchanged |
| Whole segment, 4580 × 8080 px, default | 487 s (8.1 min, 893 patches) | 2.0 GB | 98.6 % identical, max diff 1/255 |

**The big win is thread count.** On a CPU that is already partly busy, PyTorch's default of one thread per core made each
patch 5–8× slower (4.5 s vs 0.45–0.6 s per patch in a micro-benchmark). The script samples idle cores for half a second and
uses that many threads; pass `--threads N` to override.

Tried and not worth it on this model: `channels_last` (no gain; the 3-D stem cannot use it), dynamic int8 quantization (no
effect; the model has no Linear layers to quantize), larger batches beyond 2–4 (≈10 % at most). `--amp-dtype bf16` in villa's
CLI is ignored on CPU because villa only autocasts on CUDA; `--bf16` here patches that single call.

## What `vcr_lite` is, and when to use it

Since villa #2440, ink inference imports `vc_reader`, villa's C++ reader. On Linux you can build it (6 min with 2 jobs, ~3.6 GB
per compiler process); on Windows it currently needs the Visual Studio clang-cl toolchain and Ahggggg's open PR #2533. If you
can't or don't want to compile, `pip install ./vcr_lite` provides the few `vc_reader` functions flat ink inference uses
(Zarr reading via zarr-python, the robust/percentile normalization, TIFF writing). Its output is **byte-identical** to the
native reader in our tests (0 of 1,048,576 pixels differ; normalization max difference ≤ 1 float32 ulp). It is a stop-gap for
inference only; everything else in villa should use the real `vc_reader`.

## Known snags (and fixes)
- `timm` from PyPI may pull a CUDA `torchvision` that breaks CPU torch (`operator torchvision::nms does not exist`):
  reinstall torchvision from `https://download.pytorch.org/whl/cpu`.
- villa's full `uv sync --extra models` builds the whole C++ tree and downloads CUDA wheels; flat ink inference does not need it.
- Reader V3's README mentions `koine_machines.inference.infer`; on current villa main it is `vesuvius.ink_detection.inference.infer`.
- A local copy without pyramid levels makes the occupancy scan read the full-resolution array; keep the published pyramid or
  use `--roi`.

## Other ink models (optional)
Reader V3 stays the default. Two related models use the same network and file layout, so this script and the Windows app
can run them unchanged. Each one downloads on demand into its own file and is checked against its own sha256:

| `--model` | Model | By | License | Download |
|---|---|---|---|---|
| `reader-v3` (default) | Reader V3 | Domenico Russo | MIT | 138 MB |
| `argus-v3` | [Argus V3](https://huggingface.co/ruiconte/argus-v3): average of 4 Reader V3 fine-tunes on native 8–9 µm scans | ruiconte (Louis De Puyfontaine) | MIT | 273 MB |
| `scribblepu` | [ScribblePU / Reader-PU](https://huggingface.co/domenicor046/scribble-pu) (`reader-pu-deconly-soup50.pth`): Reader V3 retuned from thin hand-drawn lines | Domenico Russo | MIT | 273 MB |
| `reader-v4` | [Reader V4](https://huggingface.co/domenicor046/reader-v4): trained from scratch with ScribblePU. Its author reports thinner, better-separated letters at the same speed as Reader V3. Reader V3 stays the default. | Domenico Russo | MIT | 138 MB |

```bash
python read_segment_cpu.py <surface-volume.zarr> --roi 2200 2584 2200 2968 --out out/w058_argus --model argus-v3 --villa villa
```
On the app's 384 × 768 px self-test area of PHerc1447 w058 (4 CPU threads): Reader V3 about 16 s, Argus V3 about 11 s
(it runs on the 256 px tiles it was fine-tuned on), ScribblePU about 16 s, Reader V4 about the same as Reader V3.
The quality claims belong to each model's authors (see their pages); this repo only makes them easy to try side by side on a CPU.

## Back of the sheet (optional check)
`--reverse-check` (and a tick box, "Also read the back of the sheet (check)", in the Windows app) reads the same layers a second
time in the opposite order, as if looking at the back of the papyrus, and writes `<out>_back_check.png`: the front on the left
and the back on the right, **both on the front's brightness scale** (the front's median to its 99.5th percentile; the back is never
stretched on its own range). Under the picture are two plain numbers: the share of pixels brighter than the front's own
95th-percentile level (front vs back), and the average brightness on that shared scale. If the front shows strokes and the back
shows only soft blobs, the strokes are a little more likely to be real ink. It is a hint, not proof, and it reads nothing new
into the scan. It is off by default, so a normal read is unchanged; with it on, the read takes roughly 1.5-2 times as long.

```bash
python read_segment_cpu.py <surface-volume.zarr> --roi 2200 2584 2200 2968 --out out/w058 --reverse-check --villa villa
```
On the app's 384 × 768 px self-test area of PHerc1447 w058 (Reader V3, 4 CPU threads, a shared 8-core Linux machine, not Windows),
a forward-only read took about 25 s and forward plus back about 44 s.

This idea comes from **Manaf**'s MIT-licensed [vesuvius-lowram-unwrap](https://github.com/Manaf-ship-it/vesuvius-lowram-unwrap)
("reverse (verso) control shown on the same intensity scale"). This is our own small version of it, so any mistakes in it are ours.
**Quicker back reading (optional):** `--fast-back-check` does the same check, but reads only the back with one plain pass and
bigger steps between patches (no overlap between patches, and no mirror repeats). In the Windows app it is a second tick box,
"Quicker back reading (saves time)", shown under the back-of-the-sheet tick box and off unless you tick it. The front is read
exactly as before. The back can look a little blockier. Manaf suggested this quicker way as a follow-up to the back-of-the-sheet
idea; thank you, Manaf.

(`--direction both` is a different, older option: it writes the reversed read on its own scale so you can find which layer order
suits a segment.)

## Credits
- **Reader V3** by **Domenico Russo** (@klavis223) — model, checkpoint (MIT) and evaluation:
  github.com/DomRusso2/reader-v3, huggingface.co/domenicor046/reader-v3.
- **Argus V3** by **ruiconte (Louis De Puyfontaine)** (MIT), built on Reader V3: huggingface.co/ruiconte/argus-v3,
  github.com/ruiconte/ink-swarm.
- **ScribblePU / Reader-PU** by **Domenico Russo** (MIT): huggingface.co/domenicor046/scribble-pu, github.com/DomRusso2/scribble-pu.
- **Reader V4** by **Domenico Russo** (MIT): huggingface.co/domenicor046/reader-v4, github.com/DomRusso2/reader-v4.
  Like Reader V3, its published training list includes public PHerc. Paris 4 segments (publication hold until 25 June 2027).
  PHerc. 0800 was not found in that list.
- **Manaf** (github.com/Manaf-ship-it/vesuvius-lowram-unwrap, MIT) — the idea of showing the reverse (back-of-the-sheet) read next to the front
  on the front's intensity scale, used for the optional `--reverse-check`.
- **villa** by the Vesuvius Challenge team and contributors — the inference code this script calls (github.com/ScrollPrize/villa).
- **Ahggggg** — Windows reports and PRs (#2533 native vc_reader build on Windows, #2419 render hang on exit, #2420 Intel XPU)
  that showed where CPU and non-NVIDIA users get stuck. This repo complements that work rather than replacing it.
- PHerc1447 surface volume and the reference Reader V3 map: Vesuvius Challenge open data.

## Data license and citation
Vesuvius Challenge data is licensed **CC BY-NC 4.0** unless noted otherwise: non-commercial use, with attribution. If you
publish or present results, cite *Vesuvius Challenge – CT Scans of Herculaneum Papyri* (Angelotti, Parsons, Johnson, et al.,
Vesuvius Challenge); legacy Scrolls 1–4 data comes from EduceLab-Scrolls (Parsons et al., 2023, arXiv:2304.02084).
The code in this repo is MIT; outputs you make from the data inherit the data's terms.

## Status
Tested on Linux and on Windows (PowerShell 5.1, Python 3.12.9, CPU-only torch, `vcr_lite`, AMD Ryzen 5 7520U: 681 s for the quick-start example). Windows tip: if `activate` is blocked, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`; Python 3.12 is the tested version. macOS and more Windows testers wanted — please report: OS, CPU, Python version, the command, time, and any error.

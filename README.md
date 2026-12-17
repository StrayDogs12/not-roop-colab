[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Van-wise/roop-colab/blob/main/roop_v1_3_ipynb.ipynb)  roop_v1_3

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Van-wise/roop-webui-colab/blob/main/roop-webui.ipynb)  roop-webui

## Feature branch: face swap, enhancement and occlusion

This branch keeps the existing InSwapper-128 model and adds optional foreground-aware blending plus selectable face-restoration backends. The occlusion model preserves detected hands and non-person COCO objects where they overlap a target face. It is optional because it adds dependencies, model downloads and per-frame inference time.

### Consent and responsible use

Use face replacement only with the explicit permission of every identifiable person whose likeness appears in the source or target media. Do not create or share deceptive, intimate, or otherwise harmful depictions. The swapper requires an explicit acknowledgement before processing: set `ROOP_I_HAVE_CONSENT=1` only after you have confirmed permission. The software does not verify that claim. Follow the applicable law, platform rules and Colab terms; this branch does not attempt to bypass runtime restrictions.

### Configuration

The feature-branch notebook clones this fork directly. If you already have an older Colab runtime open, rerun its setup cell to fetch the latest branch code before processing. Set these environment variables before running `run.py`:

```python
import os
os.environ['ROOP_I_HAVE_CONSENT'] = '1'  # only after confirming permission
os.environ['ROOP_OCCLUSION_MASK'] = '1'  # optional; defaults off
os.environ['ROOP_FACE_ENHANCER'] = 'gfpgan'  # gfpgan, codeformer, or gpen
# CodeFormer only, optional fidelity setting from 0 to 1 (default 0.7)
os.environ['ROOP_CODEFORMER_FIDELITY'] = '0.7'
# CodeFormer only, path of the cloned sczhou/CodeFormer checkout (default /content/CodeFormer)
os.environ['ROOP_CODEFORMER_ROOT'] = '/content/CodeFormer'
```

Use the normal project command and include `face_enhancer` in `--frame-processor` when restoration is wanted, for example:

```bash
python run.py -s source.jpg -t target.mp4 -o output.mp4 --frame-processor face_swapper face_enhancer --execution-provider cuda
```

### Optional model setup and licenses

- **GFPGAN v1.4** is the default enhancer and uses the repository's existing dependency/model setup. Follow upstream licensing, including any third-party components.
- **CodeFormer** needs the official `sczhou/CodeFormer` source tree (the BasicSR build installed for GFPGAN has no `codeformer_arch.py`). Clone it and point `ROOP_CODEFORMER_ROOT` at it; on Colab the notebook clones it to `/content/CodeFormer` automatically. Its upstream S-Lab License 1.0 permits non-commercial use only. See [Running CodeFormer without installing it](#running-codeformer-without-installing-it).
- **GPEN-BFR-2048** requires the optional ModelScope dependency: `pip install -r requirements-enhancers-colab.txt`. The official ModelScope model card labels the checkpoint Apache License 2.0; the 2048 weights are about 285 MB and are fetched through ModelScope when first used. GPU memory and runtime needs are higher than GFPGAN.
- **Occlusion masks** require MediaPipe and torchvision: `pip install -r requirements-occlusion-colab.txt`. The object-segmentation weights are obtained through torchvision's standard pretrained-weight mechanism. MediaPipe Tasks HandLandmarker (mediapipe>=0.10.31) detects hand landmarks; torchvision Mask R-CNN detects common non-person objects (it is not guaranteed to recognize every item, such as every microphone). Person masks are deliberately excluded so an entire person is not mistaken for an occluder. Masks are heuristic and should be reviewed on the output.
- **Target-face contour mask** is a separate optional setting (`ROOP_FACE_CONTOUR_MASK=1`, default off; the notebook exposes `EnableFaceContourMask`). It uses MediaPipe Face Landmarker to feather the paste-back area to the detected target face oval; optional dependency/model are installed/downloaded only when enabled (`pip install -r requirements-face-contour-colab.txt`, model file fetched at runtime, not stored in the repo). Feather defaults to 2% of face-box width (`ROOP_FACE_CONTOUR_FEATHER=0.02`). This can reduce swapped pixels spilling beyond the target face edge, but it does not change InSwapper-128's generated jaw anatomy and may leave a visible seam where source and target shapes differ. If landmark matching fails on a frame, the code falls back to the unmasked swap. This pass runs before the separate occlusion-preservation pass, so detected foreground objects remain on top.

### Running CodeFormer without installing it

A plain `git clone https://github.com/sczhou/CodeFormer` is **not** importable: `basicsr/__init__.py` ends
with `from .version import __gitsha__, __version__`, and `basicsr/version.py` is generated by
`python basicsr/setup.py develop`. It also walks `basicsr.data`, `basicsr.losses`, `basicsr.models` and
`basicsr.ops` at import time, which pull `lpips`, `lmdb`, `wandb`, `distutils` (removed in Python 3.12)
and an attempt to build the DCN CUDA extension. So `from basicsr.archs.codeformer_arch import CodeFormer`
fails with one of:

```
ModuleNotFoundError: No module named 'basicsr.version'
ModuleNotFoundError: No module named 'lpips'
ModuleNotFoundError: No module named 'lmdb'
```

`roop/codeformer_loader.py` avoids all of it: it imports only the three files the architecture needs
(`basicsr/archs/codeformer_arch.py`, `basicsr/archs/vqgan_arch.py` and the small `basicsr/utils` helpers)
through stub packages, so no `pip install -r CodeFormer/requirements.txt` is required, and it restores
`sys.modules` afterwards so GFPGAN can still use the installed BasicSR. If a normal import works, that
route is used instead. The loader also creates the missing `basicsr/version.py` when the checkout is
writable, and `roop.core` logs which route was taken (`CodeFormer architecture loaded (file load from ...)`).

Weights are looked up in `<checkout>/models` first (the folder `wise.py` downloads into), then in the
older `roop/models` location, and only then downloaded. Downloaded files are written as `<name>.part` and
renamed only after the size matches `Content-Length` and the header matches **the format the extension
promises** (`roop.utilities.looks_like_payload`): a `.pth`/`.pt` must be a zip or legacy pickle container,
a `.task`/`.tflite` a zip or `TFL3` bundle, a `.zip` a real archive, and anything that starts with an
HTML/XML/JSON error page is refused. An interrupted transfer or an error page can therefore no longer be
loaded as a model, while a valid MediaPipe bundle is not thrown away for lacking a PyTorch header. A file
already on disk that turns out to be an error page is moved to `<name>.invalid` and fetched again.
Set `ROOP_MODEL_DIR` to use another folder. The known weights and their URLs live in
`roop.utilities.WEIGHT_URLS`:

| file | size | source |
| --- | --- | --- |
| `GFPGANv1.4.pth` | ~337 MB | TencentARC/GFPGAN release v1.3.4 |
| `codeformer.pth` | 359 MB | sczhou/CodeFormer release v0.1.0 |

`wise.py` downloads `codeformer.pth` only when `ROOP_FETCH_CODEFORMER=1` (notebook cell 1:
"预下载CodeFormer"); otherwise cell 3 fetches it before the run starts.

### Loading a CodeFormer checkpoint on torch 2.6+

`torch.load` defaults to `weights_only=True` from torch 2.6, which refuses the metadata entries that the
official `codeformer.pth` ships next to the weights (an `UnpicklingError`, for example about a key such as
`label_txt`). `roop/processors/frame/face_enhancer.py` therefore tries three routes and logs each refusal:

1. a strict load;
2. a strict load after allowlisting the globals a CodeFormer release references
   (`numpy..._reconstruct`, `numpy.ndarray`, `argparse.Namespace`, `codecs.encode`), so the restriction
   stays in place;
3. `weights_only=False`, which can execute code inside the pickle. It prints the file's sha256 prefix so
   you can confirm which file was read, and it is skipped entirely when `ROOP_ALLOW_UNSAFE_LOAD=0`.

Non-tensor entries (`label_txt`, `config`, ...) are ignored when the state dict is selected; `params_ema`
is preferred, then `params`.

### Optional mask models

`EnableFaceContourMask` and `EnableOcclusionMask` need `face_landmarker.task` / `hand_landmarker.task`
plus a torchvision Mask R-CNN weight. Those MediaPipe assets live in `<checkout>/checkpoints` and are
**zip/flatbuffer bundles, not PyTorch weights**. They are now loaded during `pre_start`: if an asset or a
dependency cannot be prepared, the run stops before the first frame and says why, instead of retrying the
download on every frame and then producing a video that silently skipped the mask you asked for.

### Checking whether a run really changed anything

`run.py` is headless and now fails loudly. A run that touched no frame exits with status 1 instead of
printing a success message, and every run ends with counter lines you can read directly:

- `[ROOP.SUMMARY] ROOP.FACE-SWAPPER: 300 frames read, 287 frames with a detected face, 287 faces processed, 287 frames changed, 13 frames returned untouched`
- `[ROOP.SUMMARY] ROOP.FACE-ENHANCER: ...` (a model that failed to load is reported here, not hidden)
- `[ROOP.WARN] ...` one-off reasons, for example "no face detected in at least one frame"
- `[ROOP.FFMPEG] ...` the real ffmpeg stderr when a frame-extraction or encoding command fails

Cases that are now treated as failures instead of successes: a processor whose `pre_check`/`pre_start`
returns false (missing dependency, missing weights, consent not confirmed), ffmpeg exiting non-zero,
an empty or missing output file, an output byte-identical to the target, and zero changed frames.
NVENC encoders (`h264_nvenc`, `hevc_nvenc`) are probed once with `ffmpeg -encoders`; when unavailable
or when encoding fails, the run retries with `libx264` and prints why
(`Encoded with libx264 because h264_nvenc failed`). Colab's T4 usually has no NVENC support, so
`libx264` is the safe choice.

Optional backends and models are not bundled in this repository. Check current upstream licenses and runtime compatibility before installing them. The defaults remain InSwapper-128 and GFPGAN; face-contour and occlusion masks are disabled.
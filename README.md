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
- **CodeFormer** requires the official `sczhou/CodeFormer` source and its dependencies to be installed so `basicsr.archs.codeformer_arch` is importable. Its upstream S-Lab License 1.0 permits non-commercial use; do not select it for commercial use without authorization. The official checkpoint is fetched from the CodeFormer v0.1.0 release when first used.
- **GPEN-BFR-2048** requires the optional ModelScope dependency: `pip install -r requirements-enhancers-colab.txt`. The official ModelScope model card labels the checkpoint Apache License 2.0; the 2048 weights are about 285 MB and are fetched through ModelScope when first used. GPU memory and runtime needs are higher than GFPGAN.
- **Occlusion masks** require MediaPipe and torchvision: `pip install -r requirements-occlusion-colab.txt`. The object-segmentation weights are obtained through torchvision's standard pretrained-weight mechanism. MediaPipe Tasks HandLandmarker (mediapipe>=0.10.31) detects hand landmarks; torchvision Mask R-CNN detects common non-person objects (it is not guaranteed to recognize every item, such as every microphone). Person masks are deliberately excluded so an entire person is not mistaken for an occluder. Masks are heuristic and should be reviewed on the output.
- **Target-face contour mask** is a separate optional setting (`ROOP_FACE_CONTOUR_MASK=1`, default off; the notebook exposes `EnableFaceContourMask`). It uses MediaPipe Face Landmarker to feather the paste-back area to the detected target face oval; optional dependency/model are installed/downloaded only when enabled (`pip install -r requirements-face-contour-colab.txt`, model file fetched at runtime, not stored in the repo). Feather defaults to 2% of face-box width (`ROOP_FACE_CONTOUR_FEATHER=0.02`). This can reduce swapped pixels spilling beyond the target face edge, but it does not change InSwapper-128's generated jaw anatomy and may leave a visible seam where source and target shapes differ. If landmark matching fails on a frame, the code falls back to the unmasked swap. This pass runs before the separate occlusion-preservation pass, so detected foreground objects remain on top.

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
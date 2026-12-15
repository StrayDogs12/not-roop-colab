[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Van-wise/roop-colab/blob/main/roop_v1_3_ipynb.ipynb)  roop_v1_3

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Van-wise/roop-webui-colab/blob/main/roop-webui.ipynb)  roop-webui

## Feature branch: face swap, enhancement and occlusion

This branch keeps the existing InSwapper-128 model and adds optional foreground-aware blending plus selectable face-restoration backends. The occlusion model preserves detected hands and non-person COCO objects where they overlap a target face. It is optional because it adds dependencies, model downloads and per-frame inference time.

### Consent and responsible use

Use face replacement only with the explicit permission of every identifiable person whose likeness appears in the source or target media. Do not create or share deceptive, intimate, or otherwise harmful depictions. The swapper requires an explicit acknowledgement before processing: set `ROOP_I_HAVE_CONSENT=1` only after you have confirmed permission. The software does not verify that claim. Follow the applicable law, platform rules and Colab terms; this branch does not attempt to bypass runtime restrictions.

### Configuration

The existing notebook may continue to run upstream `Van-wise/roop-colab` rather than this fork/branch. To test these changes, clone this repository's `feature/face-swap-enhancer-occlusion-mask` branch in Colab or run it locally. Set these environment variables before running `run.py`:

```python
import os
os.environ['ROOP_I_HAVE_CONSENT'] = '1'  # only after confirming permission
os.environ['ROOP_OCCLUSION_MASK'] = '1'  # optional; defaults off
os.environ['ROOP_FACE_ENHANCER'] = 'gfpgan'  # gfpgan, codeformer, or gpen
# CodeFormer only, optional fidelity setting from 0 to 1 (default 0.7)
os.environ['ROOP_CODEFORMER_FIDELITY'] = '0.7'
```

Use the normal project command and include `face_enhancer` in `--frame-processor` when restoration is wanted, for example:

```bash
python run.py -s source.jpg -t target.mp4 -o output.mp4 --frame-processor face_swapper face_enhancer --execution-provider cuda
```

### Optional model setup and licenses

- **GFPGAN v1.4** is the default enhancer and uses the repository's existing dependency/model setup. Follow upstream licensing, including any third-party components.
- **CodeFormer** requires the official `sczhou/CodeFormer` source and its dependencies to be installed so `basicsr.archs.codeformer_arch` is importable. Its upstream S-Lab License 1.0 permits non-commercial use; do not select it for commercial use without authorization. The official checkpoint is fetched from the CodeFormer v0.1.0 release when first used.
- **GPEN-BFR-2048** requires the optional ModelScope dependency: `pip install -r requirements-enhancers-colab.txt`. The official ModelScope model card labels the checkpoint Apache License 2.0; the 2048 weights are about 285 MB and are fetched through ModelScope when first used. GPU memory and runtime needs are higher than GFPGAN.
- **Occlusion masks** require MediaPipe and torchvision: `pip install -r requirements-occlusion-colab.txt`. The object-segmentation weights are obtained through torchvision's standard pretrained-weight mechanism. MediaPipe detects hand landmarks; torchvision Mask R-CNN detects common non-person objects (it is not guaranteed to recognize every item, such as every microphone). Person masks are deliberately excluded so an entire person is not mistaken for an occluder. Masks are heuristic and should be reviewed on the output.

Optional backends and models are not bundled in this repository. Check current upstream licenses and runtime compatibility before installing them. The defaults remain InSwapper-128, GFPGAN and occlusion masks disabled.
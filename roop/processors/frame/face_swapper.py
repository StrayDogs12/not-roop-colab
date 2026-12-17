from typing import Any, List, Callable
import cv2
import insightface
import numpy as np
import os
import threading

import roop.globals
import roop.processors.frame.core
from roop import diagnostics
from roop.core import update_status
from roop.face_analyser import get_one_face, get_many_faces
from roop.typing import Face, Frame
from roop.utilities import conditional_download, resolve_relative_path, is_image, is_video
from roop.occlusion import check_dependencies, composite_preserving_occlusions, get_occlusion_alpha
from roop.face_contour import check_dependencies as check_face_contour_dependencies
from roop.face_contour import composite_with_face_contour, get_face_contour_alpha

# The optional mask models are loaded during pre_start when the matching flag is on. The warm-up helpers
# are imported defensively so a checkout without them (or a stub in tests) still runs.
try:  # pragma: no cover - import shim
    from roop.face_contour import warm_up as warm_up_face_contour
except ImportError:  # pragma: no cover
    warm_up_face_contour = None
try:  # pragma: no cover - import shim
    from roop.occlusion import warm_up as warm_up_occlusion
except ImportError:  # pragma: no cover
    warm_up_occlusion = None

FACE_SWAPPER = None
THREAD_LOCK = threading.Lock()
NAME = 'ROOP.FACE-SWAPPER'


def _enabled(variable: str) -> bool:
    return os.environ.get(variable, '').strip().lower() in ('1', 'true', 'yes', 'on')


def get_face_swapper() -> Any:
    global FACE_SWAPPER

    with THREAD_LOCK:
        if FACE_SWAPPER is None:
            # wise.py downloads into <checkout>/checkpoints; the old fallback resolved one level too
            # high (../../ -> <parent of checkout>), so a local run could not find its own weights.
            candidates = ['/content/roop/checkpoints/inswapper_128.onnx',
                          resolve_relative_path('../checkpoints/inswapper_128.onnx'),
                          resolve_relative_path('../../checkpoints/inswapper_128.onnx')]
            model_path = next((path for path in candidates if os.path.isfile(path)), candidates[0])
            if not os.path.isfile(model_path):
                raise RuntimeError(
                    f'inswapper_128.onnx was not found. Looked in: {", ".join(candidates)}. Rerun the Colab '
                    'setup cell or download the model into <checkout>/checkpoints.')
            FACE_SWAPPER = insightface.model_zoo.get_model(model_path, providers=roop.globals.execution_providers)
    return FACE_SWAPPER


def pre_check() -> bool:
    if _enabled('ROOP_OCCLUSION_MASK'):
        try:
            check_dependencies()
        except RuntimeError as error:
            update_status(str(error), NAME)
            return False
    if _enabled('ROOP_FACE_CONTOUR_MASK'):
        try:
            check_face_contour_dependencies()
        except RuntimeError as error:
            update_status(str(error), NAME)
            return False
    return True


def _warm_up_optional_masks() -> bool:
    """Load the optional mask models now, so a broken asset stops the run instead of frame 400.

    Returning False matters: the run must not deliver a video that silently skipped a mask the user
    asked for, and retrying per frame would re-download megabytes until the process gives up.
    """
    masks = (
        ('ROOP_FACE_CONTOUR_MASK', 'face contour mask', globals().get('warm_up_face_contour')),
        ('ROOP_OCCLUSION_MASK', 'occlusion mask', globals().get('warm_up_occlusion')),
    )
    for flag, label, warm_up in masks:
        if not _enabled(flag) or warm_up is None:
            continue
        try:
            warm_up()
        except Exception as error:  # noqa: BLE001 - reported, then the run is refused
            update_status(f'{label} could not be prepared: {error}', NAME)
            diagnostics.warn(f'{NAME}: {label} could not be prepared, so the run is refused instead of '
                             f'producing output without it: {error}')
            return False
        diagnostics.warn(f'{NAME}: {label} models loaded.')
    return True


def pre_start() -> bool:
    if _enabled('ROOP_FACE_CONTOUR_MASK'):
        diagnostics.warn(f'{NAME}: face contour mask enabled (feather '
                         f'{os.environ.get("ROOP_FACE_CONTOUR_FEATHER", "0.02")}).')
    if _enabled('ROOP_OCCLUSION_MASK'):
        diagnostics.warn(f'{NAME}: occlusion mask enabled (MediaPipe hands + torchvision Mask R-CNN).')
    if not _enabled('ROOP_I_HAVE_CONSENT'):
        update_status('For consent-based use only. Set ROOP_I_HAVE_CONSENT=1 after confirming you have permission to use every identifiable person\'s likeness.', NAME)
        return False
    if not is_image(roop.globals.source_path):
        update_status('Select an image for source path.', NAME)
        return False
    elif not get_one_face(cv2.imread(roop.globals.source_path)):
        update_status('No face in source path detected.', NAME)
        return False
    if not is_image(roop.globals.target_path) and not is_video(roop.globals.target_path):
        update_status('Select an image or video for target path.', NAME)
        return False
    if not _warm_up_optional_masks():
        return False
    return True


def post_process() -> None:
    global FACE_SWAPPER
    FACE_SWAPPER = None


def swap_face(source_face: Face, target_face: Face, temp_frame: Frame) -> Frame:
    return get_face_swapper().get(temp_frame, target_face, source_face, paste_back=True)


def process_frame(source_face: Face, temp_frame: Frame) -> Frame:
    diagnostics.note(NAME, 'frames_read')
    if source_face is None:
        diagnostics.warn(f'{NAME}: the source face was lost during processing; frames are returned unchanged.')
        diagnostics.note(NAME, 'frames_unchanged')
        return temp_frame
    if roop.globals.many_faces:
        target_faces = get_many_faces(temp_frame) or []
    else:
        target_face = get_one_face(temp_frame)
        target_faces = [target_face] if target_face else []
    if not target_faces:
        diagnostics.note(NAME, 'frames_unchanged')
        if not diagnostics.snapshot().get(NAME, {}).get('frames_with_face'):
            diagnostics.warn(f'{NAME}: no face detected in the first frames. Animated, painted or very '
                             'small faces are not detected by insightface, and those frames stay untouched.')
        return temp_frame

    diagnostics.note(NAME, 'frames_with_face')
    diagnostics.note(NAME, 'faces_processed', len(target_faces))
    original_frame = temp_frame.copy()
    result = original_frame.copy()
    for target_face in target_faces:
        result = swap_face(source_face, target_face, result)

    # Restrict the paste-back area to target face ovals first. This changes only
    # compositing boundaries, not InSwapper's generated face geometry.
    if _enabled('ROOP_FACE_CONTOUR_MASK'):
        feather_ratio = float(os.environ.get('ROOP_FACE_CONTOUR_FEATHER', '0.02'))
        face_alpha = get_face_contour_alpha(original_frame, target_faces, feather_ratio)
        result = composite_with_face_contour(original_frame, result, face_alpha)
        diagnostics.note(NAME, 'frames_masked')

    # Keep foreground occluders as a separate, final preservation pass.
    if _enabled('ROOP_OCCLUSION_MASK'):
        alpha = get_occlusion_alpha(original_frame, target_faces)
        result = composite_preserving_occlusions(original_frame, result, alpha)
        diagnostics.note(NAME, 'frames_masked')
    if result.shape != temp_frame.shape or np.array_equal(result, temp_frame):
        diagnostics.note(NAME, 'frames_unchanged')
    else:
        diagnostics.note(NAME, 'frames_changed')
    return result


def process_frames(source_path: str, temp_frame_paths: List[str], update: Callable[[], None]) -> None:
    source_face = get_one_face(cv2.imread(source_path))
    for temp_frame_path in temp_frame_paths:
        temp_frame = cv2.imread(temp_frame_path)
        if temp_frame is None:
            diagnostics.warn(f'{NAME}: could not decode {temp_frame_path}; the frame was left untouched.')
            continue
        result = process_frame(source_face, temp_frame)
        cv2.imwrite(temp_frame_path, result)
        if update:
            update()


def process_image(source_path: str, target_path: str, output_path: str) -> None:
    source_face = get_one_face(cv2.imread(source_path))
    target_frame = cv2.imread(target_path)
    if target_frame is None:
        raise RuntimeError(f'{NAME}: could not decode {target_path}; nothing was swapped.')
    result = process_frame(source_face, target_frame)
    cv2.imwrite(output_path, result)


def process_video(source_path: str, temp_frame_paths: List[str]) -> None:
    roop.processors.frame.core.process_video(source_path, temp_frame_paths, process_frames)

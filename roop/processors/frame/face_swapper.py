from typing import Any, List, Callable
import cv2
import insightface
import os
import threading

import roop.globals
import roop.processors.frame.core
from roop.core import update_status
from roop.face_analyser import get_one_face, get_many_faces
from roop.typing import Face, Frame
from roop.utilities import conditional_download, resolve_relative_path, is_image, is_video
from roop.occlusion import check_dependencies, composite_preserving_occlusions, get_occlusion_alpha
from roop.face_contour import check_dependencies as check_face_contour_dependencies
from roop.face_contour import composite_with_face_contour, get_face_contour_alpha

FACE_SWAPPER = None
THREAD_LOCK = threading.Lock()
NAME = 'ROOP.FACE-SWAPPER'


def _enabled(variable: str) -> bool:
    return os.environ.get(variable, '').strip().lower() in ('1', 'true', 'yes', 'on')


def get_face_swapper() -> Any:
    global FACE_SWAPPER

    with THREAD_LOCK:
        if FACE_SWAPPER is None:
            model_path = '/content/roop/checkpoints/inswapper_128.onnx'
            if not os.path.isfile(model_path):
                model_path = resolve_relative_path('../../checkpoints/inswapper_128.onnx')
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


def pre_start() -> bool:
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
    return True


def post_process() -> None:
    global FACE_SWAPPER
    FACE_SWAPPER = None


def swap_face(source_face: Face, target_face: Face, temp_frame: Frame) -> Frame:
    return get_face_swapper().get(temp_frame, target_face, source_face, paste_back=True)


def process_frame(source_face: Face, temp_frame: Frame) -> Frame:
    if roop.globals.many_faces:
        target_faces = get_many_faces(temp_frame) or []
    else:
        target_face = get_one_face(temp_frame)
        target_faces = [target_face] if target_face else []
    if not target_faces:
        return temp_frame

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

    # Keep foreground occluders as a separate, final preservation pass.
    if _enabled('ROOP_OCCLUSION_MASK'):
        alpha = get_occlusion_alpha(original_frame, target_faces)
        result = composite_preserving_occlusions(original_frame, result, alpha)
    return result


def process_frames(source_path: str, temp_frame_paths: List[str], update: Callable[[], None]) -> None:
    source_face = get_one_face(cv2.imread(source_path))
    for temp_frame_path in temp_frame_paths:
        temp_frame = cv2.imread(temp_frame_path)
        result = process_frame(source_face, temp_frame)
        cv2.imwrite(temp_frame_path, result)
        if update:
            update()


def process_image(source_path: str, target_path: str, output_path: str) -> None:
    source_face = get_one_face(cv2.imread(source_path))
    target_frame = cv2.imread(target_path)
    result = process_frame(source_face, target_frame)
    cv2.imwrite(output_path, result)


def process_video(source_path: str, temp_frame_paths: List[str]) -> None:
    roop.processors.frame.core.process_video(source_path, temp_frame_paths, process_frames)

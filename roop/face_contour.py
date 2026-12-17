"""Optional target-face contour mask for restricting InSwapper paste-back blending.

This limits where swapped pixels are composited; it cannot change the face geometry
predicted by InSwapper. The mask is independent of foreground occlusion preservation.
"""
from typing import Any, List, Optional, Sequence, Tuple
import os
import threading

import cv2
import numpy as np

_FACE_LANDMARKER: Any = None
_MODEL_LOCK = threading.Lock()
# Once the model cannot be built, every frame must not retry it: that re-downloads megabytes and buries
# the real reason in tqdm output. The first failure is kept and re-raised.
_MODEL_ERROR: Optional[BaseException] = None
_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
# MediaPipe Face Mesh's face-oval contour, ordered around forehead, cheeks and chin.
_FACE_OVAL_INDICES = (
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
    397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
    172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
)


def check_dependencies() -> None:
    """Check the optional MediaPipe Tasks API before processing starts."""
    try:
        import mediapipe as mp
    except ImportError as error:
        raise RuntimeError(
            "The target-face contour mask needs MediaPipe. Install "
            "requirements-face-contour-colab.txt."
        ) from error
    if not hasattr(mp, "tasks") or not hasattr(mp.tasks, "vision"):
        raise RuntimeError(
            "The target-face contour mask needs MediaPipe Tasks API (mediapipe>=0.10.31)."
        )


def _get_landmarker() -> Any:
    global _FACE_LANDMARKER, _MODEL_ERROR
    with _MODEL_LOCK:
        if _FACE_LANDMARKER is None:
            if _MODEL_ERROR is not None:
                raise RuntimeError(
                    f"The face contour mask was already unusable: {_MODEL_ERROR}. Fix the cause and restart "
                    "the runtime; this frame is not retried on its own."
                ) from _MODEL_ERROR
            try:
                _FACE_LANDMARKER = _build_landmarker()
            except BaseException as error:  # noqa: BLE001 - stored and re-raised per frame
                _MODEL_ERROR = error
                raise
    return _FACE_LANDMARKER


def warm_up() -> None:
    """Build the landmarker before the first frame so a missing model fails the run, not the middle of it."""
    _get_landmarker()


def reset_cache() -> None:
    """Forget the cached model/failure (used by tests and after a manual fix on disk)."""
    global _FACE_LANDMARKER, _MODEL_ERROR
    with _MODEL_LOCK:
        _FACE_LANDMARKER = None
        _MODEL_ERROR = None


def _build_landmarker() -> Any:
    check_dependencies()
    import mediapipe as mp
    from roop.utilities import conditional_download, resolve_relative_path, looks_like_payload

    # <checkout>/checkpoints is the folder wise.py uses for runtime assets, so a hand-placed file works too.
    model_path = resolve_relative_path("../checkpoints/face_landmarker.task")
    if not os.path.isfile(model_path) or not looks_like_payload(model_path):
        if os.path.isfile(model_path):
            print(f"[ROOP.DOWNLOAD] {model_path} is not a MediaPipe bundle; it is kept as "
                  f"{model_path}.invalid and downloaded again.")
            os.replace(model_path, model_path + '.invalid')
        conditional_download(os.path.dirname(model_path), [_MODEL_URL])
    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=model_path),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_faces=10,
        min_face_detection_confidence=0.4,
        min_face_presence_confidence=0.4,
    )
    return mp.tasks.vision.FaceLandmarker.create_from_options(options)


def _face_box(face: Any) -> Optional[Tuple[float, float, float, float]]:
    bbox = face.get("bbox") if hasattr(face, "get") else None
    if bbox is None or len(bbox) < 4:
        return None
    x1, y1, x2, y2 = (float(value) for value in bbox[:4])
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def _box_iou(first: Tuple[float, float, float, float], second: Tuple[float, float, float, float]) -> float:
    x1 = max(first[0], second[0])
    y1 = max(first[1], second[1])
    x2 = min(first[2], second[2])
    y2 = min(first[3], second[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if intersection <= 0.0:
        return 0.0
    first_area = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    second_area = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
    return intersection / max(1.0, first_area + second_area - intersection)


def _mesh_box(landmarks: Sequence[Any], width: int, height: int) -> Tuple[float, float, float, float]:
    xs = np.asarray([point.x * width for point in landmarks], dtype=np.float32)
    ys = np.asarray([point.y * height for point in landmarks], dtype=np.float32)
    return float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())


def _feather_kernel_size(face_width: float, feather_ratio: float = 0.02) -> int:
    """Odd Gaussian kernel; feather ratio is measured against face width."""
    ratio = float(np.clip(feather_ratio, 0.0, 0.15))
    radius = int(round(max(0.0, face_width) * ratio))
    return 1 if radius == 0 else 2 * radius + 1


def get_face_contour_alpha(
    frame: np.ndarray,
    target_faces: Sequence[Any],
    feather_ratio: float = 0.02,
) -> np.ndarray:
    """Return alpha where 1 blends swapped pixels inside target face ovals.

    If any target face cannot be matched confidently to MediaPipe landmarks, return
    all-ones alpha (the unmasked swap) rather than risk erasing a valid face swap.
    """
    height, width = frame.shape[:2]
    full_alpha = np.ones((height, width), dtype=np.float32)
    if not target_faces:
        return full_alpha
    target_boxes = [_face_box(face) for face in target_faces]
    if any(box is None for box in target_boxes):
        return full_alpha

    import mediapipe as mp

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = _get_landmarker().detect(mp_image)
    meshes = result.face_landmarks or []
    if not meshes:
        return full_alpha

    mesh_boxes = [_mesh_box(mesh, width, height) for mesh in meshes]
    used_meshes = set()
    matched = []
    for target_box in target_boxes:
        best_index = max(
            (index for index in range(len(meshes)) if index not in used_meshes),
            key=lambda index: _box_iou(target_box, mesh_boxes[index]),
            default=None,
        )
        if best_index is None or _box_iou(target_box, mesh_boxes[best_index]) < 0.15:
            return full_alpha
        used_meshes.add(best_index)
        matched.append((meshes[best_index], target_box))

    mask = np.zeros((height, width), dtype=np.uint8)
    for landmarks, target_box in matched:
        points = np.asarray([
            [
                int(np.clip(round(landmarks[index].x * (width - 1)), 0, width - 1)),
                int(np.clip(round(landmarks[index].y * (height - 1)), 0, height - 1)),
            ]
            for index in _FACE_OVAL_INDICES
        ], dtype=np.int32)
        cv2.fillPoly(mask, [points], 255)

    # Feather each face boundary at a scale proportional to that face, not the frame.
    # Applying one largest kernel is stable for multiple faces while avoiding hard seams.
    max_face_width = max(box[2] - box[0] for box in target_boxes)
    kernel_size = _feather_kernel_size(max_face_width, feather_ratio)
    if kernel_size > 1:
        mask = cv2.GaussianBlur(mask, (kernel_size, kernel_size), 0)
    return np.clip(mask.astype(np.float32) / 255.0, 0.0, 1.0)


def composite_with_face_contour(
    original: np.ndarray,
    swapped: np.ndarray,
    face_alpha: np.ndarray,
) -> np.ndarray:
    """Blend swapped pixels only within face_alpha; 1 means use swapped pixels."""
    if original.shape != swapped.shape:
        raise ValueError("Original and swapped frames must have the same shape")
    if face_alpha.shape != original.shape[:2]:
        raise ValueError("Face contour alpha must match the frame height and width")
    if face_alpha.dtype == np.uint8:
        face_alpha = face_alpha.astype(np.float32) / 255.0
    else:
        face_alpha = np.asarray(face_alpha, dtype=np.float32)
    face_alpha = np.clip(face_alpha, 0.0, 1.0)[..., None]
    blended = original.astype(np.float32) * (1.0 - face_alpha) + swapped.astype(np.float32) * face_alpha
    return np.clip(np.rint(blended), 0, 255).astype(np.uint8)

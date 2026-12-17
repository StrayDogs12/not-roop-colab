"""Optional masks that keep detected foreground hands and objects above swapped faces.

This module is intentionally lazy: the optional vision models are imported and loaded
only when ROOP_OCCLUSION_MASK=1 is set. It uses the MediaPipe Tasks HandLandmarker API
for hand polygons and torchvision Mask R-CNN for non-person COCO objects.
"""
from typing import Any, List, Optional, Sequence, Tuple
import os
import threading

import cv2
import numpy as np

_HANDS: Any = None
_OBJECT_SEGMENTER: Any = None
_TORCH_DEVICE: Any = None
_MODEL_LOCK = threading.Lock()
# A failure is remembered instead of retried per frame, otherwise every frame re-downloads the
# MediaPipe bundles and the real reason disappears in progress bars.
_MODEL_ERROR: Optional[BaseException] = None


def check_dependencies() -> None:
    """Fail early with a useful error when optional mask dependencies are missing."""
    try:
        import mediapipe as mp
        import torch  # noqa: F401
        import torchvision  # noqa: F401
    except ImportError as error:
        raise RuntimeError(
            "Occlusion masks need MediaPipe, PyTorch and torchvision. "
            "Install the optional dependencies in requirements-occlusion-colab.txt."
        ) from error
    if not hasattr(mp, "tasks") or not hasattr(mp.tasks, "vision"):
        raise RuntimeError(
            "Occlusion masks require the MediaPipe Tasks API (mediapipe>=0.10.31). "
            "The legacy mp.solutions API is not available in current MediaPipe releases."
        )


def _load_models() -> Tuple[Any, Any, Any]:
    global _HANDS, _OBJECT_SEGMENTER, _TORCH_DEVICE, _MODEL_ERROR
    with _MODEL_LOCK:
        if _HANDS is None or _OBJECT_SEGMENTER is None:
            if _MODEL_ERROR is not None:
                raise RuntimeError(
                    f"The occlusion mask was already unusable: {_MODEL_ERROR}. Fix the cause and restart "
                    "the runtime; it is not retried for every frame."
                ) from _MODEL_ERROR
            try:
                _build_models()
            except BaseException as error:  # noqa: BLE001 - remembered and re-raised
                _MODEL_ERROR = error
                raise
    return _HANDS, _OBJECT_SEGMENTER, _TORCH_DEVICE


def warm_up() -> None:
    """Load the optional models before processing so a missing asset fails the run, not frame 400."""
    _load_models()


def reset_cache() -> None:
    global _HANDS, _OBJECT_SEGMENTER, _TORCH_DEVICE, _MODEL_ERROR
    with _MODEL_LOCK:
        _HANDS = None
        _OBJECT_SEGMENTER = None
        _TORCH_DEVICE = None
        _MODEL_ERROR = None


def _build_models() -> None:
    """Build the optional MediaPipe/torchvision models (globals are cached by _load_models)."""
    global _HANDS, _OBJECT_SEGMENTER, _TORCH_DEVICE
    check_dependencies()
    import mediapipe as mp
    import torch
    from roop.utilities import conditional_download, looks_like_payload, resolve_relative_path
    from torchvision.models.detection import (
        MaskRCNN_ResNet50_FPN_Weights,
        maskrcnn_resnet50_fpn,
    )
    from roop.globals import execution_providers

    _TORCH_DEVICE = torch.device(
        "cuda" if "CUDAExecutionProvider" in execution_providers and torch.cuda.is_available() else "cpu"
    )
    hand_model_path = resolve_relative_path('../checkpoints/hand_landmarker.task')
    if not os.path.isfile(hand_model_path) or not looks_like_payload(hand_model_path):
        if os.path.isfile(hand_model_path):
            print(f"[ROOP.DOWNLOAD] {hand_model_path} is not a MediaPipe bundle; it is kept as "
                  f"{hand_model_path}.invalid and downloaded again.")
            os.replace(hand_model_path, hand_model_path + '.invalid')
        conditional_download(os.path.dirname(hand_model_path), [
            'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task'
        ])
    hand_options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=hand_model_path),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_hands=4,
        min_hand_detection_confidence=0.35,
        min_hand_presence_confidence=0.35,
    )
    _HANDS = mp.tasks.vision.HandLandmarker.create_from_options(hand_options)
    weights = MaskRCNN_ResNet50_FPN_Weights.DEFAULT
    _OBJECT_SEGMENTER = maskrcnn_resnet50_fpn(
        weights=weights,
        box_score_thresh=0.35,
    ).eval().to(_TORCH_DEVICE)


def _face_boxes(target_faces: Sequence[Any]) -> List[Tuple[float, float, float, float]]:
    boxes = []
    for face in target_faces:
        bbox = face.get("bbox") if hasattr(face, "get") else None
        if bbox is not None and len(bbox) >= 4:
            boxes.append(tuple(float(value) for value in bbox[:4]))
    return boxes


def _overlaps_target(box: Tuple[float, float, float, float], targets: Sequence[Tuple[float, float, float, float]]) -> bool:
    x1, y1, x2, y2 = box
    area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if area <= 0:
        return False
    for tx1, ty1, tx2, ty2 in targets:
        iw = max(0.0, min(x2, tx2) - max(x1, tx1))
        ih = max(0.0, min(y2, ty2) - max(y1, ty1))
        intersection = iw * ih
        target_area = max(0.0, tx2 - tx1) * max(0.0, ty2 - ty1)
        if intersection > 0 and intersection / max(1.0, min(area, target_area)) >= 0.02:
            return True
    return False


def _hand_mask(frame: np.ndarray, hands: Any, targets: Sequence[Tuple[float, float, float, float]]) -> np.ndarray:
    height, width = frame.shape[:2]
    output = np.zeros((height, width), dtype=np.uint8)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    import mediapipe as mp

    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = hands.detect(mp_image)
    for landmarks in result.hand_landmarks or []:
        points = np.array([
            [int(np.clip(point.x * width, 0, width - 1)), int(np.clip(point.y * height, 0, height - 1))]
            for point in landmarks
        ], dtype=np.int32)
        if len(points) < 3:
            continue
        hull = cv2.convexHull(points)
        x, y, w, h = cv2.boundingRect(hull)
        if _overlaps_target((x, y, x + w, y + h), targets):
            cv2.fillConvexPoly(output, hull, 255)
    return output


def _object_mask(frame: np.ndarray, model: Any, device: Any, targets: Sequence[Tuple[float, float, float, float]]) -> np.ndarray:
    import torch

    height, width = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255.0).to(device)
    with torch.inference_mode():
        prediction = model([tensor])[0]
    output = np.zeros((height, width), dtype=np.uint8)
    scores = prediction["scores"].detach().cpu().numpy()
    labels = prediction["labels"].detach().cpu().numpy()
    boxes = prediction["boxes"].detach().cpu().numpy()
    masks = prediction["masks"].detach().cpu().numpy()
    for score, label, box, mask in zip(scores, labels, boxes, masks):
        # COCO class 1 is "person". Its mask includes the face, so use hand landmarks
        # instead and do not preserve the entire person silhouette.
        if score < 0.35 or int(label) == 1:
            continue
        candidate = tuple(float(value) for value in box[:4])
        if _overlaps_target(candidate, targets):
            output[mask[0] >= 0.5] = 255
    return output


def get_occlusion_alpha(frame: np.ndarray, target_faces: Sequence[Any]) -> np.ndarray:
    """Return a feathered HxW float mask: 1 means preserve the original foreground."""
    height, width = frame.shape[:2]
    alpha = np.zeros((height, width), dtype=np.float32)
    targets = _face_boxes(target_faces)
    if not targets:
        return alpha
    hands, object_model, device = _load_models()
    with _MODEL_LOCK:
        hand_mask = _hand_mask(frame, hands, targets)
        object_mask = _object_mask(frame, object_model, device, targets)
    combined = cv2.bitwise_or(hand_mask, object_mask)
    if not np.any(combined):
        return alpha
    combined = cv2.dilate(combined, np.ones((7, 7), dtype=np.uint8), iterations=1)
    combined = cv2.GaussianBlur(combined, (11, 11), 0)
    return np.clip(combined.astype(np.float32) / 255.0, 0.0, 1.0)


def composite_preserving_occlusions(original: np.ndarray, swapped: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Composite a swap while retaining the detected foreground pixels."""
    if original.shape != swapped.shape:
        raise ValueError("Original and swapped frames must have the same shape")
    if alpha.shape != original.shape[:2]:
        raise ValueError("Occlusion alpha must match the frame height and width")
    if alpha.dtype == np.uint8:
        alpha = alpha.astype(np.float32) / 255.0
    else:
        alpha = np.asarray(alpha, dtype=np.float32)
    alpha = np.clip(alpha, 0.0, 1.0)[..., None]
    result = original.astype(np.float32) * alpha + swapped.astype(np.float32) * (1.0 - alpha)
    return np.clip(np.rint(result), 0, 255).astype(np.uint8)

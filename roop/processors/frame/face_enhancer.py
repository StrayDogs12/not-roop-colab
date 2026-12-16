from typing import Any, List, Callable
import os
import threading

import cv2
import numpy as np

import roop.globals
import roop.processors.frame.core
from roop.core import update_status
from roop.face_analyser import get_many_faces
from roop.typing import Frame, Face
from roop.utilities import conditional_download, is_image, is_video

FACE_ENHANCER = None
FACE_ENHANCER_MODEL = None
THREAD_SEMAPHORE = threading.Semaphore()
THREAD_LOCK = threading.Lock()
NAME = 'ROOP.FACE-ENHANCER'
CODEFORMER_DEVICE = None


def _selected_model() -> str:
    return os.environ.get('ROOP_FACE_ENHANCER', 'gfpgan').strip().lower()


def _model_path(filename: str) -> str:
    directory = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../models'))
    os.makedirs(directory, exist_ok=True)
    return os.path.join(directory, filename)


def _device_for_torch(torch: Any) -> Any:
    if 'CUDAExecutionProvider' in roop.globals.execution_providers and torch.cuda.is_available():
        return torch.device('cuda')
    if 'CoreMLExecutionProvider' in roop.globals.execution_providers and hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def _load_gfpgan() -> Any:
    try:
        from gfpgan.utils import GFPGANer
    except ImportError as error:
        raise RuntimeError(
            'GFPGAN is selected but its package is unavailable. Install the repository requirements '
            'or select CodeFormer/GPEN if their dependencies are configured.'
        ) from error
    model_path = _model_path('GFPGANv1.4.pth')
    if not os.path.isfile(model_path):
        conditional_download(os.path.dirname(model_path), [
            'https://github.com/TencentARC/GFPGAN/releases/download/v1.3.4/GFPGANv1.4.pth'
        ])
    return GFPGANer(model_path=model_path, upscale=1, device=get_device())


def _load_codeformer() -> Any:
    global CODEFORMER_DEVICE
    try:
        import torch
        from basicsr.archs.codeformer_arch import CodeFormer
    except ImportError as error:
        raise RuntimeError(
            'CodeFormer is optional. Install the official sczhou/CodeFormer project and its requirements; '
            'use is restricted to non-commercial purposes by its upstream license.'
        ) from error

    model_path = _model_path('codeformer.pth')
    if not os.path.isfile(model_path):
        conditional_download(os.path.dirname(model_path), [
            'https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/codeformer.pth'
        ])
    CODEFORMER_DEVICE = _device_for_torch(torch)
    model = CodeFormer(
        dim_embd=512,
        codebook_size=1024,
        n_head=8,
        n_layers=9,
        connect_list=['32', '64', '128', '256'],
    ).to(CODEFORMER_DEVICE)
    checkpoint = torch.load(model_path, map_location='cpu')
    state = checkpoint.get('params_ema', checkpoint.get('params', checkpoint))
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def _load_gpen() -> Any:
    try:
        from modelscope.pipelines import pipeline
        from modelscope.utils.constant import Tasks
    except ImportError as error:
        raise RuntimeError(
            'GPEN-BFR-2048 requires ModelScope. On Colab Python 3.13, install the minimal ModelScope package; if CV pipeline dependencies are missing, use Python 3.12 or select GFPGAN.'
        ) from error
    # ModelScope is the upstream-authorized source for the 2048 checkpoint.
    return pipeline(
        task=Tasks.image_portrait_enhancement,
        model='iic/cv_gpen_image-portrait-enhancement-hires',
    )


def get_face_enhancer() -> Any:
    global FACE_ENHANCER, FACE_ENHANCER_MODEL
    selected = _selected_model()
    if selected not in ('gfpgan', 'codeformer', 'gpen'):
        raise RuntimeError('ROOP_FACE_ENHANCER must be one of: gfpgan, codeformer, gpen.')
    with THREAD_LOCK:
        if FACE_ENHANCER is None or FACE_ENHANCER_MODEL != selected:
            if selected == 'gfpgan':
                FACE_ENHANCER = _load_gfpgan()
            elif selected == 'codeformer':
                FACE_ENHANCER = _load_codeformer()
            else:
                FACE_ENHANCER = _load_gpen()
            FACE_ENHANCER_MODEL = selected
    return FACE_ENHANCER


def get_device() -> str:
    if 'CUDAExecutionProvider' in roop.globals.execution_providers:
        return 'cuda'
    if 'CoreMLExecutionProvider' in roop.globals.execution_providers:
        return 'mps'
    return 'cpu'


def clear_face_enhancer() -> None:
    global FACE_ENHANCER, FACE_ENHANCER_MODEL, CODEFORMER_DEVICE
    with THREAD_LOCK:
        FACE_ENHANCER = None
        FACE_ENHANCER_MODEL = None
        CODEFORMER_DEVICE = None


def pre_check() -> bool:
    selected = _selected_model()
    if selected not in ('gfpgan', 'codeformer', 'gpen'):
        update_status('ROOP_FACE_ENHANCER must be gfpgan, codeformer, or gpen.', NAME)
        return False
    if selected == 'codeformer':
        try:
            from basicsr.archs.codeformer_arch import CodeFormer  # noqa: F401
        except ImportError:
            update_status('Install the official CodeFormer code first. Its upstream license permits non-commercial use only.', NAME)
            return False
        update_status('CodeFormer is selected. Its upstream license limits use to non-commercial purposes.', NAME)
    elif selected == 'gpen':
        try:
            import modelscope  # noqa: F401
        except ImportError:
            update_status('Install ModelScope before selecting GPEN. On Python 3.13, if CV pipeline dependencies are missing, use Python 3.12 or select GFPGAN.', NAME)
            return False
    return True


def pre_start() -> bool:
    if not is_image(roop.globals.target_path) and not is_video(roop.globals.target_path):
        update_status('Select an image or video for target path.', NAME)
        return False
    return True


def post_process() -> None:
    clear_face_enhancer()


def _enhance_codeformer(temp_face: np.ndarray, enhancer: Any) -> np.ndarray:
    import torch

    fidelity = float(os.environ.get('ROOP_CODEFORMER_FIDELITY', '0.7'))
    if not 0.0 <= fidelity <= 1.0:
        raise ValueError('ROOP_CODEFORMER_FIDELITY must be between 0 and 1.')
    height, width = temp_face.shape[:2]
    side = max(height, width)
    canvas = np.zeros((side, side, 3), dtype=np.uint8)
    top = (side - height) // 2
    left = (side - width) // 2
    canvas[top:top + height, left:left + width] = temp_face
    model_input = cv2.resize(canvas, (512, 512), interpolation=cv2.INTER_AREA if side > 512 else cv2.INTER_CUBIC)
    rgb = cv2.cvtColor(model_input, cv2.COLOR_BGR2RGB).astype(np.float32) / 127.5 - 1.0
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(CODEFORMER_DEVICE)
    with torch.inference_mode():
        output = enhancer(tensor, w=fidelity, adain=True)[0]
    output = output[0].detach().float().clamp(-1, 1).permute(1, 2, 0).cpu().numpy()
    restored = np.rint((output + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
    restored = cv2.cvtColor(restored, cv2.COLOR_RGB2BGR)
    restored = cv2.resize(restored, (side, side), interpolation=cv2.INTER_CUBIC)
    return restored[top:top + height, left:left + width]


def _enhance_gpen(temp_face: np.ndarray, enhancer: Any) -> np.ndarray:
    from modelscope.outputs import OutputKeys

    result = enhancer(temp_face)
    restored = result.get(OutputKeys.OUTPUT_IMG, result.get('output_img')) if isinstance(result, dict) else result
    if restored is None:
        raise RuntimeError('GPEN pipeline returned no output image.')
    if not isinstance(restored, np.ndarray):
        restored = np.asarray(restored)
    if restored.ndim == 3 and restored.shape[2] == 3:
        return cv2.resize(restored, (temp_face.shape[1], temp_face.shape[0]), interpolation=cv2.INTER_AREA if restored.shape[0] > temp_face.shape[0] else cv2.INTER_CUBIC)
    raise RuntimeError('GPEN pipeline returned an unsupported image format.')


def enhance_face(target_face: Face, temp_frame: Frame) -> Frame:
    start_x, start_y, end_x, end_y = map(int, target_face['bbox'])
    padding_x = int((end_x - start_x) * 0.5)
    padding_y = int((end_y - start_y) * 0.5)
    start_x = max(0, start_x - padding_x)
    start_y = max(0, start_y - padding_y)
    end_x = min(temp_frame.shape[1], end_x + padding_x)
    end_y = min(temp_frame.shape[0], end_y + padding_y)
    temp_face = temp_frame[start_y:end_y, start_x:end_x]
    if temp_face.size:
        with THREAD_SEMAPHORE:
            enhancer = get_face_enhancer()
            selected = _selected_model()
            if selected == 'gfpgan':
                _, _, restored = enhancer.enhance(temp_face, paste_back=True)
            elif selected == 'codeformer':
                restored = _enhance_codeformer(temp_face, enhancer)
            else:
                restored = _enhance_gpen(temp_face, enhancer)
        if restored.shape[:2] != temp_face.shape[:2]:
            restored = cv2.resize(restored, (temp_face.shape[1], temp_face.shape[0]), interpolation=cv2.INTER_AREA if restored.shape[0] > temp_face.shape[0] else cv2.INTER_CUBIC)
        temp_frame[start_y:end_y, start_x:end_x] = restored
    return temp_frame


def process_frame(source_face: Face, reference_face: Face, temp_frame: Frame) -> Frame:
    many_faces = get_many_faces(temp_frame)
    if many_faces:
        for target_face in many_faces:
            temp_frame = enhance_face(target_face, temp_frame)
    return temp_frame


def process_frames(source_path: str, temp_frame_paths: List[str], update: Callable[[], None]) -> None:
    for temp_frame_path in temp_frame_paths:
        temp_frame = cv2.imread(temp_frame_path)
        result = process_frame(None, None, temp_frame)
        cv2.imwrite(temp_frame_path, result)
        if update:
            update()


def process_image(source_path: str, target_path: str, output_path: str) -> None:
    target_frame = cv2.imread(target_path)
    result = process_frame(None, None, target_frame)
    cv2.imwrite(output_path, result)


def process_video(source_path: str, temp_frame_paths: List[str]) -> None:
    roop.processors.frame.core.process_video(None, temp_frame_paths, process_frames)

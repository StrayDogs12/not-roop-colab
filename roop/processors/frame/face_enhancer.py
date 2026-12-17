from typing import Any, List, Callable
import os
import sys
import threading
import zipfile

import cv2
import numpy as np

import roop.globals
import roop.processors.frame.core
from roop import arch_registry, diagnostics
from roop.core import update_status
from roop.face_analyser import get_many_faces
from roop.typing import Frame, Face
from roop.codeformer_loader import find_codeformer_root, load_codeformer_class
from roop.utilities import ensure_weight, find_model, get_model_directory, is_image, is_video

FACE_ENHANCER = None
FACE_ENHANCER_MODEL = None
THREAD_SEMAPHORE = threading.Semaphore()
THREAD_LOCK = threading.Lock()
NAME = 'ROOP.FACE-ENHANCER'
CODEFORMER_DEVICE = None
# Non-tensor helpers a CodeFormer release file references; only these get allowlisted before the
# weights_only=False fallback is considered.
CODEFORMER_SAFE_GLOBALS = (
    # numpy 2 moved the internals behind numpy._core; both spellings are tried and unused ones skipped.
    ('numpy._core.multiarray', '_reconstruct'),
    ('numpy.core.multiarray', '_reconstruct'),
    ('numpy._core.numeric', '_frombuffer'),
    ('numpy.core.numeric', '_frombuffer'),
    ('numpy', 'ndarray'),
    ('argparse', 'Namespace'),
    ('codecs', 'encode'),
)


def _selected_model() -> str:
    return os.environ.get('ROOP_FACE_ENHANCER', 'gfpgan').strip().lower()


def _model_path(filename: str) -> str:
    """Path for a weight, preferring a copy that already exists (wise.py downloads into <checkout>/models)."""
    return find_model(filename) or os.path.join(get_model_directory(), filename)


def _ensure_weight(filename: str, url: str) -> str:
    """Return the local weight path, downloading it when missing, and prove it landed."""
    try:
        return ensure_weight(filename, url)
    except Exception as error:  # noqa: BLE001 - re-raised with the enhancer context
        raise RuntimeError(f'{filename} is not usable in {get_model_directory()}: {error}') from error


def _codeformer_root() -> str:
    return find_codeformer_root() or os.environ.get('ROOP_CODEFORMER_ROOT', '').strip()


def _add_codeformer_to_path() -> None:
    """Make the cloned CodeFormer repository importable.

    The pip BasicSR build does not ship codeformer_arch, so the architecture only resolves when the
    official CodeFormer checkout is on sys.path (the Colab notebook clones it to /content/CodeFormer
    and exports PYTHONPATH). The insert happens here too, so a PYTHONPATH set after the process
    started is still honoured.
    """
    root = _codeformer_root()
    if root and root not in sys.path:
        sys.path.insert(0, root)


def _device_for_torch(torch: Any) -> Any:
    if 'CUDAExecutionProvider' in roop.globals.execution_providers and torch.cuda.is_available():
        return torch.device('cuda')
    if 'CoreMLExecutionProvider' in roop.globals.execution_providers and hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def _load_gfpgan() -> Any:
    """Import gfpgan and build the enhancer, clearing BasicSR registry clashes on the way.

    Importing `gfpgan.utils` executes `gfpgan/archs/__init__.py`, which auto-imports every `*_arch.py`
    in that folder, and the same happens inside `basicsr.archs`. Both trees contain an `arcface_arch`
    that registers the plain name `ResNetArcFace`, so when the CodeFormer checkout shadows the installed
    BasicSR (its `basicsr` does carry arcface_arch, the fork pip-installed by wise.py does not) the second
    registration raises an AssertionError and GFPGAN cannot be imported at all. That is a bookkeeping
    clash between two copies of the same network, not a missing dependency, so it is repaired and logged
    instead of aborting the run: first make the installed package win again, then, if two copies still
    share one registry, let the newer registration overwrite the older one.
    """
    root = _codeformer_root()
    for action in arch_registry.unshadow_checkout([root] if root else []):
        update_status(f'GFPGAN import prepared: {action}', NAME)
        diagnostics.warn(f'{NAME}: {action}')
    attempts = arch_registry.MAX_RECOVERY_ATTEMPTS
    last_error: BaseException = RuntimeError('gfpgan.utils was never imported.')
    gfpganer: Any = None
    for attempt in range(1, attempts + 1):
        try:
            from gfpgan.utils import GFPGANer
        except ImportError as error:
            if arch_registry.collision(error) is None:
                raise RuntimeError(
                    f'GFPGAN is selected but importing gfpgan.utils failed: {error!r}. Install the repository '
                    'requirements or select CodeFormer/GPEN if their dependencies are configured.'
                ) from error
            last_error = error
        except Exception as error:  # noqa: BLE001 - AssertionError from the basicsr registry is usual
            if arch_registry.collision(error) is None:
                raise
            last_error = error
        else:
            gfpganer = GFPGANer
            break
        notes: List[str] = []
        actions = arch_registry.recover(last_error, roots=[root] if root else [], report=notes.append)
        details = arch_registry.collision(last_error) or ('?', '?')
        update_status(f"gfpgan could not be imported (attempt {attempt}/{attempts}): an architecture named "
                      f"'{details[0]}' was registered twice in the '{details[1]}' registry. "
                      + ('; '.join(actions) if actions else 'nothing could be undone'), NAME)
        for note in notes:
            diagnostics.warn(f'{NAME}: {note}')
    else:
        raise RuntimeError(
            f'gfpgan still cannot be imported after {attempts} attempts to clear the registry clash: '
            f'{last_error!r}. Restart the runtime (Runtime > Restart session) so the CodeFormer folder is no '
            'longer on PYTHONPATH, keep one enhancer selected per run, or select CodeFormer instead.'
        ) from last_error
    model_path = _ensure_weight('GFPGANv1.4.pth',
                                'https://github.com/TencentARC/GFPGAN/releases/download/v1.3.4/GFPGANv1.4.pth')
    update_status(f'GFPGAN weights {model_path} ({os.path.getsize(model_path)} bytes)', NAME)
    return gfpganer(model_path=model_path, upscale=1, device=get_device())


def _load_codeformer() -> Any:
    global CODEFORMER_DEVICE
    try:
        import torch
    except ImportError as error:
        raise RuntimeError(
            f'CodeFormer is selected but PyTorch is not importable: {error!r}. Rerun the setup cell '
            '(wise.py installs the torch/torchvision stack).'
        ) from error

    CodeFormer, source = load_codeformer_class()
    update_status(f'CodeFormer architecture loaded ({source})', NAME)
    model_path = _ensure_weight('codeformer.pth',
                                'https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/codeformer.pth')
    update_status(f'CodeFormer weights {model_path} ({os.path.getsize(model_path)} bytes)', NAME)
    CODEFORMER_DEVICE = _device_for_torch(torch)
    model = CodeFormer(
        dim_embd=512,
        codebook_size=1024,
        n_head=8,
        n_layers=9,
        connect_list=['32', '64', '128', '256'],
    ).to(CODEFORMER_DEVICE)
    checkpoint = _read_checkpoint(torch, model_path)
    state = _select_state_dict(checkpoint, model_path)
    try:
        model.load_state_dict(state, strict=True)
    except Exception as error:  # noqa: BLE001 - a key mismatch means the wrong weight file
        raise RuntimeError(
            f'The CodeFormer weights in {model_path} do not match the architecture from {source}: {error}. '
            'Expected the v0.1.0 codeformer.pth (params_ema, 359 MB). Delete the file to redownload it, '
            'or point ROOP_MODEL_DIR at the folder holding the official checkpoint.'
        ) from error
    model.eval()
    return model


def _short_sha256(path: str) -> str:
    """Fingerprint a weight so a pickle fallback can be attributed to a known file."""
    import hashlib
    digest = hashlib.sha256()
    try:
        with open(path, 'rb') as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b''):
                digest.update(block)
    except OSError:
        return 'unreadable'
    return digest.hexdigest()[:16]


def _add_codeformer_safe_globals(torch: Any) -> List[str]:
    """Allowlist the non-tensor globals a CodeFormer checkpoint carries, for a strict load.

    The official release ships plain metadata (for example the key 'label_txt') next to the weights,
    which torch>=2.6 rejects under weights_only=True. Allowing a handful of numpy/argparse helpers is
    still far narrower than disabling the restriction.
    """
    import importlib

    serialization = getattr(torch, 'serialization', None)
    adder = getattr(serialization, 'add_safe_globals', None)
    if adder is None:
        return []
    added: List[str] = []
    for module_name, attribute in CODEFORMER_SAFE_GLOBALS:
        try:
            value = getattr(importlib.import_module(module_name), attribute)
        except Exception:  # noqa: BLE001 - the package simply is not installed
            continue
        try:
            adder([value])
        except Exception:  # noqa: BLE001 - older torch signature or a frozen allowlist
            continue
        added.append(f'{module_name}.{attribute}')
    return added


def _read_checkpoint(torch: Any, model_path: str) -> Any:
    """Read a CodeFormer checkpoint on any torch version, without hiding a failed load.

    torch 2.6+ defaults to weights_only=True and refuses the metadata entries in codeformer.pth
    (UnpicklingError, e.g. "Weights key 'label_txt' not allowed."). The attempts go from the strictest
    to the widest, and each refusal is logged: strict load, strict load with the CodeFormer globals
    allowlisted, then a full pickle load that only runs when ROOP_ALLOW_UNSAFE_LOAD is not 0 and prints
    the file fingerprint, because a pickle can execute code.
    """
    strict_error: Any = None
    for attempt in range(3):
        try:
            if attempt < 2:
                if attempt == 1:
                    added = _add_codeformer_safe_globals(torch)
                    update_status('Retrying the CodeFormer checkpoint with allowlisted globals: '
                                  f"{', '.join(added) if added else 'nothing could be allowlisted'}", NAME)
                loaded = torch.load(model_path, map_location='cpu', weights_only=True)
            else:
                if os.environ.get('ROOP_ALLOW_UNSAFE_LOAD', '1').strip() == '0':
                    raise RuntimeError(
                        'ROOP_ALLOW_UNSAFE_LOAD=0 forbids reading a checkpoint that weights_only=True '
                        'rejects. Unset it, or re-save the state dict with torch.save of the tensor dict only.')
                update_status(f'Falling back to torch.load(weights_only=False) for {model_path} '
                              f'(sha256 {_short_sha256(model_path)[:16]}). Pickles can run code, so this is '
                              'only safe for the official release from the pinned URL.', NAME)
                loaded = torch.load(model_path, map_location='cpu', weights_only=False)
            return loaded
        except TypeError:  # torch without the weights_only keyword
            return torch.load(model_path, map_location='cpu')
        except Exception as error:  # noqa: BLE001 - classified below
            if isinstance(error, (EOFError, zipfile.BadZipFile)):
                raise RuntimeError(
                    f'{model_path} is a truncated download (torch.load hit {error!r}). Delete it and rerun the '
                    'cell, or copy the official codeformer.pth into that folder.'
                ) from error
            if attempt == 0:
                strict_error = error
                update_status(f'weights_only=True refused {os.path.basename(model_path)}: {error}', NAME)
                continue
            if attempt == 1:
                update_status(f'Allowlisted strict load still refused {os.path.basename(model_path)}: {error}',
                              NAME)
                continue
            raise RuntimeError(
                f'{model_path} could not be read by torch.load (weights_only=True said {strict_error!r}; '
                f'weights_only=False said {error!r}). Delete the file to redownload the official '
                'codeformer.pth, or place a v0.1.0 checkpoint in that folder.'
            ) from error
    raise RuntimeError(f'{model_path} could not be loaded.')  # pragma: no cover - loop always returns/raises


def _select_state_dict(checkpoint: Any, model_path: str) -> Any:
    """Pick the tensor dictionary out of a CodeFormer release file, ignoring metadata entries."""
    if not isinstance(checkpoint, dict):
        return checkpoint
    metadata = sorted(str(key) for key, value in checkpoint.items() if not isinstance(value, dict))
    if metadata:
        update_status(f'CodeFormer checkpoint entries that are not state dicts: {metadata}', NAME)
    for key in ('params_ema', 'params'):
        state = checkpoint.get(key)
        if isinstance(state, dict) and state:
            return state
    tensors = {key: value for key, value in checkpoint.items()
               if hasattr(value, 'detach') or hasattr(value, 'shape')}
    if tensors:
        update_status('The checkpoint has no params_ema/params wrapper; using its tensor entries directly.',
                      NAME)
        return tensors
    raise RuntimeError(
        f'{model_path} holds no CodeFormer weights (top-level keys: {sorted(str(key) for key in checkpoint)[:12]}). '
        "Expected 'params_ema' or 'params' from the official v0.1.0 release; delete the file to redownload it.")


def _load_gpen() -> Any:
    root = _codeformer_root()
    for action in arch_registry.unshadow_checkout([root] if root else []):
        update_status(f'GPEN import prepared: {action}', NAME)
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


BUILDERS = {
    'gfpgan': '_load_gfpgan',
    'codeformer': '_load_codeformer',
    'gpen': '_load_gpen',
}

# Order tried when the selected enhancer cannot start. CodeFormer is only ever used as a fallback when
# its non-commercial licence was accepted, GFPGAN and GPEN need no such confirmation from roop.
FALLBACK_ORDER = {
    'gfpgan': ('codeformer', 'gpen'),
    'codeformer': ('gfpgan', 'gpen'),
    'gpen': ('gfpgan', 'codeformer'),
}
CONSENT_ENV = 'ROOP_CODEFORMER_CONSENT'
TRUTHY = ('1', 'true', 'yes', 'on')


def _flag(name: str, default: bool = True) -> bool:
    value = os.environ.get(name, '').strip().lower()
    if not value:
        return default
    return value in TRUTHY


def _fallback_candidates(selected: str) -> List[str]:
    """Other enhancers worth trying, honouring ROOP_ENHANCER_FALLBACK=0 for a strict run."""
    if not _flag('ROOP_ENHANCER_FALLBACK', True):
        return []
    return [name for name in FALLBACK_ORDER.get(selected, ('gfpgan',)) if name in BUILDERS]


def _fallback_allowed(name: str) -> bool:
    if name != 'codeformer':
        return True
    return os.environ.get(CONSENT_ENV, '').strip().lower() in TRUTHY


def get_face_enhancer() -> Any:
    """Build (and cache) the enhancer, falling back loudly when the selected one cannot start.

    A frame processor that refuses to start stops the whole run, which is the honest thing to do, but a
    clash inside a shared registry is repairable and an unavailable package is a legitimate user choice.
    So: try the selection, then the alternatives, and never pretend the requested model was used - the
    active model is reported, and `enhance_face` routes on it.
    """
    global FACE_ENHANCER, FACE_ENHANCER_MODEL, CODEFORMER_DEVICE, ENHANCER_NOTE
    selected = _selected_model()
    if selected not in BUILDERS:
        raise RuntimeError('ROOP_FACE_ENHANCER must be one of: ' + ', '.join(sorted(BUILDERS)) + '.')
    with THREAD_LOCK:
        if FACE_ENHANCER is not None and FACE_ENHANCER_MODEL == selected:
            return FACE_ENHANCER
        failures: List[str] = []
        for name in [selected] + _fallback_candidates(selected):
            if name != selected and not _fallback_allowed(name):
                update_status(f'Skipping the {name} fallback: its weights are licensed for non-commercial '
                              f'use only, and {CONSENT_ENV} is not set.', NAME)
                failures.append(f'{name}: skipped, because its non-commercial licence was not confirmed '
                                f'({CONSENT_ENV}=1)')
                continue
            try:
                enhancer = globals()[BUILDERS[name]]()
            except Exception as error:  # noqa: BLE001 - every attempt is reported before giving up
                failures.append(f'{name}: {error}')
                update_status(f'Could not load the {name} enhancer: {error}', NAME)
                diagnostics.warn(f'{NAME}: {name} load failed: {error}')
                # Drop the half-built model before the next attempt. clear_face_enhancer() cannot be
                # called here: it also wants THREAD_LOCK, which this function already holds.
                FACE_ENHANCER = None
                FACE_ENHANCER_MODEL = None
                CODEFORMER_DEVICE = None
                ENHANCER_NOTE = ''
                continue
            if name != selected:
                ENHANCER_NOTE = (f'{selected} could not be loaded, so faces were enhanced with {name} '
                                 'instead. The result is not what you selected - read the reason above '
                                 'before publishing it.')
                diagnostics.warn(f'{NAME}: {ENHANCER_NOTE}')
            update_status(f'Face enhancer ready: {name}', NAME)
            FACE_ENHANCER, FACE_ENHANCER_MODEL = enhancer, name
            return FACE_ENHANCER
        raise RuntimeError('No face enhancer could be loaded. ' + ' | '.join(failures))


def get_active_model() -> str:
    """The enhancer really in memory, which differs from the selection after a fallback."""
    return FACE_ENHANCER_MODEL or _selected_model()


def get_device() -> str:
    if 'CUDAExecutionProvider' in roop.globals.execution_providers:
        return 'cuda'
    if 'CoreMLExecutionProvider' in roop.globals.execution_providers:
        return 'mps'
    return 'cpu'


def clear_face_enhancer() -> None:
    global FACE_ENHANCER, FACE_ENHANCER_MODEL, CODEFORMER_DEVICE, ENHANCER_NOTE
    with THREAD_LOCK:
        FACE_ENHANCER = None
        FACE_ENHANCER_MODEL = None
        CODEFORMER_DEVICE = None
        ENHANCER_NOTE = ''


def pre_check() -> bool:
    selected = _selected_model()
    if selected not in ('gfpgan', 'codeformer', 'gpen'):
        update_status('ROOP_FACE_ENHANCER must be gfpgan, codeformer, or gpen.', NAME)
        return False
    if selected == 'codeformer':
        try:
            _, source = load_codeformer_class()
        except Exception as error:  # noqa: BLE001 - surfaced below and by core.start()
            update_status(str(error), NAME)
            diagnostics.warn(f'{NAME}: CodeFormer import failed: {error!r}')
            return False
        update_status(f'CodeFormer is ready via {source}. Its upstream license limits use to '
                      'non-commercial purposes.', NAME)
    elif selected == 'gpen':
        try:
            import modelscope  # noqa: F401
        except ImportError as error:
            update_status(f'Install ModelScope before selecting GPEN ({error!r}). On Python 3.13, if CV '
                          'pipeline dependencies are missing, use Python 3.12 or select GFPGAN.', NAME)
            diagnostics.warn(f'{NAME}: ModelScope import failed: {error!r}')
            return False
    return True


def pre_start() -> bool:
    if not is_image(roop.globals.target_path) and not is_video(roop.globals.target_path):
        update_status('Select an image or video for target path.', NAME)
        return False
    # Build the enhancer now. Loading it lazily per frame hid the failure behind a stack trace in a
    # worker thread, or worse behind a run that reported success while never enhancing anything.
    try:
        enhancer = get_face_enhancer()
    except Exception as error:
        update_status(f'Could not load the {_selected_model()} enhancer: {error}', NAME)
        diagnostics.warn(f'{NAME}: enhancer load failed: {error}')
        clear_face_enhancer()
        return False
    if enhancer is None:
        update_status('The selected face enhancer returned no model instance.', NAME)
        diagnostics.warn(f'{NAME}: the enhancer returned no model instance.')
        return False
    active = get_active_model()
    update_status(f'Face enhancer ready: {active}', NAME)
    if active != _selected_model():
        update_status(f'Note: the requested enhancer was {_selected_model()}; frames will be processed by '
                      f'{active}. {ENHANCER_NOTE}', NAME)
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
    if not temp_face.size:
        return temp_frame
    before = temp_face.copy()
    with THREAD_SEMAPHORE:
        enhancer = get_face_enhancer()
        selected = get_active_model()
        if selected == 'gfpgan':
            _, _, restored = enhancer.enhance(temp_face, paste_back=True)
        elif selected == 'codeformer':
            restored = _enhance_codeformer(temp_face, enhancer)
        else:
            restored = _enhance_gpen(temp_face, enhancer)
    if restored is None or not isinstance(restored, np.ndarray) or not restored.size:
        raise RuntimeError(
            f'{NAME}: the {selected} enhancer returned no image for a detected face. The enhancement step '
            'did not run, so the result cannot be reported as successful.'
        )
    if restored.shape[:2] != temp_face.shape[:2]:
        restored = cv2.resize(restored, (temp_face.shape[1], temp_face.shape[0]), interpolation=cv2.INTER_AREA if restored.shape[0] > temp_face.shape[0] else cv2.INTER_CUBIC)
    diagnostics.note(NAME, 'faces_processed')
    if np.array_equal(restored, before):
        diagnostics.warn(f'{NAME}: the enhancer returned the crop unchanged at least once, so its own face '
                         'detector found nothing inside the padded box.')
        return temp_frame
    temp_frame[start_y:end_y, start_x:end_x] = restored
    return temp_frame


def process_frame(source_face: Face, reference_face: Face, temp_frame: Frame) -> Frame:
    diagnostics.note(NAME, 'frames_read')
    many_faces = get_many_faces(temp_frame)
    if not many_faces:
        diagnostics.note(NAME, 'frames_unchanged')
        diagnostics.warn(f'{NAME}: no face detected in at least one frame, so the enhancer skipped it. '
                         'Animated, painted or very small faces are usually undetectable.')
        return temp_frame
    diagnostics.note(NAME, 'frames_with_face')
    before = temp_frame.copy()
    for target_face in many_faces:
        temp_frame = enhance_face(target_face, temp_frame)
    if np.array_equal(temp_frame, before):
        diagnostics.note(NAME, 'frames_unchanged')
    else:
        diagnostics.note(NAME, 'frames_changed')
    return temp_frame


def process_frames(source_path: str, temp_frame_paths: List[str], update: Callable[[], None]) -> None:
    for temp_frame_path in temp_frame_paths:
        temp_frame = cv2.imread(temp_frame_path)
        if temp_frame is None:
            diagnostics.warn(f'{NAME}: could not decode {temp_frame_path}; the frame was left untouched.')
            continue
        result = process_frame(None, None, temp_frame)
        cv2.imwrite(temp_frame_path, result)
        if update:
            update()


def process_image(source_path: str, target_path: str, output_path: str) -> None:
    target_frame = cv2.imread(target_path)
    if target_frame is None:
        raise RuntimeError(f'{NAME}: could not decode {target_path}; nothing was enhanced.')
    result = process_frame(None, None, target_frame)
    cv2.imwrite(output_path, result)


def process_video(source_path: str, temp_frame_paths: List[str]) -> None:
    roop.processors.frame.core.process_video(None, temp_frame_paths, process_frames)

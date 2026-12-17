"""Tests for the download validator and for not retrying a broken optional model every frame.

Regression covered here: the atomic downloader introduced in 811c2f8 checked every payload for the
PyTorch zip signature, so MediaPipe's face_landmarker.task (a zip/flatbuffer bundle) was thrown away
as "not a PyTorch weight". The run then died while building the face contour mask, and each frame
tried to download the same asset again.
"""
import contextlib
import os
import shutil
import sys
import tempfile
import types
import unittest
import urllib.request
from pathlib import Path
from unittest.mock import patch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'tests'))

from test_integrity import load_isolated, load_utilities, make_module, ROOP_DIR  # noqa: E402
import roop.diagnostics as diagnostics  # noqa: E402

# cv2 must be imported before any patch.dict(sys.modules, ...) block runs: its C extension cannot be
# initialised twice in one process, and a later re-import dies on cv2.gapi instead of the real error.
import cv2  # noqa: E402,F401
import numpy  # noqa: E402,F401

TASK_ZIP_WITH_NUL_PREFIX = (
    b'\x00\x00PK\x03\x04\x14\x00\x00\x00\x00\x00\x03\x00\x00\x00\x01\x00\x00\x00\x0c\x00\x00\x00'
    b'face_detector.tflite\x1c\x00\x00\x00TFL3\x00\x00\x12\x00 \x00')
TASK_ZIP = b'PK\x03\x04\x14\x00\x00\x00\x08\x00\x00\x00\x00\x00\x00\x00\x00\x00bundle.tflite\x00\x01'
TASK_TFL3 = b'TFL3\x00\x00\x12\x00 \x00\x00\x00\x00\x00flatbuffer body\x00\x01'
TORCH_ZIP = b'PK\x03\x04\x14\x00\x00\x00\x00\x00archive/data.pkl\x00\x80\x02'
TORCH_PICKLE = b'\x80\x02}q\x00X\x03\x00\x00\x00fooq\x01.' + b'\x00' * 8
ONNX_PROTOBUF = b'\x08\x07\x10\x01\x18\x01Z\x04\x00\x00\x00\x00'
HTML = b'<html><body>404 Not Found</body></html>'
JSON_ERROR = b'{"message":"Not Found","documentation_url":"https://docs.github.com/rest"}'
TEXT_ERROR = b'404: Not Found\n'
BOM_HTML = b'\xef\xbb\xbf<!DOCTYPE html>\n<html><head>Blocked</head></html>'


class PayloadKindTests(unittest.TestCase):
    def setUp(self):
        self.utilities = load_utilities()
        self.tmp = tempfile.mkdtemp(prefix='roop-assets-')

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def write(self, name: str, payload: bytes) -> str:
        path = os.path.join(self.tmp, name)
        Path(path).write_bytes(payload)
        return path

    def test_kinds_come_from_the_final_name_not_the_part_suffix(self):
        self.assertEqual(self.utilities.file_kind('face_landmarker.task'), 'mediapipe')
        self.assertEqual(self.utilities.file_kind('/x/codeformer.pth.part'), 'torch')
        self.assertEqual(self.utilities.file_kind('buffalo_l.zip'), 'zip')
        self.assertEqual(self.utilities.file_kind('inswapper_128.onnx'), 'onnx')
        self.assertEqual(self.utilities.file_kind('notes.txt'), 'binary')

    def test_a_mediapipe_bundle_is_not_judged_as_a_pytorch_weight(self):
        # this is the exact regression: NUL padding then a zip header holding a TFL3 entry
        self.assertTrue(self.utilities.looks_like_payload(self.write('face_landmarker.task',
                                                                    TASK_ZIP_WITH_NUL_PREFIX)))
        self.assertTrue(self.utilities.looks_like_payload(self.write('hand.task', TASK_ZIP)))
        self.assertTrue(self.utilities.looks_like_payload(self.write('plain.tflite', TASK_TFL3)))

    def test_pytorch_containers_still_pass(self):
        self.assertTrue(self.utilities.looks_like_payload(self.write('codeformer.pth', TORCH_ZIP)))
        self.assertTrue(self.utilities.looks_like_payload(self.write('legacy.pt', TORCH_PICKLE)))
        self.assertTrue(self.utilities.looks_like_payload(self.write('codeformer.pth.part', TORCH_ZIP)))

    def test_onnx_and_zip_payloads_pass(self):
        self.assertTrue(self.utilities.looks_like_payload(self.write('inswapper_128.onnx', ONNX_PROTOBUF)))
        self.assertTrue(self.utilities.looks_like_payload(self.write('buffalo_l.zip', TASK_ZIP)))

    def test_error_pages_are_rejected_for_every_extension(self):
        for name in ('codeformer.pth', 'face_landmarker.task', 'inswapper_128.onnx', 'buffalo_l.zip'):
            for payload in (HTML, JSON_ERROR, TEXT_ERROR, BOM_HTML):
                with self.subTest(name=name, payload=payload[:12]):
                    self.assertTrue(self.utilities.looks_like_error_page(payload))
                    self.assertFalse(self.utilities.looks_like_payload(self.write(name, payload)))

    def test_empty_file_is_rejected(self):
        self.assertFalse(self.utilities.looks_like_payload(self.write('empty.pth', b'')))
        self.assertFalse(self.utilities.looks_like_payload(os.path.join(self.tmp, 'missing.pth')))

    def test_a_zip_promised_file_must_actually_be_a_zip(self):
        self.assertFalse(self.utilities.looks_like_payload(self.write('bundle.zip', b'PK\x05\x06' + b'\x00' * 12)))


class DownloadTests(unittest.TestCase):
    def setUp(self):
        self.utilities = load_utilities()
        self.tmp = tempfile.mkdtemp(prefix='roop-download-')

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def download(self, filename: str, payload: bytes, total: int = None):
        def retrieve(url, target, reporthook=None):
            Path(target).write_bytes(payload)

        size = total if total is not None else len(payload)
        response = types.SimpleNamespace(headers={'Content-Length': str(size)}, close=lambda: None)
        with patch.object(urllib.request, 'urlopen', return_value=response), \
                patch.object(urllib.request, 'urlretrieve', side_effect=retrieve):
            self.utilities.conditional_download(self.tmp, [f'https://example.invalid/{filename}'])
        return os.path.join(self.tmp, filename)

    def test_a_task_bundle_survives_the_download(self):
        target = self.download('face_landmarker.task', TASK_ZIP_WITH_NUL_PREFIX)
        self.assertTrue(os.path.isfile(target))
        self.assertFalse(os.path.exists(target + '.part'))

    def test_an_error_page_for_a_task_is_named_as_a_task_not_a_weight(self):
        with self.assertRaisesRegex(RuntimeError, 'not a MediaPipe task bundle'):
            self.download('face_landmarker.task', HTML)
        self.assertEqual(os.listdir(self.tmp), [])

    def test_an_error_page_for_a_weight_still_says_pytorch(self):
        with self.assertRaisesRegex(RuntimeError, 'not a PyTorch weight'):
            self.download('codeformer.pth', HTML)
        self.assertEqual(os.listdir(self.tmp), [])


class FindModelTests(unittest.TestCase):
    def test_an_error_page_left_under_a_weight_name_is_not_reused(self):
        utilities = load_utilities()
        model_dir = Path(tempfile.mkdtemp(prefix='roop-find-'))
        try:
            (model_dir / 'codeformer.pth').write_bytes(HTML)
            with patch.dict(os.environ, {'ROOP_MODEL_DIR': str(model_dir)}):
                self.assertIsNone(utilities.find_model('codeformer.pth'))
            (model_dir / 'codeformer.pth').write_bytes(TORCH_ZIP)
            with patch.dict(os.environ, {'ROOP_MODEL_DIR': str(model_dir)}):
                self.assertEqual(utilities.find_model('codeformer.pth'), str(model_dir / 'codeformer.pth'))
        finally:
            shutil.rmtree(model_dir, ignore_errors=True)


def build_mediapipe(created):
    def create_from_options(options):
        created.append(options)
        raise RuntimeError('boom: the bundle cannot be opened')

    vision = types.SimpleNamespace(
        FaceLandmarkerOptions=lambda **kwargs: kwargs,
        RunningMode=types.SimpleNamespace(IMAGE='IMAGE'),
        FaceLandmarker=types.SimpleNamespace(create_from_options=create_from_options),
    )
    return types.SimpleNamespace(tasks=types.SimpleNamespace(
        BaseOptions=lambda **kwargs: kwargs, vision=vision))


class ContourRetryTests(unittest.TestCase):
    """A broken optional model must fail once, not download itself to death on every frame."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix='roop-contour-'))
        (self.tmp / 'checkpoints').mkdir(exist_ok=True)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    @contextlib.contextmanager
    def contour_module(self, downloads, *, payload_ok=True, mediapipe=None):
        stubs = {
            'mediapipe': mediapipe if mediapipe is not None else make_module('mediapipe'),
            'roop.utilities': make_module(
                'roop.utilities',
                conditional_download=lambda folder, urls: self.complete_download(folder, urls, downloads),
                resolve_relative_path=lambda path: str(self.tmp / 'checkpoints' / os.path.basename(path)),
                looks_like_payload=lambda path: payload_ok),
        }
        with patch.dict(sys.modules, stubs):
            yield load_isolated('test_face_contour_retry', ROOP_DIR / 'face_contour.py', stubs)

    def complete_download(self, folder, urls, downloads):
        Path(folder).mkdir(parents=True, exist_ok=True)
        Path(folder, os.path.basename(urls[0])).write_bytes(TASK_ZIP)
        downloads.append(urls[0])

    def test_the_download_is_attempted_once_and_the_reason_is_kept(self):
        downloads, created = [], []
        with self.contour_module(downloads, mediapipe=build_mediapipe(created)) as contour:
            with self.assertRaises(RuntimeError):
                contour._get_landmarker()
            with self.assertRaisesRegex(RuntimeError, 'already unusable'):
                contour._get_landmarker()
            with self.assertRaisesRegex(RuntimeError, 'already unusable'):
                contour._get_landmarker()
            self.assertEqual(len(downloads), 1)
            self.assertEqual(len(created), 1)
            contour.reset_cache()
            with self.assertRaises(RuntimeError):
                contour._get_landmarker()
            # the asset is on disk now, so a reset retries the build without fetching it again
            self.assertEqual(len(downloads), 1)
            self.assertEqual(len(created), 2)

    def test_a_stale_error_page_is_moved_aside_before_redownload(self):
        stale = self.tmp / 'checkpoints' / 'face_landmarker.task'
        stale.write_bytes(HTML)
        downloads, created = [], []
        with self.contour_module(downloads, payload_ok=False, mediapipe=build_mediapipe(created)) as contour:
            with self.assertRaises(RuntimeError):
                contour._get_landmarker()
            self.assertTrue(stale.with_name('face_landmarker.task.invalid').exists(),
                            'the unusable file should be kept for inspection, not handed to MediaPipe')
            self.assertFalse(stale.with_suffix('.task.invalid.invalid').exists())
            self.assertEqual(len(downloads), 1)

    def test_a_valid_asset_on_disk_is_not_downloaded_again(self):
        (self.tmp / 'checkpoints' / 'face_landmarker.task').write_bytes(TASK_ZIP_WITH_NUL_PREFIX)
        downloads, created = [], []
        with self.contour_module(downloads, mediapipe=build_mediapipe(created)) as contour:
            with self.assertRaises(RuntimeError):
                contour._get_landmarker()
            self.assertEqual(downloads, [])

    def test_warm_up_and_reset_are_exposed(self):
        downloads = []
        with self.contour_module(downloads) as contour:
            self.assertTrue(callable(contour.warm_up))
            self.assertTrue(callable(contour.reset_cache))


def load_swapper(contour_warm_up=None, occlusion_warm_up=None):
    contour_kwargs = {
        'check_dependencies': lambda: True,
        'composite_with_face_contour': lambda a, b, c: b,
        'get_face_contour_alpha': lambda *a, **k: None,
    }
    occlusion_kwargs = {
        'check_dependencies': lambda: True,
        'composite_preserving_occlusions': lambda a, b, c: b,
        'get_occlusion_alpha': lambda *a, **k: None,
    }
    if contour_warm_up is not None:
        contour_kwargs['warm_up'] = contour_warm_up
    if occlusion_warm_up is not None:
        occlusion_kwargs['warm_up'] = occlusion_warm_up
    return load_isolated('test_swapper_warmup', ROOP_DIR / 'processors' / 'frame' / 'face_swapper.py', {
        'insightface': make_module('insightface'),
        'roop.core': make_module('roop.core', update_status=lambda *a, **k: None),
        'roop.face_analyser': make_module('roop.face_analyser',
                                          get_one_face=lambda *_: {'bbox': (0, 0, 10, 10)},
                                          get_many_faces=lambda *_: []),
        'roop.typing': make_module('roop.typing', Face=dict, Frame=object),
        'roop.utilities': make_module('roop.utilities', conditional_download=lambda *a, **k: None,
                                      resolve_relative_path=lambda path: str(ROOP_DIR / path),
                                      is_image=lambda *_: True, is_video=lambda *_: True),
        'roop.face_contour': make_module('roop.face_contour', **contour_kwargs),
        'roop.occlusion': make_module('roop.occlusion', **occlusion_kwargs),
    })


class SwapperWarmUpTests(unittest.TestCase):
    def setUp(self):
        diagnostics.reset()

    def test_a_mask_that_cannot_load_refuses_the_run(self):
        def refuse():
            raise RuntimeError('Could not download face_landmarker.task')

        swapper = load_swapper(contour_warm_up=refuse)
        with patch.dict(os.environ, {'ROOP_I_HAVE_CONSENT': '1', 'ROOP_FACE_CONTOUR_MASK': '1',
                                     'ROOP_OCCLUSION_MASK': ''}, clear=False):
            self.assertFalse(swapper.pre_start())
        self.assertTrue(any('face contour mask could not be prepared' in message
                            for message in diagnostics.messages()))

    def test_a_working_mask_is_warmed_before_processing(self):
        calls = []
        swapper = load_swapper(contour_warm_up=lambda: calls.append('contour'),
                               occlusion_warm_up=lambda: calls.append('occlusion'))
        with patch.dict(os.environ, {'ROOP_I_HAVE_CONSENT': '1', 'ROOP_FACE_CONTOUR_MASK': '1',
                                     'ROOP_OCCLUSION_MASK': '1'}, clear=False):
            self.assertTrue(swapper.pre_start())
        self.assertEqual(calls, ['contour', 'occlusion'])

    def test_masks_are_not_warmed_when_disabled(self):
        calls = []
        swapper = load_swapper(contour_warm_up=lambda: calls.append('contour'))
        with patch.dict(os.environ, {'ROOP_I_HAVE_CONSENT': '1', 'ROOP_FACE_CONTOUR_MASK': '',
                                     'ROOP_OCCLUSION_MASK': ''}, clear=False):
            self.assertTrue(swapper.pre_start())
        self.assertEqual(calls, [])


if __name__ == '__main__':
    unittest.main()

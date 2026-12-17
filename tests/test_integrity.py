"""Regression tests for honest reporting: a run that changed nothing must not look like a success.

They cover the failure reported from Colab, where run.py exited with status 0 and the notebook
printed "output saved" even though no face had been swapped or enhanced.
"""
import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

REPO = Path(__file__).resolve().parent.parent
ROOP_DIR = REPO / 'roop'
CORE_PATH = ROOP_DIR / 'core.py'
UTILITIES_PATH = ROOP_DIR / 'utilities.py'
FACE_ENHANCER_PATH = ROOP_DIR / 'processors' / 'frame' / 'face_enhancer.py'

import roop.globals as globals_module  # noqa: E402
import roop.diagnostics as diagnostics  # noqa: E402


class FakeTqdm:
    """Minimal tqdm stand-in: iterable, and usable as a context manager for download progress."""

    def __init__(self, iterable=None, *args, **kwargs):
        self.iterable = list(iterable) if iterable is not None else []

    def __iter__(self):
        return iter(self.iterable)

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False

    def update(self, count=1):
        return None


def make_module(name: str, **attrs) -> types.ModuleType:
    module = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    return module


def load_isolated(module_name: str, path: Path, extra_stubs: dict):
    """Import one roop module on its own, faking only the third-party and heavy roop imports."""
    base = {
        'psutil': make_module('psutil', virtual_memory=lambda: types.SimpleNamespace(total=8 * 1024 ** 3)),
        'tqdm': make_module('tqdm', tqdm=FakeTqdm),
    }
    base.update(extra_stubs)
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    # patch.dict would also drop everything the module imports while executing. cv2 and numpy cannot be
    # initialised twice in one process, so only the stubs above are undone here.
    saved = {name: sys.modules.get(name) for name in base}
    sys.modules.update(base)
    try:
        spec.loader.exec_module(module)
    finally:
        for name, previous in saved.items():
            if previous is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous
    return module


def load_core():
    return load_isolated('test_core', CORE_PATH, {
        'onnxruntime': make_module('onnxruntime'),
        'tensorflow': make_module('tensorflow', config=types.SimpleNamespace(
            experimental=types.SimpleNamespace(list_physical_devices=lambda *_: []))),
        'roop.ui': make_module('roop.ui', update_status=lambda *_: None),
    })


def load_utilities():
    return load_isolated('test_utilities', UTILITIES_PATH, {})


def load_face_enhancer():
    return load_isolated('test_face_enhancer', FACE_ENHANCER_PATH, {
        'roop.core': make_module('roop.core', update_status=lambda *a, **k: None),
        'roop.face_analyser': make_module('roop.face_analyser', get_many_faces=lambda *_: []),
        'roop.typing': make_module('roop.typing', Face=dict, Frame=object),
    })


class DiagnosticsTests(unittest.TestCase):
    def setUp(self):
        diagnostics.reset()

    def test_counters_are_reported_per_processor(self):
        diagnostics.note('ROOP.FACE-SWAPPER', 'frames_read', 4)
        diagnostics.note('ROOP.FACE-SWAPPER', 'frames_changed')
        summary = diagnostics.summary()
        self.assertEqual(len(summary), 1)
        self.assertIn('4 frames read', summary[0])
        self.assertIn('1 frames changed', summary[0])
        self.assertTrue(diagnostics.changed_anything())

    def test_unknown_counter_is_rejected(self):
        with self.assertRaises(ValueError):
            diagnostics.note('ROOP.FACE-SWAPPER', 'frames_ignored')

    def test_repeated_warning_is_stored_once(self):
        diagnostics.warn('no face detected')
        diagnostics.warn('no face detected')
        self.assertEqual(diagnostics.messages(), ['no face detected'])

    def test_a_silent_run_reports_no_change(self):
        diagnostics.note('ROOP.FACE-ENHANCER', 'frames_read', 10)
        diagnostics.note('ROOP.FACE-ENHANCER', 'frames_unchanged', 10)
        self.assertEqual(diagnostics.read_frames(), 10)
        self.assertFalse(diagnostics.changed_anything())


class CoreAbortTests(unittest.TestCase):
    def setUp(self):
        self.core = load_core()
        diagnostics.reset()
        self.core.SUMMARY_PRINTED = False
        for name, value in (('headless', True), ('source_path', '/tmp/face.png'),
                            ('target_path', '/tmp/clip.mp4'), ('output_path', '/tmp/out.mp4'),
                            ('frame_processors', ['face_swapper']), ('keep_fps', True),
                            ('skip_audio', True), ('keep_frames', False),
                            ('output_video_encoder', 'h264_nvenc'),
                            ('output_video_fallback_reason', None)):
            setattr(globals_module, name, value)

    def fake_processor(self, pre_start=True, pre_check=True, change=None):
        class Processor:
            NAME = 'ROOP.FAKE'

            def pre_check(inner):
                return pre_check

            def pre_start(inner):
                return pre_start

            def process_video(inner, source, paths):
                if change:
                    change()

            def process_image(inner, source, target, output):
                if change:
                    change()

            def post_process(inner):
                pass
        return Processor()

    def patch_pipeline(self, **overrides):
        pipeline = dict(
            create_temp=lambda *_: None,
            extract_frames=lambda *_: True,
            get_temp_frame_paths=lambda *_: ['/tmp/0001.png', '/tmp/0002.png'],
            detect_fps=lambda *_: 30,
            create_video=lambda *_: True,
            restore_audio=lambda *_: None,
            move_temp=lambda *_: None,
            clean_temp=lambda *_: None,
            limit_resources=lambda: None,
            is_image=lambda *_: False,
            is_video=lambda *_: True,
            files_are_identical=lambda *_: False,
        )
        pipeline.update(overrides)
        return [patch.object(self.core, name, value) for name, value in pipeline.items()]

    def run_start(self, processor, **overrides):
        patches = self.patch_pipeline(**overrides)
        with patch.object(self.core, 'get_frame_processors_modules', lambda *_: [processor]):
            for handle in patches:
                handle.start()
            try:
                self.core.start()
            finally:
                for handle in patches:
                    handle.stop()

    def test_fail_exits_non_zero_in_headless_mode(self):
        with self.assertRaises(SystemExit) as caught:
            self.core.fail('nothing happened')
        self.assertEqual(caught.exception.code, 1)

    def test_fail_does_not_exit_for_the_ui(self):
        globals_module.headless = False
        with patch.object(self.core, 'update_status') as status:
            self.core.fail('nothing happened')
        self.assertTrue(any(call.args[0] == 'nothing happened' for call in status.call_args_list))

    def test_run_stops_when_a_processor_is_unusable(self):
        with patch.object(self.core, 'parse_args', lambda: None), \
                patch.object(self.core, 'pre_check', lambda: True), \
                patch.object(self.core, 'get_frame_processors_modules',
                             lambda *_: [self.fake_processor(pre_check=False)]):
            with self.assertRaises(SystemExit) as caught:
                self.core.run()
        self.assertEqual(caught.exception.code, 1)
        self.assertTrue(any('is not usable' in message for message in diagnostics.messages()))

    def test_run_stops_when_ffmpeg_is_missing(self):
        with patch.object(self.core, 'parse_args', lambda: None), \
                patch.object(self.core, 'pre_check', lambda: False):
            with self.assertRaises(SystemExit):
                self.core.run()

    def test_start_stops_when_a_processor_refuses_to_start(self):
        with self.assertRaises(SystemExit) as caught:
            self.run_start(self.fake_processor(pre_start=False))
        self.assertEqual(caught.exception.code, 1)
        self.assertTrue(any('refused to start' in message for message in diagnostics.messages()))

    def test_start_stops_when_frame_extraction_fails(self):
        with self.assertRaises(SystemExit):
            self.run_start(self.fake_processor(), extract_frames=lambda *_: False)

    def test_start_stops_when_no_frames_were_extracted(self):
        with self.assertRaises(SystemExit):
            self.run_start(self.fake_processor(), get_temp_frame_paths=lambda *_: [])

    def test_start_stops_when_the_encoder_fails(self):
        processor = self.fake_processor(change=lambda: diagnostics.note('ROOP.FAKE', 'frames_changed'))
        with self.assertRaises(SystemExit) as caught:
            self.run_start(processor, create_video=lambda *_: False)
        self.assertEqual(caught.exception.code, 1)
        self.assertTrue(any('libx264' in message for message in diagnostics.messages()))

    def test_start_stops_when_no_frame_was_changed(self):
        with self.assertRaises(SystemExit) as caught:
            self.run_start(self.fake_processor())
        self.assertEqual(caught.exception.code, 1)
        self.assertTrue(any('No face was processed' in message for message in diagnostics.messages()))

    def test_start_stops_when_the_output_duplicates_the_target(self):
        processor = self.fake_processor(change=lambda: diagnostics.note('ROOP.FAKE', 'frames_changed'))
        with self.assertRaises(SystemExit) as caught:
            self.run_start(processor, files_are_identical=lambda *_: True)
        self.assertEqual(caught.exception.code, 1)

    def test_start_reports_success_only_after_frames_changed(self):
        processor = self.fake_processor(change=lambda: diagnostics.note('ROOP.FAKE', 'frames_changed', 2))
        with patch.object(self.core, 'update_status') as status:
            self.run_start(processor)
        self.assertTrue(any('Processing to video succeed!' in call.args[0] for call in status.call_args_list))

    def test_image_run_stops_when_nothing_changed(self):
        import shutil
        import tempfile
        workdir = Path(tempfile.mkdtemp(prefix='roop-image-test-'))
        target = workdir / 'portrait.png'
        target.write_bytes(b'png-bytes')
        globals_module.target_path = str(target)
        globals_module.output_path = str(workdir / 'portrait_out.png')
        try:
            with self.assertRaises(SystemExit):
                self.run_start(self.fake_processor(), is_image=lambda *_: True)
            # the untouched copy is exactly the failure the notebook used to hide
            self.assertEqual(target.read_bytes(), Path(globals_module.output_path).read_bytes())
        finally:
            shutil.rmtree(workdir, ignore_errors=True)


class FfmpegTests(unittest.TestCase):
    def setUp(self):
        self.utilities = load_utilities()
        for name, value in (('temp_frame_format', 'png'), ('temp_frame_quality', 0),
                            ('output_video_encoder', 'libx264'), ('output_video_quality', 35),
                            ('output_video_fallback_reason', None), ('log_level', 'error')):
            setattr(globals_module, name, value)
        self.temp_dir = Path(self.utilities.get_temp_directory_path('/tmp/clip.mp4'))
        self.temp_dir.mkdir(parents=True, exist_ok=True)
        (self.temp_dir / '0001.png').write_bytes(b'frame')

    def tearDown(self):
        for child in self.temp_dir.iterdir():
            child.unlink()
        self.temp_dir.rmdir()

    def test_ffmpeg_error_text_is_surfaced(self):
        error = subprocess.CalledProcessError(1, ['ffmpeg'], output=b'h264_nvenc unsupported by this driver')
        with patch.object(self.utilities.subprocess, 'check_output', side_effect=error), \
                patch('builtins.print') as printed:
            self.assertFalse(self.utilities.run_ffmpeg(['-i', 'x', '-c:v', 'h264_nvenc', 'y']))
        self.assertTrue(any('unsupported by this driver' in str(call) for call in printed.call_args_list))

    def test_unavailable_nvenc_falls_back_to_libx264(self):
        globals_module.output_video_encoder = 'h264_nvenc'
        calls = []

        def fake_check_output(commands, **_kwargs):
            calls.append(commands)
            Path(commands[-1]).write_bytes(b'video')
            return b''

        with patch.object(self.utilities.subprocess, 'check_output', side_effect=fake_check_output), \
                patch.object(self.utilities, 'video_encoder_available', lambda _encoder: False):
            self.assertTrue(self.utilities.create_video('/tmp/clip.mp4', 30))
        self.assertEqual(globals_module.output_video_encoder, 'libx264')
        self.assertEqual(globals_module.output_video_fallback_reason, 'h264_nvenc unavailable')
        self.assertIn('libx264', calls[0])
        self.assertIn('-crf', calls[0])
        self.assertNotIn('-cq', calls[0])

    def test_failing_nvenc_is_retried_once_with_libx264(self):
        calls = []

        def fake_check_output(commands, **_kwargs):
            calls.append(commands)
            if 'h264_nvenc' in commands:
                raise subprocess.CalledProcessError(1, commands, output=b'nvenc init failed')
            Path(commands[-1]).write_bytes(b'video')
            return b''

        globals_module.output_video_encoder = 'h264_nvenc'
        with patch.object(self.utilities.subprocess, 'check_output', side_effect=fake_check_output), \
                patch.object(self.utilities, 'video_encoder_available', lambda _encoder: True):
            self.assertTrue(self.utilities.create_video('/tmp/clip.mp4', 30))
        self.assertEqual(globals_module.output_video_fallback_reason, 'h264_nvenc failed')
        self.assertEqual(len(calls), 2)
        self.assertIn('libx264', calls[1])

    def test_empty_output_is_reported_as_failure(self):
        with patch.object(self.utilities.subprocess, 'check_output',
                          side_effect=lambda commands, **_k: Path(commands[-1]).write_bytes(b'') or b''):
            self.assertFalse(self.utilities.create_video('/tmp/clip.mp4', 30))

    def test_files_are_identical_detects_a_copied_output(self):
        first = Path('/tmp/roop-a.bin')
        second = Path('/tmp/roop-b.bin')
        first.write_bytes(b'same bytes')
        second.write_bytes(b'same bytes')
        try:
            self.assertTrue(self.utilities.files_are_identical(str(first), str(second)))
            second.write_bytes(b'different!')
            self.assertFalse(self.utilities.files_are_identical(str(first), str(second)))
            self.assertFalse(self.utilities.files_are_identical(str(first), '/tmp/roop-missing.bin'))
        finally:
            first.unlink(missing_ok=True)
            second.unlink(missing_ok=True)


def swapper_source() -> str:
    return (ROOP_DIR / 'processors' / 'frame' / 'face_swapper.py').read_text()


def load_face_swapper():
    return load_isolated('test_face_swapper', ROOP_DIR / 'processors' / 'frame' / 'face_swapper.py', {
        'roop.core': make_module('roop.core', update_status=lambda *a, **k: None),
        'roop.face_analyser': make_module('roop.face_analyser', get_many_faces=lambda *_: []),
        'roop.typing': make_module('roop.typing', Face=dict, Frame=object),
        'insightface': make_module('insightface', model_zoo=types.SimpleNamespace(get_model=lambda *a, **k: object())),
    })


class SwapperWeightLookupTests(unittest.TestCase):
    def setUp(self):
        self.swapper = load_face_swapper()
        self.tmp = tempfile.mkdtemp(prefix='roop-swapper-')
        self.weight = Path(self.tmp) / 'checkpoints' / 'inswapper_128.onnx'
        self.weight.parent.mkdir(parents=True, exist_ok=True)
        self.weight.write_bytes(b'onnx')

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def resolve_like_checkout(self, path):
        return os.path.abspath(os.path.join(self.tmp, 'roop', path))

    def test_a_local_checkout_weight_is_used(self):
        recorded = {}

        def fake_get_model(model_path, providers=None):
            recorded['path'] = model_path
            return object()

        self.swapper.FACE_SWAPPER = None
        self.swapper.insightface = types.SimpleNamespace(model_zoo=types.SimpleNamespace(get_model=fake_get_model))
        with patch.object(self.swapper, 'resolve_relative_path', side_effect=self.resolve_like_checkout), \
                patch.object(os.path, 'isfile', lambda candidate: candidate == str(self.weight)):
            self.swapper.get_face_swapper()
        self.assertEqual(recorded['path'], str(self.weight))

    def test_a_missing_weight_raises_instead_of_loading_a_bogus_path(self):
        self.swapper.FACE_SWAPPER = None
        self.swapper.insightface = types.SimpleNamespace(model_zoo=types.SimpleNamespace(
            get_model=lambda *a, **k: self.fail('get_model must not run without a weight file')))
        with patch.object(self.swapper, 'resolve_relative_path', side_effect=self.resolve_like_checkout), \
                patch.object(os.path, 'isfile', lambda candidate: False):
            with self.assertRaisesRegex(RuntimeError, 'inswapper_128.onnx was not found'):
                self.swapper.get_face_swapper()

    def test_colab_path_is_still_first_choice(self):
        self.assertIn('/content/roop/checkpoints/inswapper_128.onnx', swapper_source())
        self.assertLess(swapper_source().index('/content/roop/checkpoints'),
                        swapper_source().index("resolve_relative_path('../checkpoints"))


class EnhancerGuardTests(unittest.TestCase):
    def setUp(self):
        self.enhancer = load_face_enhancer()
        diagnostics.reset()
        import tempfile
        self.tmp_dir = tempfile.mkdtemp(prefix='roop-enhancer-test-')
        globals_module.target_path = os.path.join(self.tmp_dir, 'clip.mp4')
        Path(globals_module.target_path).write_bytes(b'movie')

    def test_missing_weights_raise_instead_of_running_blind(self):
        def refuse(filename, url=''):
            raise RuntimeError(f'Could not download {url} to /content/roop/models/{filename}')

        missing = str(Path(self.tmp_dir) / 'GFPGANv1.4.pth')
        with patch.object(self.enhancer, 'ensure_weight', side_effect=refuse), \
                patch.object(self.enhancer, 'get_model_directory', return_value=self.tmp_dir):
            with self.assertRaisesRegex(RuntimeError, 'is not usable in'):
                self.enhancer._ensure_weight('GFPGANv1.4.pth', 'https://example.invalid/GFPGANv1.4.pth')

    def test_model_path_prefers_a_weight_that_is_already_on_disk(self):
        # wise.py downloads GFPGANv1.4.pth into <checkout>/models; the loader must look there and not
        # re-fetch 350 MB because of a folder that differs by one level.
        weight = Path(self.tmp_dir) / 'models' / 'GFPGANv1.4.pth'
        weight.parent.mkdir(parents=True, exist_ok=True)
        weight.write_bytes(b'PK\x03\x04weights')
        with patch.object(self.enhancer, 'find_model', return_value=None), \
                patch.object(self.enhancer, 'get_model_directory', return_value=str(Path(self.tmp_dir) / 'models')):
            self.assertEqual(self.enhancer._model_path('GFPGANv1.4.pth'), str(weight))
        with patch.object(self.enhancer, 'find_model', return_value=str(weight)):
            self.assertEqual(self.enhancer._model_path('GFPGANv1.4.pth'), str(weight))

    def test_codeformer_checkout_is_added_to_sys_path(self):
        root = os.path.join(self.tmp_dir, 'CodeFormer')
        os.makedirs(os.path.join(root, 'basicsr', 'archs'), exist_ok=True)
        with patch.dict(os.environ, {'ROOP_CODEFORMER_ROOT': root}):
            self.enhancer._add_codeformer_to_path()
            self.assertIn(root, sys.path)
            self.assertEqual(self.enhancer._codeformer_root(), root)
            self.enhancer._add_codeformer_to_path()  # idempotent
            self.assertEqual(sys.path.count(root), 1)
        sys.path.remove(root)

    def test_pre_start_loads_the_model_once_and_reports_failure(self):
        with patch.object(self.enhancer, 'get_face_enhancer', side_effect=RuntimeError('boom')):
            self.assertFalse(self.enhancer.pre_start())
        self.assertTrue(any('enhancer load failed: boom' in message for message in diagnostics.messages()))

    def test_pre_start_accepts_a_working_model(self):
        with patch.object(self.enhancer, 'get_face_enhancer', return_value=object()):
            self.assertTrue(self.enhancer.pre_start())

    def test_enhance_face_refuses_an_empty_result(self):
        import numpy
        frame = numpy.full((40, 40, 3), 120, dtype=numpy.uint8)
        with patch.object(self.enhancer, 'get_face_enhancer',
                          return_value=types.SimpleNamespace(enhance=lambda *_a, **_k: ([], [], None))), \
                patch.dict(os.environ, {'ROOP_FACE_ENHANCER': 'gfpgan'}):
            with self.assertRaisesRegex(RuntimeError, 'returned no image'):
                self.enhancer.enhance_face({'bbox': (5, 5, 25, 25)}, frame)

    def test_enhance_face_counts_a_real_change(self):
        import numpy
        frame = numpy.full((40, 40, 3), 120, dtype=numpy.uint8)
        with patch.object(self.enhancer, 'get_face_enhancer',
                          return_value=types.SimpleNamespace(
                              enhance=lambda *_a, **_k: ([], [], numpy.full((40, 40, 3), 30, dtype=numpy.uint8)))), \
                patch.dict(os.environ, {'ROOP_FACE_ENHANCER': 'gfpgan'}):
            self.enhancer.enhance_face({'bbox': (5, 5, 25, 25)}, frame)
        self.assertEqual(diagnostics.snapshot()[self.enhancer.NAME]['faces_processed'], 1)

    def test_enhance_face_flags_a_no_op_result(self):
        import numpy
        frame = numpy.full((40, 40, 3), 120, dtype=numpy.uint8)
        with patch.object(self.enhancer, 'get_face_enhancer',
                          return_value=types.SimpleNamespace(
                              enhance=lambda crop, **_k: ([], [], crop))), \
                patch.dict(os.environ, {'ROOP_FACE_ENHANCER': 'gfpgan'}):
            self.enhancer.enhance_face({'bbox': (5, 5, 25, 25)}, frame)
        self.assertTrue(any('returned the crop unchanged' in message for message in diagnostics.messages()))


if __name__ == '__main__':
    unittest.main()


def load_face_swapper(get_one_face=lambda *_: None, get_many_faces=lambda *_: []):
    return load_isolated('test_face_swapper', REPO / 'roop' / 'processors' / 'frame' / 'face_swapper.py', {
        'insightface': make_module('insightface'),
        'roop.core': make_module('roop.core', update_status=lambda *a, **k: None),
        'roop.face_analyser': make_module('roop.face_analyser', get_one_face=get_one_face,
                                          get_many_faces=get_many_faces),
        'roop.typing': make_module('roop.typing', Face=dict, Frame=object),
        'roop.utilities': make_module('roop.utilities', conditional_download=lambda *a, **k: None,
                                      resolve_relative_path=lambda path: str(ROOP_DIR / path),
                                      is_image=lambda *_: True, is_video=lambda *_: True),
        'roop.occlusion': make_module('roop.occlusion', check_dependencies=lambda: True,
                                      composite_preserving_occlusions=lambda a, b, c: b,
                                      get_occlusion_alpha=lambda *a, **k: None),
        'roop.face_contour': make_module('roop.face_contour', check_dependencies=lambda: True,
                                         composite_with_face_contour=lambda a, b, c: b,
                                         get_face_contour_alpha=lambda *a, **k: None),
    })


class FaceSwapperGuardTests(unittest.TestCase):
    def setUp(self):
        import numpy
        self.numpy = numpy
        diagnostics.reset()
        self.frame = numpy.full((32, 32, 3), 200, dtype=numpy.uint8)

    def test_missing_source_face_is_reported_instead_of_passing_silently(self):
        swapper = load_face_swapper()
        result = swapper.process_frame(None, self.frame)
        stats = diagnostics.snapshot()[swapper.NAME]
        self.assertEqual(stats['frames_read'], 1)
        self.assertEqual(stats['frames_unchanged'], 1)
        self.assertTrue(any('source face was lost' in message for message in diagnostics.messages()))
        self.assertTrue(self.numpy.array_equal(result, self.frame))

    def test_undetected_face_is_counted_and_warned_once(self):
        swapper = load_face_swapper(get_one_face=lambda *_: None)
        for _ in range(3):
            swapper.process_frame({'bbox': (0, 0, 10, 10)}, self.frame)
        stats = diagnostics.snapshot()[swapper.NAME]
        self.assertEqual(stats['frames_read'], 3)
        self.assertEqual(stats['frames_unchanged'], 3)
        self.assertEqual(stats['frames_with_face'], 0)
        self.assertEqual(len([m for m in diagnostics.messages() if 'no face detected' in m]), 1)

    def test_pre_start_refuses_without_consent(self):
        swapper = load_face_swapper()
        with patch.dict(os.environ, {'ROOP_I_HAVE_CONSENT': ''}, clear=False):
            self.assertFalse(swapper.pre_start())

    def test_pre_start_announces_enabled_masks(self):
        swapper = load_face_swapper()
        with patch.dict(os.environ, {'ROOP_I_HAVE_CONSENT': '1', 'ROOP_FACE_CONTOUR_MASK': '1',
                                     'ROOP_OCCLUSION_MASK': '1'}, clear=False):
            swapper.pre_start()
        self.assertTrue(any('face contour mask enabled' in message for message in diagnostics.messages()))
        self.assertTrue(any('occlusion mask enabled' in message for message in diagnostics.messages()))

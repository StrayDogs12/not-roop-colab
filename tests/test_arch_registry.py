"""Tests for the BasicSR architecture registry clash that stopped every frame from being enhanced.

Colab reported, on a run against a real human target with `--frame-processor face_swapper face_enhancer`:

    [ROOP.FACE-ENHANCER] Could not load the gfpgan enhancer: An object named 'ResNetArcFace' was
        already registered in 'arch' registry!
    [ROOP.CORE] Frame processor ROOP.FACE-ENHANCER refused to start, so nothing was processed.

The fixtures rebuild that situation inside this process from three small fake packages: a CodeFormer
style `basicsr` carrying its own `arcface_arch`, the fork roop pip-installs (same registry, no
`arcface_arch`), and a `gfpgan` whose own archs folder registers the same plain class name.
"""
import importlib
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'tests'))

import roop.diagnostics as diagnostics  # noqa: E402
from roop import arch_registry  # noqa: E402
from test_integrity import load_face_enhancer  # noqa: E402

# cv2 and numpy must be imported before anything runs a sys.modules patch: the cv2 extension cannot be
# initialised twice in one process, and a re-import dies on cv2.gapi instead of showing the real error.
import cv2  # noqa: E402,F401
import numpy  # noqa: E402,F401

REGISTRY_PY = """class Registry:
    # a copy of basicsr/utils/registry.py, assert and all
    def __init__(self, name):
        self._name = name
        self._obj_map = {}

    def _do_register(self, name, obj, suffix=None):
        if isinstance(suffix, str):
            name = name + '_' + suffix
        assert (name not in self._obj_map), (f"An object named '{name}' was already registered in "
                                            f"'{self._name}' registry!")
        self._obj_map[name] = obj

    def register(self, obj=None, suffix=None):
        if obj is None:
            def decorator(cls):
                self._do_register(cls.__name__, cls, suffix)
                return cls
            return decorator
        self._do_register(obj.__name__, obj, suffix)
        return obj


ARCH_REGISTRY = Registry('arch')
MODEL_REGISTRY = Registry('model')
DATASET_REGISTRY = Registry('dataset')
LOSS_REGISTRY = Registry('loss')
METRIC_REGISTRY = Registry('metric')
"""

ARCHS_INIT = """import importlib
import os

for _file in sorted(os.listdir(os.path.dirname(__file__))):
    if _file.endswith('_arch.py'):
        importlib.import_module('.' + _file[:-3], package=__name__)
"""

ARCFACE_ARCH = """from basicsr.utils.registry import ARCH_REGISTRY


@ARCH_REGISTRY.register()
class ResNetArcFace:
    # the identically named arcface architecture both trees ship
    pass
"""

STYLEGAN_ARCH = """from basicsr.utils.registry import ARCH_REGISTRY


@ARCH_REGISTRY.register(suffix='gfpgan')
class StyleGAN2Generator:
    # a second registration, so a suffix is handled too
    pass
"""

VQGAN_ARCH = """from basicsr.utils.registry import ARCH_REGISTRY


@ARCH_REGISTRY.register()
class VQGANAutoEncoder:
    # codeformer_arch imports this one first, like the real checkout
    pass
"""

CODEFORMER_ARCH = """from basicsr.archs.vqgan_arch import VQGANAutoEncoder  # noqa: F401
from basicsr.utils.registry import ARCH_REGISTRY


@ARCH_REGISTRY.register()
class CodeFormer:
    def __init__(self, dim_embd=512, **kwargs):
        self.dim_embd = dim_embd
        self.kwargs = kwargs
"""

LOGGER_PY = """def get_root_logger(*_args, **_kwargs):
    class _Logger:
        def info(self, *_a, **_k):
            return None
    return _Logger()
"""


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.replace('\\"""', '"""').replace('\\"', '"'), encoding='utf-8')


def build_checkout_basicsr(root: Path) -> Path:
    """A CodeFormer-style basicsr: vendored, auto-importing archs, arcface_arch inside."""
    base = root / 'basicsr'
    write(base / '__init__.py', 'from . import archs  # noqa: F401\n')
    write(base / 'version.py', "__version__ = '1.3.4'\n")
    write(base / 'utils' / '__init__.py', '')
    write(base / 'utils' / 'registry.py', REGISTRY_PY)
    write(base / 'utils' / 'logger.py', LOGGER_PY)
    write(base / 'archs' / '__init__.py', ARCHS_INIT)
    write(base / 'archs' / 'arcface_arch.py', ARCFACE_ARCH)
    write(base / 'archs' / 'stylegan2_arch.py', STYLEGAN_ARCH)
    write(base / 'archs' / 'vqgan_arch.py', VQGAN_ARCH)
    write(base / 'archs' / 'codeformer_arch.py', CODEFORMER_ARCH)
    return base


def build_installed_basicsr(root: Path) -> Path:
    """The fork roop installs (Disty0/BasicSR): same layout, but no arcface_arch of its own."""
    base = root / 'basicsr'
    write(base / '__init__.py', 'from . import archs  # noqa: F401\n')
    write(base / 'version.py', "__version__ = '1.3.4'\n")
    write(base / 'utils' / '__init__.py', '')
    write(base / 'utils' / 'registry.py', REGISTRY_PY)
    write(base / 'utils' / 'logger.py', LOGGER_PY)
    write(base / 'archs' / '__init__.py', ARCHS_INIT)
    write(base / 'archs' / 'vgg_arch.py', ARCFACE_ARCH.replace('ResNetArcFace', 'VGGFeatureExtractor'))
    return base


def build_gfpgan(root: Path) -> Path:
    """gfpgan, whose archs folder ends in the same @ARCH_REGISTRY.register() calls."""
    base = root / 'gfpgan'
    write(base / '__init__.py', '')
    write(base / 'archs' / '__init__.py', ARCHS_INIT)
    write(base / 'archs' / 'arcface_arch.py', ARCFACE_ARCH)
    write(base / 'archs' / 'stylegan2_arch.py', STYLEGAN_ARCH)
    write(base / 'utils.py', 'from . import archs  # noqa: F401\n\n\n'
                             'class GFPGANer:\n'
                             '    def __init__(self, model_path=None, upscale=1, device="cpu"):\n'
                             '        self.model_path = model_path\n'
                             '        self.upscale = upscale\n'
                             '        self.device = device\n')
    return base


class RegistryFixture(unittest.TestCase):
    """Put the fake packages on sys.path, the checkout first, like PYTHONPATH from the notebook."""

    def setUp(self):
        diagnostics.reset()
        self.tmp = Path(tempfile.mkdtemp(prefix='roop-registry-'))
        self.checkout = self.tmp / 'CodeFormer'
        self.site = self.tmp / 'site-packages'
        self.basicsr = build_checkout_basicsr(self.checkout)
        build_installed_basicsr(self.site)
        build_gfpgan(self.site)
        self.installed = str(self.site / 'basicsr' / '__init__.py')
        self.saved_path = list(sys.path)
        self.saved_modules = dict(sys.modules)
        self.saved_pythonpath = os.environ.get('PYTHONPATH')
        sys.path[:0] = [str(self.checkout), str(self.site)]
        parts = [str(self.checkout)] + ([self.saved_pythonpath] if self.saved_pythonpath else [])
        os.environ['PYTHONPATH'] = os.pathsep.join(parts)

    def tearDown(self):
        # Forget only what the fake packages provided. Restoring the whole of sys.modules would also
        # drop cv2/numpy submodules imported during the test and break the next test class.
        roots = (str(self.checkout), str(self.site))
        for name in list(sys.modules):
            if name.split('.')[0] not in ('basicsr', 'gfpgan'):
                continue
            origin = getattr(sys.modules[name], '__file__', '') or ''
            if self.saved_modules.get(name) is None:
                if origin.startswith(roots):
                    sys.modules.pop(name, None)
            else:
                sys.modules[name] = self.saved_modules[name]
        sys.path[:] = self.saved_path
        if self.saved_pythonpath is None:
            os.environ.pop('PYTHONPATH', None)
        else:
            os.environ['PYTHONPATH'] = self.saved_pythonpath
        shutil.rmtree(self.tmp, ignore_errors=True)

    def import_gfpgan(self):
        """Import gfpgan the way _load_gfpgan does; return (module, error)."""
        try:
            return importlib.import_module('gfpgan.utils'), None
        except Exception as error:  # noqa: BLE001 - the caller decides what it means
            return None, error


class CollisionReproductionTests(RegistryFixture):
    def test_recover_gives_the_installed_basicsr_back(self):
        import basicsr  # noqa: F401 - the checkout build, exactly as PYTHONPATH makes it
        self.assertEqual(basicsr.__file__, str(self.basicsr / '__init__.py'))
        module, error = self.import_gfpgan()
        self.assertIsNone(module)
        self.assertIsInstance(error, AssertionError)
        self.assertEqual(arch_registry.collision(error), ('ResNetArcFace', 'arch'))
        actions = arch_registry.recover(error, roots=[str(self.checkout)])
        self.assertTrue(any('sys.path' in action for action in actions), actions)
        module, retry = self.import_gfpgan()
        self.assertIsNone(retry, f'gfpgan still cannot be imported: {retry!r}')
        self.assertTrue(hasattr(module, 'GFPGANer'))
        self.assertEqual(arch_registry.module_origin('basicsr'), self.installed)

    def test_recover_still_works_when_the_checkout_cannot_be_removed(self):
        """Some installs really do share one registry; then the newer copy wins instead of aborting."""
        import basicsr  # noqa: F401
        _module, error = self.import_gfpgan()
        self.assertIsNotNone(error)
        actions = arch_registry.recover(error, roots=[])
        self.assertTrue(any('overwrite' in action for action in actions), actions)
        module, retry = self.import_gfpgan()
        self.assertIsNone(retry, f'gfpgan still cannot be imported: {retry!r}')
        self.assertTrue(hasattr(module, 'GFPGANer'))

    def test_recovery_leaves_unrelated_errors_alone(self):
        self.assertIsNone(arch_registry.collision(ValueError('gfpgan is not installed')))
        self.assertEqual(arch_registry.recover(ValueError('gfpgan is not installed'),
                                              roots=[str(self.checkout)]), [])
        self.assertEqual(arch_registry.collision(ImportError('No module named lmdb')), None)

    def test_recovery_is_idempotent(self):
        import basicsr  # noqa: F401
        _module, error = self.import_gfpgan()
        arch_registry.recover(error, roots=[str(self.checkout)])
        self.assertEqual(arch_registry.unshadow_checkout([str(self.checkout)]), [])
        module, retry = self.import_gfpgan()
        self.assertIsNone(retry, retry)

    def test_unshadow_cleans_sys_path_pythonpath_and_modules(self):
        import basicsr  # noqa: F401 - so the shadowed modules exist and must be dropped
        root = str(self.checkout)
        actions = arch_registry.unshadow_checkout([root])
        self.assertTrue(actions)
        self.assertNotIn(root, sys.path)
        self.assertNotIn(root, os.environ.get('PYTHONPATH', ''))
        self.assertIsNone(sys.modules.get('basicsr.archs.arcface_arch'))
        self.assertEqual(arch_registry.module_origin('basicsr'), self.installed)
        self.assertEqual(arch_registry.unshadow_checkout([root]), [])

    def test_describe_registries_is_readable(self):
        import basicsr  # noqa: F401
        report = arch_registry.describe_registries()
        self.assertIn('basicsr.utils.registry.ARCH_REGISTRY', report)
        self.assertIn('ResNetArcFace', report)


class CodeformerIsolationTests(RegistryFixture):
    """Reading CodeFormer's arch files must not leave names in the registry gfpgan checks."""

    def setUp(self):
        super().setUp()
        self.loader = importlib.import_module('roop.codeformer_loader')

    def test_the_global_registry_is_untouched(self):
        import basicsr  # noqa: F401 - the checkout build, as the notebook PYTHONPATH selects it
        registry = sys.modules['basicsr.utils.registry'].ARCH_REGISTRY
        before = dict(registry._obj_map)
        with patch.dict(os.environ, {'ROOP_CODEFORMER_ROOT': str(self.checkout)}):
            codeformer, source = self.loader.load_codeformer_class()
            self.assertEqual(codeformer.__name__, 'CodeFormer')
            self.assertIn('file load', source)
            self.assertIn('ResNetArcFace', before)
            self.assertEqual(dict(registry._obj_map), before,
                             'the loader registered into the global registry')
            self.assertIsNot(registry._obj_map.get('CodeFormer'), codeformer,
                             'the class handed back came from the shared registry')
        self.assertIsNone(sys.modules.get('basicsr.archs.codeformer_arch'))

    def test_the_checkout_is_removed_from_the_import_path_afterwards(self):
        # Assertions stay inside patch.dict, because leaving it would put the notebook PYTHONPATH back.
        with patch.dict(os.environ, {'ROOP_CODEFORMER_ROOT': str(self.checkout)}):
            self.loader.load_codeformer_class()
            self.assertNotIn(str(self.checkout), sys.path)
            self.assertNotIn(str(self.checkout), os.environ.get('PYTHONPATH', ''))
            self.assertEqual(arch_registry.module_origin('basicsr'), self.installed)

    def test_gfpgan_imports_after_codeformer(self):
        """The reported order: CodeFormer's arch is read from disk, then GFPGAN is built."""
        with patch.dict(os.environ, {'ROOP_CODEFORMER_ROOT': str(self.checkout)}):
            self.loader.load_codeformer_class()
            module, error = self.import_gfpgan()
        self.assertIsNone(error, f'gfpgan failed after CodeFormer: {error!r}')
        self.assertTrue(hasattr(module, 'GFPGANer'))

    def test_gfpgan_first_then_codeformer_also_works(self):
        """The reverse order: gfpgan registers ResNetArcFace, then CodeFormer's copy arrives."""
        arch_registry.unshadow_checkout([str(self.checkout)])
        module, error = self.import_gfpgan()
        self.assertIsNone(error, f'gfpgan could not be imported first: {error!r}')
        registry = sys.modules['basicsr.utils.registry'].ARCH_REGISTRY
        self.assertTrue(registry._obj_map['ResNetArcFace'].__module__.startswith('gfpgan'))
        with patch.dict(os.environ, {'ROOP_CODEFORMER_ROOT': str(self.checkout)}):
            codeformer, source = self.loader.load_codeformer_class()
            self.assertEqual(codeformer.__name__, 'CodeFormer')
            self.assertIn('file load', source)
            self.assertTrue(registry._obj_map['ResNetArcFace'].__module__.startswith('gfpgan'))
            module, error = self.import_gfpgan()
        self.assertIsNone(error, f'gfpgan broke on the second pass: {error!r}')

    def test_plain_import_mode_does_not_break_gfpgan_either(self):
        """ROOP_CODEFORMER_IMPORT=plain keeps the old behaviour; recovery must still apply."""
        with patch.dict(os.environ, {'ROOP_CODEFORMER_ROOT': str(self.checkout),
                                     'ROOP_CODEFORMER_IMPORT': 'plain'}):
            codeformer, source = self.loader.load_codeformer_class()
            self.assertEqual(codeformer.__name__, 'CodeFormer')
            self.assertEqual(source, 'basicsr import')
            module, error = self.import_gfpgan()
        self.assertIsNone(error, f'gfpgan failed after the plain import: {error!r}')
        self.assertTrue(hasattr(module, 'GFPGANer'))


class EnhancerImportTests(RegistryFixture):
    """_load_gfpgan must repair the clash, log it, and never claim a load that did not happen."""

    def setUp(self):
        super().setUp()
        self.enhancer = load_face_enhancer()
        self.model_dir = self.tmp / 'models'
        self.model_dir.mkdir()
        self.weight = self.model_dir / 'GFPGANv1.4.pth'
        self.weight.write_bytes(b'fake weights')
        self.patchers = [
            patch.object(self.enhancer, 'get_model_directory', return_value=str(self.model_dir)),
            patch.object(self.enhancer, '_ensure_weight', return_value=str(self.weight)),
            patch.object(self.enhancer.roop.globals, 'target_path', str(self.tmp / 'clip.mp4')),
            patch.dict(os.environ, {'ROOP_FACE_ENHANCER': 'gfpgan'}),
        ]
        for patcher in self.patchers:
            patcher.start()
        self.enhancer.clear_face_enhancer()

    def tearDown(self):
        self.enhancer.clear_face_enhancer()
        for patcher in reversed(self.patchers):
            patcher.stop()
        super().tearDown()

    def test_prevention_drops_the_checkout_before_gfpgan_is_imported(self):
        import basicsr  # noqa: F401
        with patch.object(self.enhancer, '_codeformer_root', return_value=str(self.checkout)):
            gfpganer = self.enhancer._load_gfpgan()
        self.assertEqual(type(gfpganer).__name__, 'GFPGANer')
        self.assertEqual(arch_registry.module_origin('basicsr'), self.installed)
        self.assertTrue(any('sys.path' in message or 'GFPGAN import prepared' in message
                            for message in diagnostics.messages()), diagnostics.messages())

    def test_retry_when_the_clash_cannot_be_prevented(self):
        """No checkout is reported, so only the live registry itself can be repaired."""
        import basicsr  # noqa: F401
        with patch.object(self.enhancer, '_codeformer_root', return_value=''):
            gfpganer = self.enhancer._load_gfpgan()
        self.assertEqual(type(gfpganer).__name__, 'GFPGANer')
        logged = ' '.join(diagnostics.messages())
        self.assertIn('ResNetArcFace', logged)
        self.assertIn('overwrite', logged)

    def test_pre_start_loads_the_repaired_enhancer(self):
        import basicsr  # noqa: F401
        with patch.object(self.enhancer, '_codeformer_root', return_value=str(self.checkout)), \
                patch.object(self.enhancer, 'is_image', return_value=True):
            self.assertTrue(self.enhancer.pre_start())
        self.assertEqual(self.enhancer.get_active_model(), 'gfpgan')
        self.assertEqual(self.enhancer.ENHANCER_NOTE, '')
        self.assertIsNotNone(self.enhancer.FACE_ENHANCER)

    def test_a_broken_gfpgan_falls_back_instead_of_stopping_the_run(self):
        sentinel = object()
        with patch.object(self.enhancer, '_load_gfpgan',
                          side_effect=RuntimeError("An object named 'ResNetArcFace' was already registered "
                                                   "in 'arch' registry!")), \
                patch.object(self.enhancer, '_load_codeformer', return_value=sentinel), \
                patch.object(self.enhancer, 'is_image', return_value=True), \
                patch.dict(os.environ, {self.enhancer.CONSENT_ENV: '1'}):
            self.assertTrue(self.enhancer.pre_start())
            self.assertEqual(self.enhancer.get_active_model(), 'codeformer')
            self.assertIn('codeformer instead', ' '.join(diagnostics.messages()))
            self.assertIn('gfpgan could not be loaded', self.enhancer.ENHANCER_NOTE)


class EnhancerFallbackTests(unittest.TestCase):
    """A clash must never be sold as success, and it must not stop a run that can still enhance."""

    def setUp(self):
        diagnostics.reset()
        self.enhancer = load_face_enhancer()
        self.enhancer.clear_face_enhancer()

    def tearDown(self):
        self.enhancer.clear_face_enhancer()

    def test_the_selected_model_wins_when_it_loads(self):
        sentinel = object()
        with patch.object(self.enhancer, '_load_gfpgan', return_value=sentinel), \
                patch.object(self.enhancer, '_load_codeformer') as codeformer, \
                patch.dict(os.environ, {'ROOP_FACE_ENHANCER': 'gfpgan'}):
            self.assertIs(self.enhancer.get_face_enhancer(), sentinel)
            self.assertEqual(self.enhancer.get_active_model(), 'gfpgan')
            self.assertEqual(self.enhancer.ENHANCER_NOTE, '')
        codeformer.assert_not_called()

    def test_codeformer_is_never_a_fallback_without_confirmation(self):
        with patch.object(self.enhancer, '_load_gfpgan', side_effect=RuntimeError('registry clash')), \
                patch.object(self.enhancer, '_load_codeformer') as codeformer, \
                patch.object(self.enhancer, '_load_gpen', side_effect=RuntimeError('modelscope missing')), \
                patch.dict(os.environ, {'ROOP_FACE_ENHANCER': 'gfpgan', self.enhancer.CONSENT_ENV: ''}):
            with self.assertRaises(RuntimeError) as caught:
                self.enhancer.get_face_enhancer()
        codeformer.assert_not_called()
        self.assertIn('non-commercial', str(caught.exception))
        self.assertIn('modelscope missing', str(caught.exception))

    def test_the_fallback_chain_can_be_switched_off(self):
        with patch.object(self.enhancer, '_load_gfpgan', side_effect=RuntimeError('registry clash')), \
                patch.object(self.enhancer, '_load_codeformer') as codeformer, \
                patch.dict(os.environ, {'ROOP_FACE_ENHANCER': 'gfpgan', 'ROOP_ENHANCER_FALLBACK': '0',
                                        self.enhancer.CONSENT_ENV: '1'}):
            with self.assertRaises(RuntimeError) as caught:
                self.enhancer.get_face_enhancer()
        codeformer.assert_not_called()
        self.assertIn('registry clash', str(caught.exception))

    def test_pre_start_refuses_when_nothing_can_be_built(self):
        with patch.object(self.enhancer, 'is_image', return_value=True), \
                patch.object(self.enhancer.roop.globals, 'target_path', '/tmp/clip.mp4'), \
                patch.object(self.enhancer, '_load_gfpgan', side_effect=RuntimeError('registry clash')), \
                patch.object(self.enhancer, '_load_codeformer', side_effect=RuntimeError('no torch')), \
                patch.object(self.enhancer, '_load_gpen', side_effect=RuntimeError('no modelscope')), \
                patch.dict(os.environ, {'ROOP_FACE_ENHANCER': 'gfpgan', self.enhancer.CONSENT_ENV: '1'}):
            self.assertFalse(self.enhancer.pre_start())
        self.assertTrue(any('enhancer load failed' in message for message in diagnostics.messages()))
        self.assertIsNone(self.enhancer.FACE_ENHANCER)

    def test_enhance_face_routes_on_the_model_that_actively_loaded(self):
        import numpy
        frame = numpy.full((40, 40, 3), 120, dtype=numpy.uint8)
        calls = []

        def fake_codeformer(temp_face, enhancer):
            calls.append('codeformer')
            return numpy.full((40, 40, 3), 30, dtype=numpy.uint8)

        with patch.object(self.enhancer, 'get_face_enhancer', return_value=object()), \
                patch.object(self.enhancer, '_enhance_codeformer', fake_codeformer), \
                patch.dict(os.environ, {'ROOP_FACE_ENHANCER': 'gfpgan'}):
            self.enhancer.FACE_ENHANCER_MODEL = 'codeformer'
            self.enhancer.enhance_face({'bbox': (5, 5, 25, 25)}, frame.copy())
        self.assertEqual(calls, ['codeformer'])

    def test_an_unknown_enhancer_name_is_rejected(self):
        with patch.dict(os.environ, {'ROOP_FACE_ENHANCER': 'esrgan'}):
            with self.assertRaises(RuntimeError):
                self.enhancer.get_face_enhancer()
            self.assertFalse(self.enhancer.pre_check())


if __name__ == '__main__':
    unittest.main()

import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch


CORE_PATH = Path(__file__).resolve().parent.parent / 'roop' / 'processors' / 'frame' / 'core.py'


def load_core_module():
    fake_roop = types.ModuleType('roop')
    fake_psutil = types.ModuleType('psutil')
    fake_tqdm = types.ModuleType('tqdm')
    fake_tqdm.tqdm = lambda *args, **kwargs: None
    spec = importlib.util.spec_from_file_location('isolated_frame_core', CORE_PATH)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {'roop': fake_roop, 'psutil': fake_psutil, 'tqdm': fake_tqdm}):
        spec.loader.exec_module(module)
    return module


class ProcessorImportDiagnosticsTests(unittest.TestCase):
    def test_missing_dependency_is_not_reported_as_missing_processor(self):
        core = load_core_module()
        dependency_error = ModuleNotFoundError("No module named 'gfpgan'", name='gfpgan')
        with patch.object(core.importlib, 'import_module', side_effect=dependency_error):
            with self.assertRaisesRegex(RuntimeError, "missing dependency/module 'gfpgan'") as caught:
                core.load_frame_processor_module('face_enhancer')
        self.assertIs(caught.exception.__cause__, dependency_error)

    def test_absent_processor_keeps_not_found_message(self):
        core = load_core_module()
        processor_error = ModuleNotFoundError(
            "No module named 'roop.processors.frame.face_enhancer'",
            name='roop.processors.frame.face_enhancer',
        )
        with patch.object(core.importlib, 'import_module', side_effect=processor_error):
            with self.assertRaisesRegex(SystemExit, 'Frame processor face_enhancer not found'):
                core.load_frame_processor_module('face_enhancer')


if __name__ == '__main__':
    unittest.main()

class OptionalEnhancerDependencyTests(unittest.TestCase):
    def test_gfpgan_is_imported_only_when_gfpgan_loader_runs(self):
        import ast
        source = CORE_PATH.with_name('face_enhancer.py')
        tree = ast.parse(source.read_text(encoding='utf-8'))
        top_level_gfpgan_imports = [
            node for node in tree.body
            if isinstance(node, (ast.Import, ast.ImportFrom))
            and (
                any(alias.name.startswith('gfpgan') for alias in node.names)
                if isinstance(node, ast.Import)
                else bool(node.module and node.module.startswith('gfpgan'))
            )
        ]
        self.assertEqual(top_level_gfpgan_imports, [])
        loader = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == '_load_gfpgan')
        nested_gfpgan_imports = [
            node for node in ast.walk(loader)
            if isinstance(node, ast.ImportFrom) and node.module == 'gfpgan.utils'
        ]
        self.assertEqual(len(nested_gfpgan_imports), 1)

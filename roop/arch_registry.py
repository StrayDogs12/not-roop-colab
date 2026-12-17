"""Keep BasicSR's architecture registry from aborting a face-enhancer load.

GFPGAN, CodeFormer and BasicSR each ship their own copy of `arcface_arch.py` (and of `vgg_arch.py`,
`stylegan2_arch.py`, ...), and every copy ends with `@ARCH_REGISTRY.register()`. BasicSR's
`Registry._do_register` is not tolerant:

    assert (name not in self._obj_map), f"An object named '{name}' was already registered ..."

so the second copy that is imported into the same process raises an `AssertionError`, `from
gfpgan.utils import GFPGANer` fails, `face_enhancer` refuses to start and the run ends with zero
frames processed. Two situations create that second import:

* the CodeFormer checkout shadows the installed BasicSR. `basicsr/archs/__init__.py` auto-imports
  every `*_arch.py` in its own folder, and CodeFormer's vendored copy contains `arcface_arch.py`
  while the fork that roop installs does not. Once `/content/CodeFormer` is on `sys.path` (an
  earlier notebook cell exported PYTHONPATH and the kernel keeps it for every later run), GFPGAN's
  own `arcface_arch` and CodeFormer's register the same plain name into the same registry;
* CodeFormer's architecture is loaded in the same process that later builds GFPGAN, because roop
  has to import the arch from a checkout that was cloned but never pip-installed.

The helpers here turn that hard abort into a recoverable event: take the shadowing checkout off
`sys.path` and drop its half-imported modules so the *installed* BasicSR is used, and, if two
copies still share one registry, let the newer registration win instead of asserting. Every action
is returned as a human-readable string so the caller can log it: a run must never look silently
healthy when an enhancer was repaired on the fly, and it must never look failed when it worked.
"""
from __future__ import annotations

import importlib.util
import os
import re
import sys
from types import ModuleType
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

# Text raised by basicsr/utils/registry.py (both the old 1.3.x copies and the current master).
COLLISION_PATTERN = re.compile(
    r"An object named '(?P<name>[^']+)' was already registered in '(?P<registry>[^']+)' registry")

# Registries that BasicSR-style packages create at import time, plus the dict attributes their
# Registry implementations use for storage (basicsr: _obj_map, mmcv style: _module_dict).
REGISTRY_ATTRIBUTES = (
    'ARCH_REGISTRY',
    'MODEL_REGISTRY',
    'DATASET_REGISTRY',
    'LOSS_REGISTRY',
    'METRIC_REGISTRY',
)
MAP_ATTRIBUTES = ('_obj_map', '_module_dict')

# Packages that live in the CodeFormer checkout and must never be shared with gfpgan.
CHECKOUT_PACKAGES = ('basicsr', 'gfpgan', 'facexlib')

# How many times `_load_gfpgan` may retry after one of these collisions.
MAX_RECOVERY_ATTEMPTS = 3

Marker = '_roop_overwritable'


def collision(error: BaseException) -> Optional[Tuple[str, str]]:
    """Return (registered_name, registry_name) when `error` is a registry double registration."""
    seen: List[BaseException] = []
    current: Optional[BaseException] = error
    while current is not None and current not in seen and len(seen) < 6:
        seen.append(current)
        match = COLLISION_PATTERN.search(str(current))
        if match:
            return match.group('name'), match.group('registry')
        current = current.__cause__ or current.__context__
    return None


def registry_maps(registry: object) -> List[Tuple[str, Dict[str, object]]]:
    """Every name -> object mapping one registry stores its entries in."""
    found = []
    for attribute in MAP_ATTRIBUTES:
        value = getattr(registry, attribute, None)
        if isinstance(value, dict):
            found.append((attribute, value))
    return found


def is_registry(candidate: object) -> bool:
    return callable(getattr(candidate, 'register', None)) and bool(registry_maps(candidate))


def find_registries() -> List[Tuple[str, str, object]]:
    """All registries reachable through already imported modules, as (module, attribute, object)."""
    found: List[Tuple[str, str, object]] = []
    for module_name, module in list(sys.modules.items()):
        if not isinstance(module, ModuleType):
            continue
        for attribute in REGISTRY_ATTRIBUTES:
            candidate = getattr(module, attribute, None)
            if is_registry(candidate):
                found.append((module_name, attribute, candidate))
    return found


def allow_overwrites(registry: object, report: Optional[Callable[[str], None]] = None) -> bool:
    """Switch one registry instance to 'last registration wins'.

    The class is untouched, so other processes and unrelated packages keep the original assert. A
    duplicate name keeps the newest class object and reports what happened, which is safe for the
    enhancer path: gfpgan and CodeFormer import their modules directly instead of looking the name
    up in the registry.
    """
    if getattr(registry, Marker, False):
        return False
    original = getattr(registry, '_do_register', None)
    if not callable(original):
        return False
    label = str(getattr(registry, '_name', 'registry'))

    def overwrite(name: str, obj: object, suffix: Optional[str] = None) -> None:
        key = f'{name}_{suffix}' if isinstance(suffix, str) else name
        maps = registry_maps(registry)
        if not maps:
            try:
                original(name, obj, suffix)  # type: ignore[call-arg]
            except TypeError:
                original(name, obj)  # type: ignore[call-arg]
            return
        for _, mapping in maps:
            existing = mapping.get(key)
            if existing is not None and existing is not obj and report is not None:
                owner = getattr(obj, '__module__', '?')
                report(f"'{key}' was already registered in the '{label}' registry by "
                       f"{getattr(existing, '__module__', '?')}; keeping the copy from {owner}.")
            mapping[key] = obj
        return

    registry._do_register = overwrite  # type: ignore[attr-defined]
    setattr(registry, Marker, True)
    return True


def relax_registries(report: Optional[Callable[[str], None]] = None) -> List[str]:
    """Make every live registry tolerant, and say which ones were changed."""
    actions: List[str] = []
    for module_name, attribute, registry in find_registries():
        if allow_overwrites(registry, report):
            actions.append(f'{module_name}.{attribute} now lets a re-registration overwrite the '
                           'older copy instead of raising.')
    return actions


def drop_name(name: str) -> List[str]:
    """Remove one registered name from every live registry (used right before an import retry)."""
    actions: List[str] = []
    for module_name, attribute, registry in find_registries():
        for attribute_of_map, mapping in registry_maps(registry):
            if mapping.pop(name, None) is not None:
                actions.append(f"cleared the stale '{name}' entry from {module_name}.{attribute}.")
    return actions


def snapshot_registries() -> Dict[Tuple[str, str], Dict[str, object]]:
    """Copy every live registry so a code experiment can be undone exactly."""
    return {(module_name, attribute): {key: value for key, value in mapping.items()}
            for module_name, attribute, registry in find_registries()
            for _, mapping in registry_maps(registry)}


def restore_registries(before: Dict[Tuple[str, str], Dict[str, object]]) -> List[str]:
    """Undo registrations made after `snapshot_registries()`: added names go, old ones come back."""
    actions: List[str] = []
    live = {(module_name, attribute): mapping
            for module_name, attribute, registry in find_registries()
            for _, mapping in registry_maps(registry)}
    for key, previous in before.items():
        mapping = live.get(key)
        if mapping is None:
            continue
        for name in [entry for entry in mapping if entry not in previous]:
            mapping.pop(name)
            actions.append(f'unregistered {name} from {".".join(key)} after loading CodeFormer.')
        for name, value in previous.items():
            if mapping.get(name) is not value:
                mapping[name] = value
    return actions


def _module_path(module: object) -> str:
    for attribute in ('__file__', '__path__'):
        value = getattr(module, attribute, None)
        if isinstance(value, str) and value:
            return os.path.normpath(value)
        if isinstance(value, (list, tuple)):
            for entry in value:
                if isinstance(entry, str) and entry:
                    return os.path.normpath(entry)
    return ''


def module_origin(name: str) -> str:
    """Where `import name` would come from, without importing it. '' when it is not installed."""
    if name in sys.modules:
        return _module_path(sys.modules[name])
    try:
        spec = importlib.util.find_spec(name)
    except (ImportError, ValueError):
        return ''
    if spec is None:
        return ''
    if spec.origin and spec.origin != 'namespace':
        return os.path.normpath(spec.origin)
    for entry in spec.submodule_search_locations or ():
        return os.path.normpath(str(entry))
    return ''


def _under(path: str, roots: Sequence[str]) -> bool:
    if not path:
        return False
    for root in roots:
        if not root:
            continue
        prefix = os.path.normpath(root)
        if path == prefix or path.startswith(prefix + os.sep):
            return True
    return False


def strip_path_entries(roots: Sequence[str]) -> List[str]:
    """Take the CodeFormer checkout off sys.path and out of PYTHONPATH for this process."""
    actions: List[str] = []
    for root in roots:
        if not root:
            continue
        normalised = os.path.normpath(root)
        removed = 0
        for entry in list(sys.path):
            if entry and os.path.normpath(entry) == normalised:
                sys.path.remove(entry)
                removed += 1
        if removed:
            actions.append(f'removed {normalised} from sys.path ({removed} entr{"y" if removed == 1 else "ies"}).')
    if not actions:
        return actions
    parts = [part for part in os.environ.get('PYTHONPATH', '').split(os.pathsep)
             if part and os.path.normpath(part) not in {os.path.normpath(root) for root in roots if root}]
    original = os.environ.get('PYTHONPATH', '')
    joined = os.pathsep.join(parts)
    if joined != original:
        if joined:
            os.environ['PYTHONPATH'] = joined
        else:
            os.environ.pop('PYTHONPATH', None)
        actions.append('cleaned PYTHONPATH so the next python process also uses the installed BasicSR.')
    return actions


def drop_checkout_modules(roots: Sequence[str], packages: Iterable[str] = CHECKOUT_PACKAGES) -> List[str]:
    """Forget modules that were loaded from a checkout, so the installed package is used next time.

    A failed import leaves finished submodules behind in sys.modules (only the module that raised is
    removed), and those leftovers keep pointing at the old registry, which is what makes a plain
    retry fail again. Dropping them forces one consistent set of modules from one basicsr.
    """
    actions: List[str] = []
    wanted = tuple(packages)
    for name, module in list(sys.modules.items()):
        top = name.split('.')[0]
        if top not in wanted:
            continue
        if _under(_module_path(module), roots):
            del sys.modules[name]
            actions.append(name)
    if actions:
        return [f'dropped {len(actions)} module(s) loaded from the checkout: '
                + ', '.join(sorted(actions)[:8])
                + ('...' if len(actions) > 8 else '')]
    return actions


def unshadow_checkout(roots: Sequence[str]) -> List[str]:
    """Make the installed BasicSR win again. Returns what it did (empty when nothing was shadowed)."""
    roots = [root for root in roots if root]
    if not roots:
        return []
    actions = strip_path_entries(roots)
    actions += drop_checkout_modules(roots)
    return actions


def recover(error: BaseException, roots: Sequence[str] = (),
            report: Optional[Callable[[str], None]] = None) -> List[str]:
    """Try to clear a registry collision, cheapest and safest fix first.

    Returns the list of actions taken; an empty list means the error was not a registration
    collision (or nothing could be done), and the caller must keep treating the run as failed.
    """
    details = collision(error)
    if details is None:
        return []
    name, registry_name = details
    seen: set = set()

    def note(message: str) -> None:
        # report() is the caller's log sink; every repair has to reach it, not only the ones
        # allow_overwrites notices later, otherwise a Colab log shows nothing about this step.
        if report is not None and message not in seen:
            seen.add(message)
            report(message)

    actions = unshadow_checkout(roots)
    actions += relax_registries(report)
    actions += drop_name(name)
    if not actions:
        actions.append(f"a '{registry_name}' registry collision on '{name}' was reported, but no "
                       'live registry could be adjusted; retry the import after restarting the '
                       'runtime with the CodeFormer folder removed from PYTHONPATH.')
    for action in actions:
        note(action)
    return actions


def describe_registries() -> str:
    """One line describing the live registries, for the Colab log."""
    parts = []
    for module_name, attribute, registry in find_registries():
        for _, mapping in registry_maps(registry):
            names = sorted(mapping)
            shown = ', '.join(names[:6]) + (', ...' if len(names) > 6 else '') if names else 'empty'
            parts.append(f'{module_name}.{attribute}: {len(names)} names ({shown})')
    if not parts:
        return 'no basicsr-style registry imported yet'
    return '; '.join(parts)

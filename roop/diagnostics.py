"""Per-processor counters and messages so a run that changed nothing can never look like a success.

Every frame processor records what it really did while it works: frames read, frames where a
face was detected, faces processed, and frames whose pixels actually changed. `roop.core` prints
that summary at the end and stops with a non-zero exit code when no frame changed, when ffmpeg
failed, or when a processor refused to run. Before this existed a video could be written
byte-for-byte from the target and the caller still saw a success message.
"""
from typing import Dict, List
import threading

COUNTERS = (
    'frames_read',
    'frames_with_face',
    'faces_processed',
    'frames_changed',
    'frames_unchanged',
    'frames_masked',
)

_LOCK = threading.Lock()
_COUNTS: Dict[str, Dict[str, int]] = {}
_MESSAGES: List[str] = []
_SEEN_MESSAGES: set = set()


def reset() -> None:
    with _LOCK:
        _COUNTS.clear()
        _MESSAGES.clear()
        _SEEN_MESSAGES.clear()


def note(processor: str, counter: str, amount: int = 1) -> None:
    """Add `amount` to one counter of one processor. Thread safe."""
    if counter not in COUNTERS:
        raise ValueError(f'unknown counter {counter!r}')
    with _LOCK:
        bucket = _COUNTS.setdefault(processor, dict.fromkeys(COUNTERS, 0))
        bucket[counter] = bucket.get(counter, 0) + amount


def snapshot() -> Dict[str, Dict[str, int]]:
    with _LOCK:
        return {name: dict(counters) for name, counters in _COUNTS.items()}


def warn(message: str) -> None:
    """Record a one-off message. Repeats of the same text are stored once."""
    with _LOCK:
        if message in _SEEN_MESSAGES:
            return
        _SEEN_MESSAGES.add(message)
        _MESSAGES.append(message)


def messages() -> List[str]:
    with _LOCK:
        return list(_MESSAGES)


def summary() -> List[str]:
    """Human readable lines describing what each processor actually did."""
    lines: List[str] = []
    counts = snapshot()
    for processor in sorted(counts):
        counters = counts[processor]
        lines.append(
            f'{processor}: {counters["frames_read"]} frames read, '
            f'{counters["frames_with_face"]} frames with a detected face, '
            f'{counters["faces_processed"]} faces processed, '
            f'{counters["frames_changed"]} frames changed, '
            f'{counters["frames_unchanged"]} frames returned untouched'
        )
    return lines


def changed_anything() -> bool:
    return any(counters['frames_changed'] for counters in snapshot().values())


def read_frames() -> int:
    return sum(counters['frames_read'] for counters in snapshot().values())

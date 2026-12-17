import glob
import hashlib
import mimetypes
import os
import platform
import shutil
import ssl
import subprocess
import urllib
from pathlib import Path
from typing import List, Optional
from tqdm import tqdm

import roop.globals

NVENC_ENCODERS = ['h264_nvenc', 'hevc_nvenc']
FALLBACK_ENCODER = 'libx264'
_ENCODER_CACHE: dict = {}

TEMP_DIRECTORY = 'temp'
TEMP_VIDEO_FILE = 'temp.mp4'

# monkey patch ssl for mac
if platform.system().lower() == 'darwin':
    ssl._create_default_https_context = ssl._create_unverified_context


def run_ffmpeg(args: List[str]) -> bool:
    commands = ['ffmpeg', '-hide_banner', '-loglevel', roop.globals.log_level]
    commands.extend(args)
    try:
        subprocess.check_output(commands, stderr=subprocess.STDOUT)
        return True
    except FileNotFoundError:
        print('[ROOP.FFMPEG] ffmpeg executable was not found. Install ffmpeg before processing.')
        return False
    except subprocess.CalledProcessError as error:
        # Silently returning False hid every encoder failure, so a broken run still looked fine
        # to the caller. Surface ffmpeg's own error text (it is captured by check_output).
        detail = (error.output or b'').decode('utf-8', 'replace').strip()
        print(f'[ROOP.FFMPEG] ffmpeg exited with code {error.returncode} for: {summarize_ffmpeg_args(args)}')
        if detail:
            print('[ROOP.FFMPEG] ' + detail[-1500:])
        return False
    except Exception as error:
        print(f'[ROOP.FFMPEG] ffmpeg failed for: {summarize_ffmpeg_args(args)} ({error!r})')
        return False


def summarize_ffmpeg_args(args: List[str]) -> str:
    return ' '.join(args[:6]) + (' ...' if len(args) > 6 else '')


def video_encoder_available(encoder: str) -> bool:
    """Check once whether this ffmpeg build and driver can actually use `encoder`.

    Colab's T4 runtime usually has no working NVENC, and ffmpeg only reports it after a
    full frame-by-frame encode attempt, so probing the encoder list here avoids wasting a run.
    """
    if encoder in _ENCODER_CACHE:
        return _ENCODER_CACHE[encoder]
    available = False
    try:
        listing = subprocess.run(['ffmpeg', '-hide_banner', '-encoders'], stdout=subprocess.PIPE,
                                 stderr=subprocess.DEVNULL, check=True)
        names = [line.split()[1] for line in listing.stdout.decode('utf-8', 'replace').splitlines()
                 if len(line.split()) >= 2 and line.strip().startswith('V')]
        available = encoder in names
    except Exception:
        available = False
    _ENCODER_CACHE[encoder] = available
    return available


def detect_fps(target_path: str) -> float:
    command = ['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'stream=r_frame_rate', '-of', 'default=noprint_wrappers=1:nokey=1', target_path]
    output = subprocess.check_output(command).decode().strip().split('/')
    try:
        numerator, denominator = map(int, output)
        return numerator / denominator
    except Exception:
        pass
    return 30


def extract_frames(target_path: str, fps: float = 30) -> bool:
    temp_directory_path = get_temp_directory_path(target_path)
    temp_frame_quality = roop.globals.temp_frame_quality * 31 // 100
    return run_ffmpeg(['-hwaccel', 'auto', '-i', target_path, '-q:v', str(temp_frame_quality), '-pix_fmt', 'rgb24', '-vf', 'fps=' + str(fps), os.path.join(temp_directory_path, '%04d.' + roop.globals.temp_frame_format)])


def video_encode_commands(temp_directory_path: str, temp_output_path: str, fps: float, encoder: str) -> List[str]:
    quality = (roop.globals.output_video_quality or 35) + 1
    quality = quality * 51 // 100
    commands = ['-hwaccel', 'auto', '-r', str(fps), '-i',
                os.path.join(temp_directory_path, '%04d.' + roop.globals.temp_frame_format),
                '-c:v', encoder]
    if encoder in ('libx264', 'libx265', 'libvpx'):
        commands.extend(['-crf', str(quality)])
    if encoder in NVENC_ENCODERS:
        commands.extend(['-cq', str(quality)])
    commands.extend(['-pix_fmt', 'yuv420p', '-vf', 'colorspace=bt709:iall=bt601-6-625:fast=1', '-y', temp_output_path])
    return commands


def create_video(target_path: str, fps: float = 30) -> bool:
    temp_output_path = get_temp_output_path(target_path)
    temp_directory_path = get_temp_directory_path(target_path)
    requested_encoder = roop.globals.output_video_encoder
    encoder = requested_encoder
    if encoder in NVENC_ENCODERS and not video_encoder_available(encoder):
        print(f'[ROOP.FFMPEG] {encoder} is not usable in this runtime; encoding with {FALLBACK_ENCODER} instead.')
        encoder = FALLBACK_ENCODER
        roop.globals.output_video_encoder = encoder
        roop.globals.output_video_fallback_reason = f'{requested_encoder} unavailable'
    done = run_ffmpeg(video_encode_commands(temp_directory_path, temp_output_path, fps, encoder))
    if not done and encoder in NVENC_ENCODERS:
        print(f'[ROOP.FFMPEG] {encoder} failed to encode; retrying once with {FALLBACK_ENCODER}.')
        roop.globals.output_video_encoder = FALLBACK_ENCODER
        roop.globals.output_video_fallback_reason = f'{encoder} failed'
        done = run_ffmpeg(video_encode_commands(temp_directory_path, temp_output_path, fps, FALLBACK_ENCODER))
    if done and (not os.path.isfile(temp_output_path) or os.path.getsize(temp_output_path) == 0):
        print('[ROOP.FFMPEG] ffmpeg reported success but the temporary video is missing or empty.')
        return False
    return done


def restore_audio(target_path: str, output_path: str) -> None:
    temp_output_path = get_temp_output_path(target_path)
    done = run_ffmpeg(['-i', temp_output_path, '-i', target_path, '-c:v', 'copy', '-map', '0:v:0', '-map', '1:a:0', '-y', output_path])
    if not done:
        move_temp(target_path, output_path)


def get_temp_frame_paths(target_path: str) -> List[str]:
    temp_directory_path = get_temp_directory_path(target_path)
    return glob.glob((os.path.join(glob.escape(temp_directory_path), '*.' + roop.globals.temp_frame_format)))


def get_temp_directory_path(target_path: str) -> str:
    target_name, _ = os.path.splitext(os.path.basename(target_path))
    target_directory_path = os.path.dirname(target_path)
    return os.path.join(target_directory_path, TEMP_DIRECTORY, target_name)


def get_temp_output_path(target_path: str) -> str:
    temp_directory_path = get_temp_directory_path(target_path)
    return os.path.join(temp_directory_path, TEMP_VIDEO_FILE)


def normalize_output_path(source_path: str, target_path: str, output_path: str) -> Optional[str]:
    if source_path and target_path and output_path:
        source_name, _ = os.path.splitext(os.path.basename(source_path))
        target_name, target_extension = os.path.splitext(os.path.basename(target_path))
        if os.path.isdir(output_path):
            return os.path.join(output_path, source_name + '-' + target_name + target_extension)
    return output_path


def create_temp(target_path: str) -> None:
    temp_directory_path = get_temp_directory_path(target_path)
    Path(temp_directory_path).mkdir(parents=True, exist_ok=True)


def move_temp(target_path: str, output_path: str) -> None:
    temp_output_path = get_temp_output_path(target_path)
    if os.path.isfile(temp_output_path):
        if os.path.isfile(output_path):
            os.remove(output_path)
        shutil.move(temp_output_path, output_path)


def clean_temp(target_path: str) -> None:
    temp_directory_path = get_temp_directory_path(target_path)
    parent_directory_path = os.path.dirname(temp_directory_path)
    if not roop.globals.keep_frames and os.path.isdir(temp_directory_path):
        shutil.rmtree(temp_directory_path)
    if os.path.exists(parent_directory_path) and not os.listdir(parent_directory_path):
        os.rmdir(parent_directory_path)


def has_image_extension(image_path: str) -> bool:
    return image_path.lower().endswith(('png', 'jpg', 'jpeg', 'webp'))


def is_image(image_path: str) -> bool:
    if image_path and os.path.isfile(image_path):
        mimetype, _ = mimetypes.guess_type(image_path)
        return bool(mimetype and mimetype.startswith('image/'))
    return False


def file_digest(path: str) -> str:
    digest = hashlib.md5()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def files_are_identical(first_path: str, second_path: str) -> bool:
    """True when two files have the same size and the same content.

    Used to catch the specific failure where the pipeline produces an output that is a plain
    copy of the target, which means no processor changed a single frame.
    """
    if not (os.path.isfile(first_path) and os.path.isfile(second_path)):
        return False
    if os.path.getsize(first_path) != os.path.getsize(second_path):
        return False
    return file_digest(first_path) == file_digest(second_path)


def is_video(video_path: str) -> bool:
    if video_path and os.path.isfile(video_path):
        mimetype, _ = mimetypes.guess_type(video_path)
        return bool(mimetype and mimetype.startswith('video/'))
    return False


WEIGHT_URLS = {
    'GFPGANv1.4.pth': 'https://github.com/TencentARC/GFPGAN/releases/download/v1.3.4/GFPGANv1.4.pth',
    'codeformer.pth': 'https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/codeformer.pth',
}


def get_model_directory() -> str:
    """Folder that stores enhancer weights, matching the path wise.py downloads into.

    wise.py puts GFPGANv1.4.pth in <checkout>/models, which is resolve_relative_path('../models').
    The processors used to build <checkout>/roop/models instead, so a weight that was already on
    disk stayed invisible and every session downloaded a second copy. ROOP_MODEL_DIR overrides it.
    """
    override = os.environ.get('ROOP_MODEL_DIR', '').strip()
    if override:
        os.makedirs(override, exist_ok=True)
        return os.path.abspath(override)
    return resolve_relative_path('../models')


def get_legacy_model_directories() -> List[str]:
    """Older/wrong locations that may already hold a downloaded weight (reused, never written)."""
    return [resolve_relative_path('models')]


def find_model(filename: str) -> Optional[str]:
    for directory in [get_model_directory()] + get_legacy_model_directories():
        candidate = os.path.join(directory, filename)
        if not os.path.isfile(candidate) or os.path.getsize(candidate) == 0:
            continue
        if looks_like_error_page(read_file_head(candidate)):
            # An interrupted run before the atomic download existed can leave an HTML page under the
            # weight name; reusing it would only produce a confusing load error later.
            print(f'[ROOP.DOWNLOAD] ignoring {candidate}: it holds an error page, not a model. '
                  'It will be downloaded again.')
            continue
        return candidate
    return None


def read_file_head(path: str, size: int = 64) -> bytes:
    try:
        with open(path, 'rb') as handle:
            return handle.read(size)
    except OSError:
        return b''


FILE_KINDS = {
    '.pth': 'torch',
    '.pt': 'torch',
    '.bin': 'torch',
    '.task': 'mediapipe',
    '.tflite': 'tflite',
    '.onnx': 'onnx',
    '.zip': 'zip',
}
KIND_LABELS = {
    'torch': 'PyTorch weight',
    'mediapipe': 'MediaPipe task bundle',
    'tflite': 'TFLite model',
    'onnx': 'ONNX model',
    'zip': 'zip archive',
    'binary': 'binary file',
}


def payload_name(path: str) -> str:
    """Name a file will carry once it is in place, ignoring the in-progress .part suffix."""
    name = os.path.basename(path)
    return name[:-5] if name.endswith('.part') else name


def file_kind(path: str) -> str:
    """Which container format a payload is expected to have, based on its extension."""
    extension = os.path.splitext(payload_name(path))[1].lower()
    return FILE_KINDS.get(extension, 'binary')


def looks_like_error_page(head: bytes) -> bool:
    """True for HTML/XML/JSON/plain-text bodies, which is what a failed download really returns.

    A model container always carries at least one NUL or high byte inside its first 64 bytes, so
    readable ASCII there means the link answered with a page instead of the file.
    """
    if not head:
        return True
    body = head.lstrip(b'\xef\xbb\xbf \t\r\n')
    lowered = body[:24].lower()
    if lowered.startswith((b'<!', b'<html', b'<?xml', b'<?php', b'{"', b'[{', b'[\x22', b'[{"')):
        return True
    if lowered.startswith((b'not found', b'error', b'forbidden', b'access denied', b'bad request',
                           b'moved permanently', b'<!doctype')):
        return True
    try:
        text = body.decode('utf-8')
    except UnicodeDecodeError:
        return False
    stripped = text.strip()
    if not stripped or '\x00' in stripped:
        return False
    return stripped.isascii() and all(character.isprintable() or character in '\r\n\t' for character in text)


def _first_payload_byte(head: bytes) -> int:
    for byte in head:
        if byte:
            return byte
    return 0


def looks_like_payload(path: str) -> bool:
    """Whether a downloaded file matches the container its extension promises.

    Only obviously wrong payloads (error pages, empty files) are rejected; a valid zip, flatbuffer,
    pickle or protobuf container is accepted even when it is not a PyTorch archive, because MediaPipe
    .task files and ONNX models legitimately start with other magic bytes.
    """
    head = read_file_head(path)
    if not head or looks_like_error_page(head):
        return False
    kind = file_kind(path)
    if kind == 'zip':
        return b'PK\x03\x04' in head[:16]
    if kind == 'torch':
        return b'PK\x03\x04' in head[:16] or _first_payload_byte(head) >= 0x80
    if kind in ('mediapipe', 'tflite'):
        return b'PK\x03\x04' in head or b'TFL3' in head or _first_payload_byte(head) >= 0x80
    return True


def validate_weight(path: str, url: str) -> None:
    """Reject a download that cannot be the file we asked for, before it is renamed into place."""
    if os.path.getsize(path) == 0:
        raise RuntimeError(f'Downloaded {url} into {path}, but the file is empty. Rerun the setup cell '
                           'or place the weight file there manually.')
    if looks_like_payload(path):
        return
    label = KIND_LABELS.get(file_kind(path), 'binary file')
    preview = read_file_head(path, 200).decode('utf-8', 'replace').strip()
    hint = ('the link answered with a page instead of the file: check the release tag/asset name, or copy '
            'the file there manually') if looks_like_error_page(read_file_head(path)) else \
        f'the bytes do not look like a {label}: check the URL, or copy the file there manually'
    raise RuntimeError(
        f'The file downloaded from {url} to {path} is not a {label} (it starts with '
        f'{preview[:120]!r}). That usually means {hint}.')


def conditional_download(download_directory_path: str, urls: List[str]) -> None:
    if not os.path.exists(download_directory_path):
        os.makedirs(download_directory_path)
    for url in urls:
        download_file_path = os.path.join(download_directory_path, os.path.basename(url))
        partial_path = download_file_path + '.part'
        if os.path.isfile(download_file_path) and os.path.getsize(download_file_path) == 0:
            print(f'[ROOP.DOWNLOAD] {download_file_path} is an empty leftover from an interrupted run; '
                  'downloading again.')
            os.remove(download_file_path)
        if os.path.isfile(partial_path):
            # A killed cell leaves a half file behind; keeping it would hide a truncated download
            # behind a confusing torch.load error later.
            print(f'[ROOP.DOWNLOAD] removing unfinished {os.path.basename(partial_path)} '
                  f'({os.path.getsize(partial_path)} bytes).')
            os.remove(partial_path)
        if not os.path.exists(download_file_path):
            try:
                request = urllib.request.urlopen(url)  # type: ignore[attr-defined]
                total = int(request.headers.get('Content-Length', 0))
                request.close()
                with tqdm(total=total, desc=os.path.basename(download_file_path), unit='B',
                          unit_scale=True, unit_divisor=1024) as progress:
                    urllib.request.urlretrieve(url, partial_path, reporthook=lambda count, block_size, total_size: progress.update(block_size))  # type: ignore[attr-defined]
                if total and os.path.getsize(partial_path) != total:
                    raise RuntimeError(f'transfer stopped at {os.path.getsize(partial_path)} of {total} bytes')
                validate_weight(partial_path, url)
                os.replace(partial_path, download_file_path)
                print(f'[ROOP.DOWNLOAD] {os.path.basename(download_file_path)} ready '
                      f'({os.path.getsize(download_file_path)} bytes) in {download_directory_path}.')
            except Exception as error:
                if os.path.isfile(partial_path):
                    try:
                        os.remove(partial_path)
                    except OSError:
                        pass
                raise RuntimeError(f'Could not download {url} to {download_file_path} ({error!r}). Rerun the '
                                   'setup cell, or place the weight file there manually.') from error


def ensure_weight(filename: str, url: str = '') -> str:
    """Return a usable local weight path, downloading it into the models folder when it is absent."""
    existing = find_model(filename)
    if existing:
        return existing
    weight_url = url or WEIGHT_URLS.get(filename, '')
    if not weight_url:
        raise RuntimeError(f'No download URL is registered for {filename}; place it in '
                           f'{get_model_directory()} manually.')
    conditional_download(get_model_directory(), [weight_url])
    target = os.path.join(get_model_directory(), filename)
    if not os.path.isfile(target):
        raise RuntimeError(f'{filename} is missing from {get_model_directory()} and the download from '
                           f'{weight_url} did not produce it. Check the connection or copy the file there '
                           'manually.')
    return target



def resolve_relative_path(path: str) -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), path))

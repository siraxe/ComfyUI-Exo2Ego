from contextlib import contextmanager
from pathlib import Path
import hashlib
import json
import os
import sys

if os.name == 'nt':
    import msvcrt
else:
    import fcntl

ROOT = Path(__file__).resolve().parents[2]
ENGINE = ROOT / "third_party/engine"
WEIGHTS = ROOT / "weights"
RENDER_VIDEOS = ('prior.mp4', 'lattice.mp4', 'body4d.mp4', 'camera_frustum.mp4')
REUSE_CLI_RESULTS = False

# fcntl-compatible flag values so callers do not care which backend is active.
LOCK_SH, LOCK_EX, LOCK_NB = 1, 2, 4

def bootstrap():
    # ROOT itself hosts the native/ helpers (int8 ConvRot loaders and converter).
    paths = [ROOT, ROOT/'src', ENGINE, ROOT/'third_party/h3/src',
             ENGINE/'sam_body4d/models/sam3', ENGINE/'sam_body4d/models/sam_3d_body',
             ENGINE/'sam_body4d/models/diffusion_vas']
    sys.path[:0] = [str(p) for p in paths]

def read(path):
    return json.loads(Path(path).read_text())

def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False, default=str) + '\n')
    temporary.replace(path)

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''): h.update(chunk)
    return h.hexdigest()

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()

def matches_identity(receipt, identity):
    # A verified layout migration can record a new reuse key while preserving
    # the original identity of the code and inputs that produced the files.
    return identity in (receipt.get('identity'), receipt.get('relocated_identity'))

@contextmanager
def file_lock(path, mode=LOCK_EX):
    """Advisory whole-file lock. msvcrt locks one byte exclusively, so LOCK_SH degrades to exclusive."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as handle:
        if os.name == 'nt':
            handle.seek(0)
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK if mode & LOCK_NB else msvcrt.LK_LOCK, 1)
            except OSError:
                # msvcrt reports a held lock as OSError; flock callers expect BlockingIOError.
                if not mode & LOCK_NB:
                    raise
                raise BlockingIOError('Another process holds the lock') from None
            try:
                yield handle
            finally:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            fcntl.flock(handle.fileno(), mode)
            try:
                yield handle
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

def video_output_directory(output_root, name):
    if not name or Path(name).name != name or name == '..':
        raise ValueError(f'Invalid video name: {name!r}')
    return resolve(output_root, name)

def resolve(root, relative):
    root = Path(root).resolve()
    p = (root / relative).resolve()
    if not p.is_relative_to(root): raise ValueError(f'Artifact escapes data root: {relative}')
    return p

def source_playback_timing(path, start, count):
    """Capture the display duration of each selected source frame in stream ticks."""
    from itertools import islice
    import av

    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        # One frame past the window supplies the last duration for an interior crop.
        stamps = [(frame.pts, frame.duration) for frame in
                  islice(container.decode(stream), start, start + count + 1)]
        if len(stamps) < count or any(pts is None for pts, _ in stamps):
            raise ValueError('Missing source frames or presentation timestamps')
        pts = [stamp for stamp, _ in stamps]
        if len(pts) == count:
            last_pts, last_duration = stamps[-1]
            if last_duration and last_duration > 0:
                end = last_pts + last_duration
            elif stream.duration is not None:
                end = (stream.start_time or 0) + stream.duration
            else:
                end = last_pts + (pts[-1] - pts[-2])
            pts.append(end)
        durations = [b - a for a, b in zip(pts, pts[1:])]
        if any(duration <= 0 for duration in durations):
            raise ValueError('Source frame timestamps must increase throughout the selected window')
        return dict(time_base=str(stream.time_base), durations=durations)

# role -> (filename glob, folder_paths category) for the H3 checkpoints and the
# reconstruction assets that may also live in the standard ComfyUI model folders.
MODELS = {
    'base': ('minimax_h3_ref2va*', 'diffusion_models'),
    'vae': ('minimax_h3_video_vae*', 'vae'),
    'dmd': ('minimax_h3_dmd*', 'diffusion_models'),
    'qwen': ('qwen3vl_32b_minimax_h3*', 'text_encoders'),
    'sam3': ('sam3.pt', 'sam3'),
    'sam-3d-body-dinov3': ('model.ckpt', 'detection'),
    'moge-2-vitl-normal': ('model.pt', 'geometry_estimation'),
    'pi3x': ('model.safetensors', 'geometry_estimation'),
}

def model_folder():
    """ComfyUI's models/exo2ego directory, created on demand; weights/ outside ComfyUI."""
    try:
        import folder_paths
        root = Path(folder_paths.base_path) / 'models' / 'exo2ego'
    except ImportError:
        return WEIGHTS
    root.mkdir(parents=True, exist_ok=True)
    return root

def model(name):
    """Resolve a role's H3 checkpoint: models/exo2ego/h3, weights/h3, then its ComfyUI category."""
    pattern, category = MODELS[name]
    directories = [model_folder() / 'h3', WEIGHTS / 'h3']
    try:
        import folder_paths
        directories.extend(Path(directory) for directory in folder_paths.get_folder_paths(category))
    except ImportError:
        pass
    for directory in directories:
        matches = sorted(directory.glob(pattern)) if directory.is_dir() else []
        if matches:
            return matches[0]
    return WEIGHTS / 'h3' / pattern

def model_options(name):
    """Loader options the resolved checkpoint needs: int8 convrot for the H3 base, nvfp4-awq for Qwen."""
    path = model(name)
    if name == 'base':
        return dict(int8_convrot=True) if 'int8_convrot' in path.name else {}
    if name == 'qwen':
        return dict(quantization='nvfp4_awq' if 'nvfp4' in path.name else 'none')
    return {}

def asset(role):
    """Resolve a weights-relative asset directory: models/exo2ego, weights, the body root, then its category."""
    for path in (model_folder() / role, WEIGHTS / role, WEIGHTS / 'body' / role):
        if path.exists():
            return path
    pattern, category = MODELS.get(role, (None, None))
    if category is not None:
        try:
            import folder_paths
            for directory in folder_paths.get_folder_paths(category):
                matches = sorted(p.parent for p in Path(directory).rglob(pattern) if p.is_file())
                if matches:
                    return matches[0]
        except ImportError:
            pass
    return WEIGHTS / role

def code_identity():
    # Paths are relative so moving a complete project does not invalidate its data.
    paths = sorted((ROOT/'src').rglob('*.py')) + sorted((ROOT/'third_party').rglob('*.py'))
    return digest({str(p.relative_to(ROOT)):sha(p) for p in paths})

bootstrap()

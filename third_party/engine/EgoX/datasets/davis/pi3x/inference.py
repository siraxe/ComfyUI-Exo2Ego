"""RGB-only Pi3X inference and numeric/colored-cloud exports."""
import gc
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from pi3.utils.geometry import recover_intrinsic_from_rays_d
from pi3.utils.image_utils import _choose_resize_hw_from_pixel_limit


class Resources:
    def __init__(self, args):
        self.args = args
        self.model = None

    def initialize(self):
        if self.model is None:
            from native.pi3x.loader import load_pi3x
            start = time.monotonic()
            torch.set_num_threads(2)
            torch.manual_seed(0)
            cv2.setNumThreads(1)
            print(f"Loading {self.args.checkpoint} on {self.args.device}", flush=True)
            # Prefers models/detection/pi3x_int8_conv.safetensors and falls back to the
            # float hub directory when that file is absent.
            self.model = load_pi3x(str(self.args.checkpoint), local_files_only=True)
            self.model = self.model.to(self.args.device).eval()
            print(f"Model ready in {time.monotonic() - start:.1f}s", flush=True)

    def release_temporaries(self):
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def decode(video, hw, expected_frames):
    capture = cv2.VideoCapture(str(video))
    images = []
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frame = cv2.resize(frame, (hw[1], hw[0]), interpolation=cv2.INTER_LINEAR)
            images.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        capture.release()
    if len(images) != expected_frames:
        raise ValueError(f"Decoded {len(images)} frames; expected {expected_frames}: {video}")
    return np.stack(images)


def save_array(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as stream:
        np.save(stream, value, allow_pickle=False)
    tmp.replace(path)


def _corrected_world(c2w_raw, points):
    # the pose head runs under bf16 autocast, leaving rotations ~1e-3 off orthonormal; project onto SO(3).
    # depth/points were predicted in the uncorrected camera frames, so the world points get the same
    # rigid delta (corrected @ orig^T) and camera-space z, i.e. depth, stays exact.
    u, _, vt = np.linalg.svd(c2w_raw[:, :3, :3])
    u *= np.sign(np.linalg.det(u @ vt))[:, None, None]
    corrected = u @ vt
    delta = np.einsum("nij,nkj->nik", corrected, c2w_raw[:, :3, :3]).astype(np.float32)
    centers = c2w_raw[:, :3, 3]  # rotate the world points about the camera center, not the origin
    c2w_raw = c2w_raw.copy()
    c2w_raw[:, :3, :3] = corrected
    points = np.einsum("nij,nhwj->nhwi", delta, points - centers[:, None, None]) + centers[:, None, None]
    return c2w_raw, points


def _native_intrinsics(K, hw, source):
    native = K.copy()
    # OpenCV resize uses pixel-center mapping: u_native=(u_inference+0.5)*scale-0.5.
    for axis, scale in enumerate((source["width"] / hw[1], source["height"] / hw[0])):
        native[:, axis, :] *= scale
        native[:, axis, 2] += 0.5 * (scale - 1)
    return native


def _save_cameras(folder, c2w, intrinsics, source, hw, metric_scale, geometry):
    cameras = dict(c2w=c2w,
                   intrinsics=intrinsics, intrinsics_native=_native_intrinsics(intrinsics, hw, source),
                   frame_indices=np.arange(len(c2w), dtype=np.int32),
                   timestamps=np.arange(len(c2w), dtype=np.float64) / source["fps"],
                   fps=np.float64(source["fps"]),
                   inference_hw=np.array(hw), native_hw=np.array([source["height"], source["width"]]),
                   metric_scale=np.float32(metric_scale),
                   coordinate_system=np.array("OpenCV: x right, y down, z forward; c2w camera-to-world"))
    with (folder / "cameras.npz.tmp").open("wb") as stream:
        np.savez_compressed(stream, **cameras)
    (folder / "cameras.npz.tmp").replace(folder / "cameras.npz")


def _chunk_plan(n, chunks):
    # Windows of `length` frames overlapping by `overlap`; the length is re-derived with the
    # overlap counted in so the window count stays near `chunks`.
    length = max(10, -(-n // chunks))
    for _ in range(5):
        overlap = max(2, min(length // 4, length - 1))
        want = max(10, -(-(n + overlap * (chunks - 1)) // chunks))
        if want == length:
            break
        length = want
    overlap = max(2, min(length // 4, length - 1))
    windows = []
    start = 0
    while start < n:
        end = min(start + length, n)
        windows.append((start, end))
        if end == n:
            break
        start = end - overlap
    return windows


def _stitch_transform(world_c2w, chunk_c2w, overlap):
    # Rigid transform taking the chunk's world frame into the stitched one, averaged over
    # the overlap frames' camera poses.
    r = world_c2w[overlap, :3, :3] @ chunk_c2w[:len(overlap), :3, :3].transpose(0, 2, 1)
    u, _, vt = np.linalg.svd(r.mean(0))
    u *= np.sign(np.linalg.det(u @ vt))
    rot = u @ vt
    t = (world_c2w[overlap, :3, 3] - np.einsum('ij,nj->ni', rot,
                                               chunk_c2w[:len(overlap), :3, 3])).mean(0)
    return rot, t


def _infer_chunked(args, video, folder, resources, source, chunks, interrupt, start):
    hw = _choose_resize_hw_from_pixel_limit(source["height"], source["width"], args.pixel_limit, 14)
    n = source["num_frames"]
    rgb = decode(video, hw, n)
    windows = _chunk_plan(n, chunks)
    print(f"Chunked inference: {n} frames at {hw[1]}x{hw[0]} in {len(windows)} windows "
          f"({', '.join(f'{begin}-{end}' for begin, end in windows)})", flush=True)
    depth = np.empty((n, *hw), np.float32)
    confidence = np.empty((n, *hw), np.float32)
    points = np.empty((n, *hw, 3), np.float32)
    c2w = np.empty((n, 4, 4), np.float32)
    intrinsics = np.empty((n, 3, 3), np.float32)
    metric_scale = None
    peak_gib = 0.0
    tick = time.monotonic()
    for window, (begin, end) in enumerate(windows):
        if interrupt:
            interrupt()
        torch.cuda.reset_peak_memory_stats(args.device)
        images = torch.from_numpy(rgb[begin:end]).permute(0, 3, 1, 2).unsqueeze(0).to(args.device, dtype=torch.float32) / 255
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            pred = resources.model(imgs=images, with_prior=False, head_chunk_size=args.head_chunk_size)
        torch.cuda.synchronize(args.device)
        peak_gib = max(peak_gib, torch.cuda.max_memory_allocated(args.device) / 2**30)
        with torch.inference_mode():
            K = recover_intrinsic_from_rays_d(pred["rays"][0].float(), force_center_principal_point=True).cpu().numpy()
            if metric_scale is None:
                metric_scale = float(pred["metric"].float().cpu())
        chunk_c2w, chunk_points = _corrected_world(pred["camera_poses"][0].float().cpu().numpy(),
                                                   pred["points"][0].float().cpu().numpy())
        chunk_depth = pred["local_points"][0, ..., 2].float().cpu().numpy()
        chunk_conf = pred["conf"][0, ..., 0].sigmoid().float().cpu().numpy()
        del pred, images
        if window:
            prev_end = windows[window - 1][1]
            rot, t = _stitch_transform(c2w, chunk_c2w, np.arange(begin, prev_end))
            chunk_c2w[:, :3, :3] = rot @ chunk_c2w[:, :3, :3]
            chunk_c2w[:, :3, 3] = np.einsum('ij,nj->ni', rot, chunk_c2w[:, :3, 3]) + t
            chunk_points = np.einsum('ij,nhwj->nhwi', rot, chunk_points) + t
        for array in (chunk_depth, chunk_conf, chunk_points):
            if not np.isfinite(array).all():
                raise ValueError(f"Non-finite Pi3X output in window {begin}-{end}")
        # Frames are owned by the first window that predicts them; the overlap frames only anchor the stitch.
        own = begin if window == 0 else windows[window - 1][1]
        depth[own:end] = chunk_depth[own - begin:]
        confidence[own:end] = chunk_conf[own - begin:]
        points[own:end] = chunk_points[own - begin:]
        c2w[own:end] = chunk_c2w[own - begin:]
        intrinsics[own:end] = K[own - begin:]
        resources.release_temporaries()
    inference_seconds = time.monotonic() - tick
    print(f"Inference finished: {inference_seconds:.1f}s, peak {peak_gib:.1f} GiB", flush=True)
    for name, array in (("depth", depth), ("confidence", confidence), ("points", points)):
        save_array(folder / f"{name}.npy", array)
    geometry = ("Overlapping world frames stitched through shared-frame camera poses; "
                "model-estimated metric scale; no external calibration or Body4D alignment")
    _save_cameras(folder, c2w, intrinsics, source, hw, metric_scale, geometry)
    return dict(inference_hw=list(hw), inference_seconds=round(inference_seconds, 3),
                inference_and_save_seconds=round(time.monotonic() - start, 3), peak_gpu_gib=peak_gib,
                torch_version=torch.__version__, gpu=torch.cuda.get_device_name(args.device),
                metric_scale=metric_scale, windows=[list(w) for w in windows],
                geometry=geometry,
                intrinsics_description="Per-frame centered pinhole fit to predicted rays, approximate; points.npy preserves exact predicted geometry",
                rgb_resize="OpenCV INTER_LINEAR, all source frames, no crop")


def infer(args, video, folder, resources, source, chunks=1, interrupt=None):
    resources.initialize()
    start = time.monotonic()
    if chunks > 1:
        return _infer_chunked(args, video, folder, resources, source, chunks, interrupt, start)
    hw = _choose_resize_hw_from_pixel_limit(source["height"], source["width"], args.pixel_limit, 14)
    rgb = decode(video, hw, source["num_frames"])
    images = torch.from_numpy(rgb).permute(0, 3, 1, 2).unsqueeze(0).to(args.device, dtype=torch.float32) / 255
    torch.cuda.reset_peak_memory_stats(args.device)
    print(f"Joint inference: {len(rgb)} frames at {hw[1]}x{hw[0]}", flush=True)
    tick = time.monotonic()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        pred = resources.model(imgs=images, with_prior=False, head_chunk_size=args.head_chunk_size)
    torch.cuda.synchronize(args.device)
    inference_seconds = time.monotonic() - tick
    peak_gib = torch.cuda.max_memory_allocated(args.device) / 2**30
    print(f"Inference finished: {inference_seconds:.1f}s, peak {peak_gib:.1f} GiB", flush=True)
    with torch.inference_mode():
        K = recover_intrinsic_from_rays_d(pred["rays"][0].float(), force_center_principal_point=True).cpu().numpy()
        metric_scale = float(pred["metric"].float().cpu())
    c2w, corrected_points = _corrected_world(pred["camera_poses"][0].float().cpu().numpy(),
                                             pred["points"][0].float().cpu().numpy())
    for name, array in (("depth", pred["local_points"][0, ..., 2].float().cpu().numpy()),
                        ("confidence", pred["conf"][0, ..., 0].sigmoid().float().cpu().numpy()),
                        ("points", corrected_points)):
        if not np.isfinite(array).all():
            raise ValueError(f"Non-finite Pi3X {name}")
        save_array(folder / f"{name}.npy", array)
    geometry = "Per-video world frame, model-estimated metric scale; no external calibration or Body4D alignment"
    _save_cameras(folder, c2w, K, source, hw, metric_scale, geometry)
    return dict(inference_hw=list(hw), inference_seconds=round(inference_seconds, 3),
                inference_and_save_seconds=round(time.monotonic() - start, 3), peak_gpu_gib=peak_gib,
                torch_version=torch.__version__, gpu=torch.cuda.get_device_name(args.device),
                metric_scale=metric_scale,
                geometry=geometry,
                intrinsics_description="Per-frame centered pinhole fit to predicted rays, approximate; points.npy preserves exact predicted geometry",
                rgb_resize="OpenCV INTER_LINEAR, all source frames, no crop")


PLY_DTYPE = np.dtype([(k, "<f4") for k in ("x", "y", "z")] +
                     [(k, "u1") for k in ("red", "green", "blue")] +
                     [("frame_index", "<i4"), ("confidence", "<f4")])


def cloud_mask(depth, confidence, threshold):
    # Suppress depth discontinuities on both sides, with a 3% relative jump threshold.
    edge = np.zeros(depth.shape, dtype=bool)
    for axis in (0, 1):
        a, b = [slice(None)] * 2, [slice(None)] * 2
        a[axis], b[axis] = slice(None, -1), slice(1, None)
        a, b = tuple(a), tuple(b)
        jump = abs(depth[a] - depth[b]) > 0.03 * np.minimum(depth[a], depth[b])
        edge[a] |= jump
        edge[b] |= jump
    return np.isfinite(depth) & (depth > 0) & (confidence >= threshold) & ~edge


def export(args, video, folder):
    depth = np.load(folder / "depth.npy", mmap_mode="r")
    confidence = np.load(folder / "confidence.npy", mmap_mode="r")
    points = np.load(folder / "points.npy", mmap_mode="r")
    rgb = decode(video, depth.shape[1:], len(depth))
    rng = np.random.default_rng(0)
    rows = []
    budget = args.max_cloud_points // len(depth)
    for index in range(len(depth)):
        valid = np.flatnonzero(cloud_mask(depth[index], confidence[index], args.confidence_threshold))
        count = min(len(valid), budget + int(index < args.max_cloud_points % len(depth)))
        chosen = rng.choice(valid, count, replace=False)
        row = np.empty(count, dtype=PLY_DTYPE)
        xyz = points[index].reshape(-1, 3)[chosen]
        colors = rgb[index].reshape(-1, 3)[chosen]
        for axis, key in enumerate(("x", "y", "z")):
            row[key] = xyz[:, axis]
        for axis, key in enumerate(("red", "green", "blue")):
            row[key] = colors[:, axis]
        row["frame_index"] = index
        row["confidence"] = confidence[index].ravel()[chosen]
        rows.append(row)
    vertices = np.concatenate(rows)
    if not len(vertices):
        raise ValueError("No valid scene points at the requested confidence threshold")
    header = ("ply\nformat binary_little_endian 1.0\n"
              "comment Accumulated across time; frame_index identifies the source frame\n"
              f"element vertex {len(vertices)}\n"
              "property float x\nproperty float y\nproperty float z\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\n"
              "property int frame_index\nproperty float confidence\nend_header\n")
    with (folder / "scene.ply.tmp").open("wb") as stream:
        stream.write(header.encode())
        vertices.tofile(stream)
    (folder / "scene.ply.tmp").replace(folder / "scene.ply")
    # Four RGB/depth pairs for quick visual inspection, one shared depth color range.
    indices = np.linspace(0, len(depth) - 1, 4, dtype=int)
    lo, hi = np.percentile(depth[indices], [2, 98])
    panels = []
    for index in indices:
        normalized = np.clip((depth[index] - lo) / max(hi - lo, 1e-6), 0, 1)
        colored = cv2.applyColorMap(np.uint8(normalized * 255), cv2.COLORMAP_TURBO)
        panel = np.hstack((cv2.cvtColor(rgb[index], cv2.COLOR_RGB2BGR), colored))
        cv2.putText(panel, f"frame {index} | depth {lo:.2f}..{hi:.2f} (near blue, far red)",
                    (12, 24), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 2)
        panels.append(panel)
    if not cv2.imwrite(str(folder / "depth_preview.jpg"), np.vstack(panels)):
        raise RuntimeError("Failed to write depth preview")


def verify(folder, source):
    depth = np.load(folder / "depth.npy", mmap_mode="r")
    conf = np.load(folder / "confidence.npy", mmap_mode="r")
    points = np.load(folder / "points.npy", mmap_mode="r")
    n, h, w = depth.shape
    if n != source["num_frames"] or conf.shape != depth.shape or points.shape != (*depth.shape, 3):
        raise ValueError("Export frame counts or array shapes do not match")
    for name, data in (("depth", depth), ("confidence", conf), ("points", points)):
        if data.dtype != np.float32 or any(not np.isfinite(frame).all() for frame in data):
            raise ValueError(f"Invalid {name} values/dtype")
    if depth.min() <= 0 or conf.min() < 0 or conf.max() > 1:
        raise ValueError("Depth must be positive and confidence must be in [0,1]")
    with np.load(folder / "cameras.npz", allow_pickle=False) as cams:
        poses = cams["c2w"]
        if poses.shape != (n, 4, 4) or not np.isfinite(poses).all():
            raise ValueError("Invalid camera poses")
        if not np.array_equal(cams["frame_indices"], np.arange(n)):
            raise ValueError("Frame indices changed")
        if abs(float(cams["fps"]) - source["fps"]) > 1e-5:
            raise ValueError("Frame rate changed")
        if not np.allclose(cams["timestamps"], np.arange(n) / source["fps"]):
            raise ValueError("Incorrect timestamps")
        if not np.array_equal(cams["inference_hw"], [h, w]):
            raise ValueError("Camera/image dimensions differ")
        for key in ("intrinsics", "intrinsics_native"):
            K = cams[key]
            if K.shape != (n, 3, 3) or not np.isfinite(K).all() or (K[:, (0, 1), (0, 1)] <= 0).any():
                raise ValueError(f"Invalid {key}")
        rotation = poses[:, :3, :3]
        if not np.allclose(rotation.transpose(0, 2, 1) @ rotation, np.eye(3), atol=1e-4):
            raise ValueError("Camera rotations are not orthonormal")
        if not np.allclose(np.linalg.det(rotation), 1, atol=1e-4) or not np.allclose(poses[:, 3], [0, 0, 0, 1]):
            raise ValueError("Invalid rigid camera transforms")
        # Numeric invariant independent of approximate pinhole K: camera-space world Z equals depth.
        sampled = points[:, ::31, ::31] - poses[:, None, None, :3, 3]
        z = np.einsum("nhwj,nj->nhw", sampled, rotation[:, :, 2])
        if not np.allclose(z, depth[:, ::31, ::31], rtol=1e-4, atol=1e-4):
            raise ValueError("Saved depth, point maps and c2w are inconsistent")
    with (folder / "scene.ply").open("rb") as stream:
        count = None
        for _ in range(30):
            line = stream.readline().decode("ascii").strip()
            if line.startswith("element vertex "):
                count = int(line.split()[-1])
            if line == "end_header":
                break
        else:
            raise ValueError("Invalid PLY header")
        if not count or (folder / "scene.ply").stat().st_size != stream.tell() + count * PLY_DTYPE.itemsize:
            raise ValueError("Truncated or empty PLY")
    if cv2.imread(str(folder / "depth_preview.jpg")) is None:
        raise ValueError("Missing/corrupt depth preview")
    return dict(num_frames=n, fps=source["fps"], inference_hw=[h, w], cloud_points=count,
                output_bytes=sum((folder / p).stat().st_size for p in
                                 ("depth.npy", "confidence.npy", "points.npy", "cameras.npz", "scene.ply", "depth_preview.jpg")))

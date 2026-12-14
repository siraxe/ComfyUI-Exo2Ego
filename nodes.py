"""Exo2Ego nodes: third-person video -> prepared H3 conditioning bundle -> first-person video.

Exo2EgoPrepare stages the input frames as source.mp4, writes sample.json and runs the
vendored body/scene/camera/render/vae reconstruction stages in-process, handing the
prepared folder to Exo2EgoEncode through the options output. Encode runs the qwen and
validate stages (optionally re-encoding a replacement prompt or encoder) and emits the
manifest as native H3 conditioning (precomputed Qwen states + aligned reference latents)
and an empty AV latent, so the generation runs on core samplers.
"""

import gc
import hashlib
import math
import sys
import time
import types
from pathlib import Path

import torch
import folder_paths
import comfy.model_management
import comfy.utils
from comfy_api.latest import io

# The vendored stages take advisory fcntl locks; Windows has no fcntl and nothing
# here runs concurrent writers, so a no-op module stands in.
if sys.platform == 'win32' and 'fcntl' not in sys.modules:
    fcntl_shim = types.ModuleType('fcntl')
    fcntl_shim.LOCK_SH, fcntl_shim.LOCK_EX, fcntl_shim.LOCK_NB, fcntl_shim.LOCK_UN = 1, 2, 4, 8
    fcntl_shim.flock = lambda fd, op: None
    sys.modules['fcntl'] = fcntl_shim

Exo2EgoOptions = io.Custom("EXO2EGO_OPTIONS")


def _video_name(video):
    sample = video[::max(1, video.shape[0] // 16)].cpu().numpy()
    digest = hashlib.sha256(sample.tobytes() + str(tuple(video.shape)).encode()).hexdigest()[:16]
    return 'exo2ego_' + digest


def _loader_path(value):
    """The safetensors file a core loader opened for a MODEL/CLIP/VAE, when addressable."""
    patcher = getattr(value, 'patcher', value)
    init = patcher.cached_patcher_init
    if init is None:
        return None
    first = init[1][0]
    return Path(first[0] if isinstance(first, (list, tuple)) else first)


def _frames_image(path):
    from casual_exo2ego.stages import decode_video
    return torch.from_numpy(decode_video(path)).float().div_(255)


def _clear_gpu():
    """Free a previous queued run's models plus the blocks this process cached. The
    vendored stages allocate through torch directly, so ComfyUI's model accounting
    never evicts anything for them and back-to-back runs OOM on the resident
    generation weights."""
    comfy.model_management.unload_all_models()
    comfy.model_management.soft_empty_cache(force=True)


def _run_stages(folder, names, *, offload=None, prompt=None, clip=None, ref_images=None, vae=None,
                scene_chunks=1, pi3x_mp=None):
    """Run the named pipeline stages with receipt caching. Receipts of stages before the
    first named one chain their outputs into the identity, so Encode receipts match the
    historical single-node runs and completed stages never re-run."""
    from casual_exo2ego.common import read, write, sha, resolve, matches_identity, digest, code_identity
    from casual_exo2ego import pipeline, stages

    dependencies = {'source.mp4': sha(folder / 'source.mp4')}
    for stage in pipeline.STAGES[:pipeline.STAGES.index(names[0])]:
        receipt = folder / 'stages' / '{}.json'.format(stage)
        old = read(receipt) if receipt.is_file() else None
        if old:
            dependencies.update(old['outputs'])
    _clear_gpu()
    progress = comfy.utils.ProgressBar(len(names))
    # Stage loops raise through this hook when the user stops; an interrupted stage
    # writes no receipt, so the next run resumes from the last completed one.
    stages.interrupt_check = comfy.model_management.throw_exception_if_processing_interrupted
    try:
        for index, stage in enumerate(names):
            comfy.model_management.throw_exception_if_processing_interrupted()
            # The stages were written to run in separate processes; body's SAM3 path
            # enables matmul TF32 globally, and the fp32-sensitive scene/camera stages
            # expect PyTorch's default (off) in their own process.
            torch.backends.cuda.matmul.allow_tf32 = False
            receipt = folder / 'stages' / '{}.json'.format(stage)
            stage_key = dict(config=read(folder / 'sample.json'), stage=stage,
                             dependencies=dependencies, implementation=code_identity())
            if stage == 'qwen':
                # a changed prompt, encoder or reference image only re-encodes: the qwen receipt identity carries them
                if offload:
                    stage_key['cpu_offload'] = True
                if prompt:
                    stage_key['prompt'] = prompt
                if clip is not None:
                    stage_key['clip'] = str(_loader_path(clip) or '')
                if ref_images:
                    stage_key['ref_images'] = [sha(p) for p in ref_images]
            if stage == 'vae' and vae is not None:
                # a different VAE file re-encodes the reference latents
                vae_path = _loader_path(vae)
                if vae_path is None:
                    raise ValueError('The vae input needs a VAE loaded from a checkpoint file')
                stage_key['vae'] = str(vae_path)
            budget = None if pi3x_mp is None else int(round(pi3x_mp * 1e6))
            if stage == 'scene' and scene_chunks > 1:
                stage_key['scene_chunks'] = scene_chunks
            if stage == 'scene' and budget not in (None, 255000):
                stage_key['pi3x_mp'] = budget
            old = read(receipt) if receipt.is_file() else None
            if old and matches_identity(old, digest(stage_key)) and all(
                    resolve(folder, p).is_file() and sha(resolve(folder, p)) == h for p, h in old['outputs'].items()):
                outputs = old['outputs']
            else:
                receipt.unlink(missing_ok=True)
                began = time.monotonic()
                run = getattr(stages, stage)
                if stage == 'qwen':
                    original_model = stages.model
                    clip_path = _loader_path(clip) if clip is not None else None
                    if clip_path is not None:
                        stages.model = lambda name: clip_path
                    try:
                        paths = run(folder, cpu_offload=offload, prompt=prompt or None,
                                    ref_images=ref_images or ())
                    finally:
                        stages.model = original_model
                elif stage == 'vae' and vae is not None:
                    paths = run(folder, checkpoint=vae_path)
                elif stage == 'scene':
                    kwargs = {}
                    if scene_chunks > 1:
                        kwargs['chunks'] = scene_chunks
                    if budget not in (None, 255000):
                        kwargs['pixel_limit'] = budget
                    paths = run(folder, **kwargs)
                else:
                    paths = run(folder)
                outputs = {p: sha(resolve(folder, p)) for p in paths}
                write(receipt, dict(identity=digest(stage_key), outputs=outputs, seconds=time.monotonic() - began))
                # The stage dropped its Resources local on return; a collection pass
                # frees the models it cached and empty_cache returns the VRAM before
                # the next stage loads (soft_empty_cache alone never collects).
                gc.collect()
                comfy.model_management.soft_empty_cache(force=True)
            progress.update_absolute(index + 1)
            dependencies.update(outputs)
    finally:
        stages.interrupt_check = lambda: None
        comfy.model_management.soft_empty_cache(force=True)


class Exo2EgoPrepare(io.ComfyNode):
    """Stage a source window through the reconstruction stages."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="Exo2EgoPrepare",
            display_name="Exo2Ego Prepare",
            category="exo2ego",
            description="Run the body, scene, camera, render and vae stages on a third-person video window. Exo2Ego Encode turns the prepared folder into sampler conditioning.",
            inputs=[
                io.Image.Input("video", tooltip="Source frames of a third-person video, e.g. from VHS LoadVideo."),
                io.Int.Input("person_id", default=1, min=1, max=3, tooltip="Whose first-person view to generate. The camera stage lists the available ids when the pick is missing."),
                io.Mask.Input("person_mask", optional=True,
                              tooltip="Manual person pick: a mask over exactly one person on the window's first frame (e.g. LoadImage that frame, use Open in MaskEditor, connect its mask). Replaces auto-detection - the mask's bounding box seeds the tracker directly and the masked person becomes person_id."),
                io.Int.Input("start_frame", default=0, min=0, tooltip="First frame of the window in the input video; only [start_frame, start_frame + frames) is staged and reconstructed."),
                io.Int.Input("frames", default=39, min=22, max=600, step=17, tooltip="Window length, snapped to the model's 17n+5 grid (22-600)."),
                io.Int.Input("width", default=640, min=64, step=64, tooltip="Output width; any multiple of 64 px."),
                io.Int.Input("height", default=640, min=64, step=64, tooltip="Output height; any multiple of 64 px."),
                io.Float.Input("ego_fov", default=100.0, min=1.0, max=179.0, tooltip="Horizontal ego field of view in degrees."),
                io.Float.Input("scale_down_mp", default=0.0, min=0.0, max=4.0, step=0.1,
                               tooltip="Target megapixels for the body stage's tracking resolution (SAM2 masks, MoGe FOV, Body4D fitting). 0 = the reference 1920-long-side default (~2-4 MP). Lower values are faster; geometry flows through the intrinsics, so results map back to the output size automatically."),
                io.Int.Input("scene_chunks", default=1, min=1, max=16, step=1,
                             tooltip="Split the scene stage's joint multi-view inference into roughly this many overlapping windows to cap its VRAM (each window's peak scales with its frame count). 1 = the reference single joint pass. Windows are stitched through their shared frames' camera poses, so outputs differ slightly from a joint pass, and changing this re-runs the scene stage and everything after it."),
                io.Float.Input("pi3x_mp", default=0.255, min=0.02, max=4.0, step=0.005,
                               tooltip="Pixel budget for the scene stage's Pi3X reconstruction, in megapixels per frame. 0.255 = the reference budget (378x574 at 16:9); the frame snaps down to the model's patch grid (multiples of 14) under the budget and is never upscaled. Higher values give finer depth/points but scale VRAM roughly with the pixel count - use scene_chunks to cap it. Changing this re-runs the scene stage and everything after it."),
                io.String.Input("data_root", default="", tooltip="Intermediates live under <data_root>/<video name>/<selection>. Empty uses ComfyUI output/exo2ego."),
                io.Vae.Input("vae",
                             tooltip="MiniMax H3 video VAE loader (fp16 or int8). Its encoder runs the vae stage on the rendered references; the same VAE encodes reference images in Exo2Ego Encode."),
                io.Boolean.Input("estimate_fov", default=True,
                                 tooltip="Estimate per-frame focal lengths with the MoGe-2 FOV estimator in the body stage. Off skips it entirely; the body fitting then uses SAM-3D-Body's default FOV (focal = image diagonal)."),
            ],
            outputs=[
                Exo2EgoOptions.Output("options", tooltip="Prepared folder, consumed by Exo2Ego Encode."),
                io.Image.Output("prior", tooltip="Projected ego view of the source."),
                io.Image.Output("body4d", tooltip="Body4D render of the selected person."),
                io.Image.Output("lattice", tooltip="Lattice grid anchored at the first selected frame."),
                io.Image.Output("exo", tooltip="The selected source window."),
            ],
        )

    @classmethod
    def execute(cls, video, person_id, start_frame, frames, width, height, ego_fov, scale_down_mp, scene_chunks, pi3x_mp, data_root, vae, person_mask=None, estimate_fov=True):
        from casual_exo2ego.common import ROOT, read, write, sha
        from casual_exo2ego import pipeline
        from casual_exo2ego.resolution import output_dimensions
        from EgoX.datasets.davis.video import video_writer

        preset = read(ROOT / 'native' / 'inference.json')
        fps = preset['fps']

        frames = pipeline.choose_window(video.shape[0], start_frame,
                                        min(600, max(22, 17 * ((frames - 5) // 17) + 5)), max_frames=600)
        size = output_dimensions((width, height))
        size_key = str(size[0]) if size[0] == size[1] else '{}x{}'.format(*size)
        output_size = size[0] if size[0] == size[1] else list(size)
        if not 0 < ego_fov < 180:
            raise ValueError('FOV must be between 0 and 180 degrees')
        seed_box = None
        if person_mask is not None:
            mask = person_mask[0] if person_mask.dim() == 3 else person_mask
            ys, xs = torch.where(mask > 0.5)
            if not len(ys):
                raise ValueError('Empty person mask: paint over exactly one person on the first frame of the window')
            mask_h, mask_w = mask.shape
            seed_box = [round(float(v), 3) for v in (xs.min() / mask_w, ys.min() / mask_h,
                                                     (xs.max() + 1) / mask_w, (ys.max() + 1) / mask_h)]

        # Stage outputs are window-specific, so each selection gets its own folder under the video.
        slug = 'p{}_f{}'.format(person_id, frames)
        if start_frame:
            slug += '_s{}'.format(start_frame)
        slug += '_w'
        if not estimate_fov:
            slug += '_nofov'
        if seed_box is not None:
            slug += '_m{}-{}-{}-{}'.format(*(int(round(v * 1000)) for v in seed_box))
        if scale_down_mp > 0:
            slug += '_mp{}'.format(round(scale_down_mp, 2))
        slug += '_' + size_key
        if ego_fov != 100:
            slug += '_fov{}'.format(int(ego_fov))
        name = _video_name(video)
        if data_root:
            folder = Path(data_root).resolve() / name / slug
        else:
            folder = Path(folder_paths.get_output_directory()) / 'exo2ego' / name / slug
        folder.mkdir(parents=True, exist_ok=True)

        source = folder / 'source.mp4'
        if not source.is_file():
            window = video[start_frame:start_frame + frames]
            with video_writer(source, (video.shape[1], video.shape[2]), fps, crf=0) as write_frame:
                for frame in (window * 255).round().clamp(0, 255).to(torch.uint8).cpu().numpy():
                    write_frame(frame)

        plan = folder / 'sample.json'
        # Only the window is staged, so the stages read it from frame 0; the selection's
        # original start stays in the folder slug.
        config = dict(schema='casual_exo2ego_sample_v1', name=name, track=person_id, start_frame=0,
                      frames=frames, fps=fps, source=pipeline.probe(source), source_sha256=sha(source),
                      recipe='davis_{}_hands_first_frame_v1'.format(size_key))
        if output_size != 640:
            config['output_size'] = output_size
        if ego_fov != 100:
            config['ego_fov_degrees'] = ego_fov
        if seed_box is not None:
            config['seed_box'] = seed_box
        if scale_down_mp > 0:
            config['scale_down_mp'] = round(scale_down_mp, 2)
        if not estimate_fov:
            config['estimate_fov'] = False
        if plan.is_file() and read(plan) != config:
            raise ValueError('Input, selection or code changed: choose a new data root ({})'.format(folder))
        write(plan, config)

        _run_stages(folder, pipeline.STAGES[:pipeline.STAGES.index('qwen')], vae=vae,
                    scene_chunks=scene_chunks, pi3x_mp=pi3x_mp)

        renders = [_frames_image(folder / 'renders' / '{}.mp4'.format(role))
                   for role in ('prior', 'body4d', 'lattice', 'exo')]
        return io.NodeOutput({'folder': str(folder), 'vae': vae}, *renders)


# The default video drop of the CodecOPSD app (its inference/demo/settings.py): linear in the output area,
# 66 % at 480 x 832, 70 % at 768 x 1344.
_VIDEO_DROP, _VIDEO_DROP_LOW = 0.70, 0.66
_DROP_AREA_LOW, _DROP_AREA_HIGH, _DROP_AREA_MIN = 480 * 832, 768 * 1344, 320 * 576

CODEC_PRUNING = ["default", "priority", "threshold", "off"]


def _video_drop_default(height, width):
    t = (min(max(height * width, _DROP_AREA_MIN), _DROP_AREA_HIGH) - _DROP_AREA_LOW) / (_DROP_AREA_HIGH - _DROP_AREA_LOW)
    return _VIDEO_DROP_LOW * (1 - t) + _VIDEO_DROP * t


class Exo2EgoCodecOPSD(io.ComfyNode):
    """CodecOPSD codec pruning on a prepared bundle's references."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="Exo2EgoCodecOPSD",
            display_name="Exo2Ego CodecOPSD",
            category="exo2ego",
            description="Add CodecOPSD codec pruning to a prepared bundle: Exo2Ego Encode runs the codec over the "
                        "rendered references and drops the redundant reference token rows before the DiT. Use the "
                        "CodecOPSD LoRA node on the model - its drop wrapper reads the keep masks from the "
                        "conditioning and its LoRA runs on the kept rows. Off passes the options through unchanged.",
            inputs=[
                Exo2EgoOptions.Input("options"),
                io.Combo.Input("codec_pruning", options=CODEC_PRUNING, default="default",
                               tooltip="default: drop 66 % of each reference at 480p (70 % at 768p),\n"
                                       "  or more where the codec finds more redundancy\n"
                                       "priority: drop exactly the drop rate of each reference\n"
                                       "threshold: drop what the codec finds redundant\n"
                                       "off: keep every token"),
                io.Int.Input("drop_rate", display_name="drop rate (%)", default=66, min=5, max=95, step=1,
                             tooltip="Percent of each reference dropped (priority only)"),
            ],
            outputs=[Exo2EgoOptions.Output("options", tooltip="The prepared options with the CodecOPSD settings, for Exo2Ego Encode.")],
        )

    @classmethod
    def execute(cls, options, codec_pruning, drop_rate):
        return io.NodeOutput(dict(options, codecopsd={'codec_pruning': codec_pruning, 'drop_rate': int(drop_rate)}))


class Exo2EgoEncode(io.ComfyNode):
    """Turn a prepared folder into native H3 conditioning for the samplers."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="Exo2EgoEncode",
            display_name="Exo2Ego Encode",
            category="exo2ego",
            description="Run the qwen and validate stages on a prepared folder and emit native H3 conditioning: cached Qwen states plus aligned reference latents. Changing the prompt or encoder re-runs only these stages. Reference images add DiT-side visual conditioning rows on top of the prepared bundle. An Exo2Ego CodecOPSD node in the options path adds keep masks that prune the bundle's reference rows (use the CodecOPSD LoRA node on the model).",
            inputs=[
                Exo2EgoOptions.Input("options"),
                io.Combo.Input("cpu_offload", options=["default", "true", "false"], default="default", tooltip="Stream the Qwen blocks from host RAM. 'default' follows native/inference.json."),
                io.String.Input("prompt", default="", optional=True, multiline=True, dynamic_prompts=True,
                                tooltip="Replacement prompt for the Qwen encoding of the exo view. Empty uses the reference prompt from native/inference.json. Reference images are named Picture 1..N in prompt order."),
                io.Clip.Input("clip", optional=True, tooltip="Optional Qwen3-VL encoder file for the qwen stage. Empty uses the bundled weights/h3 checkpoint."),
                io.Autogrow.Input("ref_images", optional=True,
                                  template=io.Autogrow.TemplatePrefix(
                                      input=io.Image.Input("ref_image", tooltip="Reference image, shown to the text encoder as Picture N and encoded as a DiT reference block with the VAE connected to Exo2Ego Prepare (downscaled to the generation's pixel area)."),
                                      prefix="ref_image_", min=0, max=9)),
                io.Float.Input("latent_w_mult", default=1.0, min=0.25, max=4.0, step=0.05,
                               tooltip="Scale of the empty generation latent's width relative to the prepared bundle - the references stay as prepared and are mapped onto the scaled canvas proportionally, so this changes only the output size. Sides snap to multiples of 32 px; the frame count stays on the prepared window."),
                io.Float.Input("latent_h_mult", default=1.0, min=0.25, max=4.0, step=0.05,
                               tooltip="Scale of the empty generation latent's height relative to the prepared bundle - see latent_w_mult."),
            ],
            outputs=[
                io.Conditioning.Output("positive", tooltip="Qwen states and H3 reference conditioning for the bundle."),
                io.Latent.Output("latent", tooltip="Empty MiniMax H3 AV latent of the target window."),
            ],
        )

    @classmethod
    def execute(cls, options, cpu_offload, prompt, clip, ref_images=None, latent_w_mult=1.0, latent_h_mult=1.0):
        from casual_exo2ego.common import read
        from casual_exo2ego import pipeline
        from casual_exo2ego.stages import conditioning_sizes as _conditioning_sizes

        folder = Path(options['folder'])
        offload = {'default': None, 'true': True, 'false': False}[cpu_offload]
        config = read(folder / 'sample.json')
        w_px, h_px = _conditioning_sizes(config)['prior']
        _clear_gpu()  # Prepare may be cached; don't encode refs next to a resident generation model
        blocks, ref_paths = _image_refs(folder, ref_images, options.get('vae'), w_px, h_px)
        _run_stages(folder, pipeline.STAGES[pipeline.STAGES.index('qwen'):],
                    offload=offload, prompt=prompt, clip=clip, ref_images=ref_paths)
        item = read(folder / 'manifest.json')
        settings = options.get('codecopsd')
        keeps = _codecopsd_keeps(folder, config, item, settings) if settings and settings['codec_pruning'] != 'off' else None
        if keeps:
            kept = sum(int(k.sum()) for k in keeps.values())
            total = sum(int(k.numel()) for k in keeps.values())
            print('[Exo2Ego] CodecOPSD kept {}/{} reference tokens ({:.0%})'.format(kept, total, kept / total), flush=True)
        cond = _bundle_conditioning(folder, item, blocks, keeps)
        return io.NodeOutput(cond, _bundle_latent(item, latent_w_mult, latent_h_mult))


def _image_refs(folder, ref_images, vae, width, height):
    """Save reference images for the qwen stage's presentation and build their DiT ref
    blocks, downscaled to the generation's pixel area the way the core MiniMax H3
    Reference to Video node does."""
    from PIL import Image
    from comfy_extras.nodes_minimax_h3 import CANVAS_MULTIPLE, _resize

    blocks = []
    paths = []
    ref_dir = folder / 'refs'
    for name, img in sorted((ref_images or {}).items()):
        if img is None:
            continue
        if vae is None:
            raise ValueError('Reference images need a VAE connected to Exo2Ego Prepare')
        h, w = int(img.shape[1]), int(img.shape[2])
        scale = min(1.0, math.sqrt((width * height) / (w * h)))
        tw = max(CANVAS_MULTIPLE, round(w * scale / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
        th = max(CANVAS_MULTIPLE, round(h * scale / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
        resized = _resize(img[:1], tw, th, 'disabled')
        ref_dir.mkdir(exist_ok=True)
        path = ref_dir / '{}.png'.format(name)
        pixels = (resized[0].cpu().numpy() * 255).round().clip(0, 255).astype('uint8')
        Image.fromarray(pixels).save(path)
        paths.append(path)
        blocks.append({'kind': 'image', 'latent_h': th // 16, 'latent_w': tw // 16,
                       'latent': vae.encode(resized)})
    return blocks, paths


def _codecopsd_keeps(folder, config, item, settings):
    """CodecOPSD keep masks of the bundle's references: each render at its reference's pixel size (one token per
    32 x 32 px, the DiT's patch grid) goes through codec pruning, one bool keep per token row. Receipt-cached in
    the folder, so a prompt change (which re-runs this node) never re-runs the x264 encodes. The masks ride inside
    the conditioning's minimax_refs blocks; the CodecOPSD LoRA node's drop wrapper reads them from there."""
    import importlib.util
    from concurrent.futures import ThreadPoolExecutor

    import numpy as np
    from PIL import Image
    from safetensors import safe_open
    from safetensors.torch import save_file
    from casual_exo2ego.common import digest, matches_identity, read, sha, write
    from casual_exo2ego.stages import decode_video
    from codecopsd_lib.codec_pruning import codec as gazer

    if importlib.util.find_spec('codecopsd_codec') is None:
        raise RuntimeError('CodecOPSD needs the codec reader (package codecopsd-codec): run pip install -r '
                           'custom_nodes/ComfyUI-CodecOPSD/requirements.txt')

    roles = ['prior', 'exo'] + (['body4d'] if item['body_present'] else []) + ['lattice']
    renders = {role: folder / 'renders' / '{}.mp4'.format(role) for role in roles}
    identity = {'codecopsd': dict(settings), 'renders': {r: sha(p) for r, p in renders.items()},
                'latents': {r: sha(folder / 'cache' / '{}.safetensors'.format(r)) for r in roles}}
    receipt, keeps_path = folder / 'cache' / 'codecopsd.json', folder / 'cache' / 'codecopsd_keep.safetensors'
    old = read(receipt) if receipt.is_file() else None
    if old and matches_identity(old, digest(identity)) and keeps_path.is_file():
        with safe_open(str(keeps_path), framework='pt') as f:
            keys = set(f.keys())
            if all(role in keys for role in roles):
                return {role: f.get_tensor(role) for role in roles}

    pruning = settings['codec_pruning']
    size = config.get('output_size', 640)
    out_w, out_h = (size, size) if isinstance(size, int) else (size[0], size[1])
    drop, overrides = None, None
    if pruning == 'default':
        drop = _video_drop_default(out_h, out_w)
    elif pruning == 'priority':
        drop, overrides = settings['drop_rate'] / 100.0, {'video': {'select': 'exact'}}

    def condition(role):
        px = decode_video(renders[role])
        with safe_open(str(folder / 'cache' / '{}.safetensors'.format(role)), framework='pt') as f:
            _, t, latent_h, latent_w = f.get_slice('latents').get_shape()
        if (px.shape[2], px.shape[1]) != (latent_w * 16, latent_h * 16):
            px = np.stack([np.asarray(Image.fromarray(frame).resize((latent_w * 16, latent_h * 16),
                                                                     Image.Resampling.LANCZOS)) for frame in px])
        return torch.from_numpy(px[:(t - 2) // 5 * 17 + 5]).permute(0, 3, 1, 2)

    conds = {role: condition(role) for role in roles}
    # at most 3 x264 encodes at a time: each one already runs many threads (as the CodecOPSD node)
    pool = ThreadPoolExecutor(max(1, min(3, len(roles))), thread_name_prefix='exo2ego_gaze')
    futures = {role: gazer.submit_prune(pool, conds[role], 'video', gazer.MINIMAX_H3, drop, overrides=overrides)
               for role in roles}
    keeps = {role: future.result().keep.contiguous() for role, future in futures.items()}
    pool.shutdown(wait=True)
    keeps_path.parent.mkdir(exist_ok=True)
    save_file(keeps, str(keeps_path))
    write(receipt, dict(identity=digest(identity)))
    return keeps


def _bundle_conditioning(folder, item, extra_refs=(), keeps=None):
    """The prepared manifest as native H3 conditioning: cached Qwen states + tags, and the
    stage-computed latents as reference blocks (prior/body/lattice aligned to the target timeline)."""
    import node_helpers
    from safetensors.torch import load_file

    def latent(role):
        z = load_file(str(folder / 'cache' / '{}.safetensors'.format(role)))['latents']
        blk = dict(kind='video', latent_t=z.shape[1], latent_h=z.shape[2], latent_w=z.shape[3],
                   ref_audio_t=0, latent=z.unsqueeze(0))
        if keeps and role in keeps:
            blk['codecopsd'] = {'keep': keeps[role].reshape(-1), 'text_rows': None}
        return blk

    refs = [latent('prior')]
    refs[0]['aligned_to_target'] = True
    refs.append(latent('exo'))
    for role in ('body4d', 'lattice'):
        if role == 'body4d' and not item['body_present']:
            continue  # an absent body track masks out of the vendored pack; omitting the block is equivalent
        refs.append(latent(role))
        refs[-1]['aligned_to_target'] = True
        refs[-1]['spatially_aligned_to_target'] = True
        refs[-1]['token_bank'] = 1 if role == 'body4d' else 2
    refs.extend(extra_refs)

    text = load_file(str(folder / 'cache' / 'qwen.safetensors'))
    hidden = text['varlen_mmh3_hidden_states_bfloat16'].unsqueeze(0)
    cond = [[hidden, {}]]
    return node_helpers.conditioning_set_values(cond, {
        'minimax_token_tags': text['varlen_mmh3_token_tags_int64'].long(),
        'minimax_refs': refs,
    })


def _bundle_latent(item, latent_w_mult=1.0, latent_h_mult=1.0):
    from comfy_extras.nodes_minimax_h3 import CANVAS_MULTIPLE, _empty_av_latent
    _, _, latent_h, latent_w = item['output_shape']
    width = max(CANVAS_MULTIPLE, round(latent_w * 16 * latent_w_mult / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
    height = max(CANVAS_MULTIPLE, round(latent_h * 16 * latent_h_mult / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
    latent, _ = _empty_av_latent(width, height, item['frames'])
    return latent


def _ego_banks(path, strength, lora_name):
    """The ego adapter's token-bank LoRA blocks per DiT block, from a file converted with convert_ego_adapter.py."""
    import re

    from safetensors.torch import load_file

    weights = load_file(path, device=str(comfy.model_management.get_torch_device()))
    projections = {'attn.qkv_proj': 'qkv', 'attn.out_proj': 'out', 'mlp.fc1': 'fc1', 'mlp.fc2': 'fc2'}
    bank_ids = {'default': 0, 'body': 1, 'lattice': 2}
    blocks = {}
    for key in weights:
        match = re.fullmatch(r'(blocks\.\d+)\.(attn\.qkv_proj|attn\.out_proj|mlp\.fc1|mlp\.fc2)\.(default|body|lattice)_(down|up|scale)(?:\.weight)?', key)
        if match is None:
            raise ValueError('Unexpected ego adapter key: {}'.format(key))
        block, projection, bank, field = match.groups()
        slots = blocks.setdefault(int(block.split('.')[1]), {}).setdefault(projections[projection], [None] * 3)
        index = bank_ids[bank]
        down, up, scale = slots[index] or (None, None, None)
        value = weights[key]
        if field == 'down':
            slots[index] = (value, up, scale)
        elif field == 'up':
            slots[index] = (down, value, scale)
        else:
            slots[index] = (down, up, float(value) * strength)
    if any(state is None for block in blocks.values() for slot in block.values() for state in slot):
        raise ValueError('Incomplete ego adapter: {}'.format(lora_name))
    return blocks


class Exo2EgoEgoAdapter(io.ComfyNode):
    """Apply the token-routed ego adapter: body and lattice conditioning rows take their own LoRA banks."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="Exo2EgoEgoAdapter",
            display_name="Exo2Ego Ego Adapter",
            category="exo2ego",
            description="Load an ego adapter converted with convert_ego_adapter.py. Rows of the body4d and lattice references select their banks; all other rows use the default bank.",
            inputs=[
                io.Model.Input("model"),
                io.Combo.Input("lora_name", options=folder_paths.get_filename_list("loras")),
                io.Float.Input("strength", default=1.0, min=-4.0, max=4.0, step=0.01),
            ],
            outputs=[io.Model.Output()],
        )

    @classmethod
    def execute(cls, model, lora_name, strength):
        path = folder_paths.get_full_path("loras", lora_name)
        if path is None:
            raise ValueError('LoRA not found: {}'.format(lora_name))
        model = model.clone()
        model.model_options['transformer_options']['ego_adapter'] = _ego_banks(path, strength, lora_name)
        return io.NodeOutput(model)


class Exo2EgoCodecOPSDLoRA(io.ComfyNode):
    """The CodecOPSD LoRA and the ego adapter on the model together, with the CodecOPSD token drop."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="Exo2EgoCodecOPSDLoRA",
            display_name="Exo2Ego CodecOPSD LoRA",
            category="exo2ego",
            description="The CodecOPSD ref-row LoRA and the ego adapter on the same DiT blocks, with the CodecOPSD token drop: Exo2Ego Encode's keep masks prune the reference rows and both LoRAs run on the kept rows (the CodecOPSD LoRA on the exo reference's rows, the ego adapter's banks on the body4d and lattice rows). Replaces the CodecOPSD LoRA and Exo2Ego Ego Adapter nodes - do not chain those with this.",
            inputs=[
                io.Model.Input("model"),
                io.Combo.Input("lora_name", options=folder_paths.get_filename_list("loras"),
                               default="codecopsd_minimax_h3_ref2va.safetensors",
                               tooltip="The CodecOPSD H3 Ref2VA LoRA."),
                io.Float.Input("strength", default=1.0, min=0.0, max=2.0, step=0.01),
                io.Combo.Input("ego_lora", options=["none"] + folder_paths.get_filename_list("loras"), default="none",
                               tooltip="An ego adapter converted with convert_ego_adapter.py, applied on the same blocks."),
                io.Float.Input("ego_strength", default=1.0, min=-4.0, max=4.0, step=0.01),
            ],
            outputs=[io.Model.Output()],
        )

    @classmethod
    def execute(cls, model, lora_name, strength=1.0, ego_lora="none", ego_strength=1.0):
        import comfy.patcher_extension
        from codecopsd_patch import BlockPatch, DropWrapper, load_lora

        path = folder_paths.get_full_path_or_raise("loras", lora_name)
        dm = model.model.diffusion_model
        if not hasattr(dm, "blocks") or type(dm).__name__ != "MiniMaxH3Model":
            raise ValueError('Exo2Ego CodecOPSD LoRA needs a MiniMax-H3 Ref2VA diffusion model')
        lora, patcher = load_lora(path, strength, len(dm.blocks))
        m = model.clone()
        m.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, "exo2ego_codecopsd", DropWrapper())
        for i in range(len(dm.blocks)):
            m.set_model_patch_replace(BlockPatch(lora, patcher, i), "dit", "double_block", i)
        if ego_lora != "none":
            ego_path = folder_paths.get_full_path_or_raise("loras", ego_lora)
            m.model_options['transformer_options']['ego_adapter'] = _ego_banks(ego_path, ego_strength, ego_lora)
        return io.NodeOutput(m)


NODE_LIST = [
    Exo2EgoPrepare,
    Exo2EgoCodecOPSD,
    Exo2EgoEncode,
    Exo2EgoEgoAdapter,
    Exo2EgoCodecOPSDLoRA,
]
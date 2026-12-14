# ComfyUI-Exo2Ego

ComfyUI port of [casual_exo2ego](https://github.com/ShihMengLi/casual_exo2ego/):
third-person (exo) video in → first-person (ego) video out, natively on ComfyUI samplers.
Body tracking (SAM3 + SAM-3D-Body), scene reconstruction (Pi3X), ego camera solve and
reference rendering prepare the clip; MiniMax-H3 ref2va (conditioned on Qwen3-VL states)
generates the first-person view via `SamplerCustomAdvanced`.
Converted weights: [`siraxe/Exo2Ego_comfy`](https://huggingface.co/siraxe/Exo2Ego_comfy/tree/main/models/detection)
(`models/detection/`).

https://github.com/user-attachments/assets/595d1113-77fa-46ed-a5b4-f6980f920025

> ⚠ **Requires local core patches.** This pack needs two modified ComfyUI files, not in any
> release/PR:
> - `comfy/ldm/minimax/model.py` — aligned video references + token-routed LoRA banks
>   (`Ego Adapter` crashes without it)
> - `comfy/model_patcher.py` — dynamic prepare fast-path (only a per-pass slowdown if missing)
>
> Snapshot copies live in `comfy/` (same relative paths). Verify the install with
> `diff -r comfy/ ../../comfy/` (ignore extra upstream changes) or by grepping for
> `_token_lora_apply` in `comfy/ldm/minimax/model.py`. A ComfyUI update that overwrites
> these files must be re-patched from the copies here.

## Nodes

- **Exo2Ego Prepare** — reconstruction stages on a video window; cached per selection,
  resumable. Outputs `options` + debug views. Inputs: `vae` (required, reference encoding),
  `estimate_fov` (MoGe-2 focals; off = default FOV).
- **Exo2Ego Encode** — runs qwen/validate, emits native H3 `positive` conditioning + the
  empty AV `latent`. Optional multiline `prompt` (default `native/inference.json`),
  encoder `clip` override, `ref_image_0..9` (Picture N to the text encoder + DiT reference
  blocks, encoded with Prepare's VAE). `latent_w_mult` / `latent_h_mult` rescale the canvas
  (sides snap to 32 px, frames unchanged; prepared refs map onto it, no re-run). With
  codecopsd options it prunes reference rows.
- **Exo2Ego CodecOPSD** — options in → out; codec pruning settings
  (default/priority/threshold/off + drop rate).
- **Exo2Ego Ego Adapter** — token-routed 3-bank LoRA on the body/lattice rows.
- **Exo2Ego CodecOPSD LoRA** — codec ref-row LoRA + ego adapter on the same DiT blocks,
  with the codec token drop; replaces both single nodes (do not chain them with it).

Workflow: Prepare → (CodecOPSD) → Encode → CodecOPSD LoRA / Ego Adapter → (DMD turbo LoRA
via `LoraLoaderModelOnly`) → `BasicGuider` → `SamplerCustomAdvanced` → `VAEDecode`.

### CodecOPSD requirements

Codec pruning needs the compiled H.264 reader, Windows/Linux only (macOS unsupported):

```
python_embeded\python.exe -m pip install -r custom_nodes/ComfyUI-CodecOPSD/requirements.txt
```

Pruning code is vendored in `src/codecopsd_lib/` + `src/codecopsd_patch.py` (drop wrapper +
block patch that also applies the ego adapter banks), so no cross-pack imports at run time.
CodecOPSD LoRA
([codecopsd_minimax_h3_ref2va.safetensors](https://huggingface.co/HikariDawn/CodecOPSD-H3-Ref2VA/blob/main/codecopsd_minimax_h3_ref2va.safetensors))
goes in `models/loras/`.

## Layout

```
custom_nodes/ComfyUI-Exo2Ego/
├── __init__.py  nodes.py     ← node entrypoints
├── comfy/                    ← snapshots of the required core patches (see warning above)
├── convert_ego_adapter.py    ← musubi → comfy ego-adapter converter (one-time)
├── native/                   ← inference.json preset + stage-model loaders; sam3d_body/ bundles
│                                model_config.yaml and smplx_vert_segmentation.json; testing/
│                                has the converters + parity tests
├── src/casual_exo2ego/       ← the pipeline (stages, receipts, resolvers, DMD)
├── src/codecopsd_lib/        ← CodecOPSD codec pruning + configs (copied, unchanged)
├── src/codecopsd_patch.py    ← CodecOPSD drop wrapper + block patch (ego-aware copy)
└── third_party/              ← vendored engines (musubi h3, EgoX, pi3, sam_body4d)

models/detection/             ← stage checkpoints (single files, int8 ConvRot)
├── pi3x_int8_conv.safetensors        scene reconstruction
├── sam3d_body_int8_conv.safetensors  body fitting
├── moge2_int8_conv.safetensors       per-frame FOV
├── sam3_int8_conv.safetensors        tracking
├── sam3d_body_SMPLX_NEUTRAL.npz      SMPL-X neutral model
└── sam3d_body_mhr_model.safetensors  MHR body model (native MHRRig, no TorchScript)

models/diffusion_models/      ← minimax_h3_ref2va_pruned_int8_convrot.safetensors
models/vae/                   ← minimax_h3_video_vae_fp16.safetensors (or _int8_convrot)
models/text_encoders/         ← qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors
models/loras/                 ← ego_adapter_comfy.safetensors, DMD turbo LoRA
```

Prep intermediates: `output/exo2ego/<video digest>/<selection>/` (or `data_root`); stage
receipts make re-runs resume.

## Models

| Model | Path | Source |
|---|---|---|
| H3 base ref2va (int8 convrot) | `diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors` | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3) |
| H3 video VAE | `vae/minimax_h3_video_vae_fp16.safetensors` (int8 convrot variant optional) | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3) |
| Qwen3-VL encoder (nvfp4-awq) | `text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` | nvfp4-awq quant of the MiniMax-H3 Qwen3-VL encoder |
| DMD 8-step turbo LoRA | `loras/minimax_h3_dmd_ref2va_8step_turbo_pruned.safetensors` | [drbaph/MiniMax-H3-Turbo-Lora-ComfyUI](https://huggingface.co/drbaph/MiniMax-H3-Turbo-Lora-ComfyUI) |
| Ego adapter (comfy) | `loras/ego_adapter_comfy.safetensors` | [siraxe/Exo2Ego_comfy](https://huggingface.co/siraxe/Exo2Ego_comfy/tree/main), or convert from [MLShih/casual_exo2ego](https://huggingface.co/MLShih/casual_exo2ego) with `convert_ego_adapter.py` |

Stage checkpoints — [`siraxe/Exo2Ego_comfy/models/detection`](https://huggingface.co/siraxe/Exo2Ego_comfy/tree/main/models/detection):

| File | Replaces |
|---|---|
| [`pi3x_int8_conv.safetensors`](https://huggingface.co/siraxe/Exo2Ego_comfy/blob/main/models/detection/pi3x_int8_conv.safetensors) | Pi3X scene model (yyfz233/Pi3X) |
| [`sam3d_body_int8_conv.safetensors`](https://huggingface.co/siraxe/Exo2Ego_comfy/blob/main/models/detection/sam3d_body_int8_conv.safetensors) | SAM-3D-Body weights (facebook/sam-3d-body-dinov3, gated) |
| [`moge2_int8_conv.safetensors`](https://huggingface.co/siraxe/Exo2Ego_comfy/blob/main/models/detection/moge2_int8_conv.safetensors) | MoGe-2 FOV model (Ruicheng/moge-2-vitl-normal) |
| [`sam3_int8_conv.safetensors`](https://huggingface.co/siraxe/Exo2Ego_comfy/blob/main/models/detection/sam3_int8_conv.safetensors) | SAM 3 tracking (facebook/sam3, gated; mirror jetjodh/sam3) |
| [`sam3d_body_SMPLX_NEUTRAL.npz`](https://huggingface.co/siraxe/Exo2Ego_comfy/blob/main/models/detection/sam3d_body_SMPLX_NEUTRAL.npz) | SMPL-X neutral (smpl-x.is.tue.mpg.de, research-only) |
| [`sam3d_body_mhr_model.safetensors`](https://huggingface.co/siraxe/Exo2Ego_comfy/blob/main/models/detection/sam3d_body_mhr_model.safetensors) | MHR body model from the SAM-3D-Body release (TorchScript → safetensors, bit-exact) |

`model_config.yaml` (body architecture) and `smplx_vert_segmentation.json` ship in
`native/sam3d_body/`; float checkpoints are only needed to regenerate int8 files. The
resolver (`src/casual_exo2ego/common.py`) checks `models/exo2ego/` first, then the normal
ComfyUI category folders.

## Conversion

```
python convert_ego_adapter.py models/loras/ego_adapter.safetensors   # → ego_adapter_comfy
```

Stage checkpoints are single files in the same `int8_tensorwise` + ConvRot layout as the H3
release (the MHR rig is a plain safetensors conversion, loaded by ComfyUI's native
`MHRRig`). Loaders in `native/<model>/loader.py` swap the profiled Linears onto comfy ops
and fall back to float checkpoints; regeneration + parity tests under `native/testing/<model>/`.

## Licenses

- This repo: MIT (`LICENSE`, casual_exo2ego authors).
- Vendored engines: `licenses/THIRD_PARTY.md`, `licenses/DATASET_LICENSES.md`;
  per-model notes in `licenses/MiniMax-H3/`.
- Weight licenses follow their sources: SAM 3 / SAM-3D-Body-DiNOv3 under Meta's model
  license (gated downloads are license-bound to the requester), SMPL-X research-only
  (non-commercial) per the MPII terms, MoGe-2 / Pi3X / MiniMax-H3 / Qwen3-VL derivatives
  follow their respective upstream terms.

# ComfyUI-Exo2Ego

ComfyUI port of [casual_exo2ego](https://github.com/ShihMengLi/casual_exo2ego/):
third-person (exo) video in → first-person (ego) video out, natively on ComfyUI samplers.
Body tracking (SAM3 + SAM-3D-Body), scene reconstruction (Pi3X), ego camera solve and
reference rendering prepare the clip; MiniMax-H3 ref2va (conditioned on Qwen3-VL states)
generates the first-person view via `SamplerCustomAdvanced`.
Converted weights: [`siraxe/Exo2Ego_comfy`](https://huggingface.co/siraxe/Exo2Ego_comfy/tree/main/models/detection)
(`models/detection/`).

https://github.com/user-attachments/assets/595d1113-77fa-46ed-a5b4-f6980f920025

## Nodes

- **Exo2Ego Prepare** — reconstruction stages on a video window; cached per selection,
  resumable. Outputs `options` + debug views. `vae` (required; reference encoding) and
  `estimate_fov` (MoGe-2 focals; off uses the default FOV).
- **Exo2Ego Encode** — runs qwen/validate and emits native H3 conditioning (`positive`) and
  the empty AV `latent`. Optional multiline `prompt` (default `native/inference.json`),
  encoder `clip` override, `ref_image_0..9` (Picture N to the text encoder and DiT reference
  blocks, encoded with Prepare's VAE). `latent_w_mult` / `latent_h_mult` scale the generation
  canvas relative to the prepared bundle (sides snap to 32 px, frames unchanged; the prepared
  references map onto it proportionally, no re-run needed). With `codecopsd` options in the
  path it also prunes the reference rows (receipt-cached keeps in the prepared folder).
- **Exo2Ego CodecOPSD** — options in → options out; adds codec pruning settings
  (default/priority/threshold/off + drop rate) for Encode to apply.
- **Exo2Ego Ego Adapter** — token-routed 3-bank LoRA on the body/lattice rows.
- **Exo2Ego CodecOPSD LoRA** — the CodecOPSD ref-row LoRA and the ego adapter on the same
  DiT blocks, with the codec token drop; replaces both single nodes (do not chain them with
  it).

Workflow: Prepare → (CodecOPSD) → Encode → CodecOPSD LoRA / Ego Adapter → (DMD turbo LoRA
via `LoraLoaderModelOnly`) → `BasicGuider` → `SamplerCustomAdvanced` → `VAEDecode`.

### CodecOPSD requirements

Codec pruning needs the compiled H.264 reader, wheel for Windows/Linux only (macOS
unsupported). Install once:

```
python_embeded\python.exe -m pip install -r custom_nodes/ComfyUI-CodecOPSD/requirements.txt
```

The pruning code is vendored in `src/codecopsd_lib/` (codec pruning + configs) and
`src/codecopsd_patch.py` (drop wrapper + block patch that also applies the ego adapter
banks), so no cross-pack imports happen at run time. The CodecOPSD LoRA
([codecopsd_minimax_h3_ref2va.safetensors](https://huggingface.co/HikariDawn/CodecOPSD-H3-Ref2VA/blob/main/codecopsd_minimax_h3_ref2va.safetensors))
goes in `models/loras/`.

## Layout

```
custom_nodes/ComfyUI-Exo2Ego/
├── __init__.py  nodes.py     ← node entrypoints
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

Prep intermediates live under `output/exo2ego/<video digest>/<selection>/` (or `data_root`);
stage receipts make re-runs resume.

## Models

### Generation

| Model | Path | Source |
|---|---|---|
| H3 base ref2va (int8 convrot) | `diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors` | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3) |
| H3 video VAE | `vae/minimax_h3_video_vae_fp16.safetensors` (int8 convrot variant optional) | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3) |
| Qwen3-VL encoder (nvfp4-awq) | `text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` | nvfp4-awq quant of the MiniMax-H3 Qwen3-VL encoder |
| DMD 8-step turbo LoRA | `loras/minimax_h3_dmd_ref2va_8step_turbo_pruned.safetensors` | [drbaph/MiniMax-H3-Turbo-Lora-ComfyUI](https://huggingface.co/drbaph/MiniMax-H3-Turbo-Lora-ComfyUI) |
| Ego adapter (comfy) | `loras/ego_adapter_comfy.safetensors` | [siraxe/Exo2Ego_comfy](https://huggingface.co/siraxe/Exo2Ego_comfy/tree/main), or convert from [MLShih/casual_exo2ego](https://huggingface.co/MLShih/casual_exo2ego) with `convert_ego_adapter.py` |

### Stage models — [`siraxe/Exo2Ego_comfy/models/detection`](https://huggingface.co/siraxe/Exo2Ego_comfy/tree/main/models/detection)

| File | Replaces |
|---|---|
| [`pi3x_int8_conv.safetensors`](https://huggingface.co/siraxe/Exo2Ego_comfy/blob/main/models/detection/pi3x_int8_conv.safetensors) | Pi3X scene model (yyfz233/Pi3X) |
| [`sam3d_body_int8_conv.safetensors`](https://huggingface.co/siraxe/Exo2Ego_comfy/blob/main/models/detection/sam3d_body_int8_conv.safetensors) | SAM-3D-Body weights (facebook/sam-3d-body-dinov3, gated) |
| [`moge2_int8_conv.safetensors`](https://huggingface.co/siraxe/Exo2Ego_comfy/blob/main/models/detection/moge2_int8_conv.safetensors) | MoGe-2 FOV model (Ruicheng/moge-2-vitl-normal) |
| [`sam3_int8_conv.safetensors`](https://huggingface.co/siraxe/Exo2Ego_comfy/blob/main/models/detection/sam3_int8_conv.safetensors) | SAM 3 tracking (facebook/sam3, gated; mirror jetjodh/sam3) |
| [`sam3d_body_SMPLX_NEUTRAL.npz`](https://huggingface.co/siraxe/Exo2Ego_comfy/blob/main/models/detection/sam3d_body_SMPLX_NEUTRAL.npz) | SMPL-X neutral (smpl-x.is.tue.mpg.de, research-only) |
| [`sam3d_body_mhr_model.safetensors`](https://huggingface.co/siraxe/Exo2Ego_comfy/blob/main/models/detection/sam3d_body_mhr_model.safetensors) | MHR body model from the SAM-3D-Body release (TorchScript converted to safetensors, bit-exact) |

`model_config.yaml` (body architecture) and `smplx_vert_segmentation.json` ship with the node
in `native/sam3d_body/`; the float checkpoints are only needed to regenerate the int8 files.
The resolver (`src/casual_exo2ego/common.py`) looks in `models/exo2ego/` first, then the
normal ComfyUI category folders.

## Conversion

```
python convert_ego_adapter.py models/loras/ego_adapter.safetensors   # → ego_adapter_comfy
```

The stage checkpoints are single files in the same `int8_tensorwise` + ConvRot layout as the
H3 release (the MHR rig is a plain safetensors conversion, loaded with ComfyUI's native
`MHRRig`). Loaders in `native/<model>/loader.py` swap the profiled Linear layers onto comfy
ops and fall back to float checkpoints when a file is absent; regeneration and parity tests
live under `native/testing/<model>/`.

## Licenses

- This repo: MIT (`LICENSE`, casual_exo2ego authors).
- Vendored engines and their licenses: see `licenses/THIRD_PARTY.md` and `licenses/DATASET_LICENSES.md`;
  per-model notes in `licenses/MiniMax-H3/`.
- Weight licenses follow their sources: SAM 3 / SAM-3D-Body-DiNOv3 under Meta's model license
  (gated downloads are license-bound to the requester), SMPL-X is research-only (non-commercial)
  per the MPII registration terms, MoGe-2 / Pi3X / MiniMax-H3 / Qwen3-VL derivatives follow their
  respective upstream terms.

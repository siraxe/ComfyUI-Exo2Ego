# ComfyUI-Exo2Ego

ComfyUI port of [casual_exo2ego](https://github.com/ShihMengLi/casual_exo2ego/):
third-person (exo) video in → first-person (ego) video out, natively on ComfyUI samplers.
A video of someone acting in the world goes through body tracking (SAM3 + SAM-3D-Body), scene
reconstruction (Pi3X), ego camera solve, and reference rendering, and MiniMax-H3 ref2va
(conditioned on Qwen3-VL states) generates the first-person view via `SamplerCustomAdvanced`.
Converted (comfy-native) weights: [`siraxe/Exo2Ego_comfy`](https://huggingface.co/siraxe/Exo2Ego_comfy/tree/main).

https://github.com/user-attachments/assets/595d1113-77fa-46ed-a5b4-f6980f920025

## Nodes

- **Exo2Ego Prepare** — runs the reconstruction stages (body/scene/camera/render/vae) on a
  video window; cached per selection, resumable, stoppable. Outputs `options` + debug views.
- **Exo2Ego Encode** — runs qwen/validate and emits native H3 conditioning (`positive`) and
  the empty AV `latent`. Optional multiline `prompt` (default `configs/inference.json`),
  encoder `clip` override, `vae` + `ref_image_0..9` (shown to the text encoder as Picture N
  and added as DiT reference blocks).
- **Exo2Ego Ego Adapter** — token-routed 3-bank LoRA (default/body/lattice rows). Requires
  the converted checkpoint (below).

Workflow: Prepare → Encode → Ego Adapter → (DMD turbo LoRA via stock `LoraLoaderModelOnly`)
→ `BasicGuider` → `SamplerCustomAdvanced` → `VAEDecode`.

## Layout

```
custom_nodes/ComfyUI-Exo2Ego/
├── __init__.py  nodes.py     ← node entrypoints
├── convert_ego_adapter.py    ← musubi → comfy token-bank LoRA converter (one-time)
├── configs/                  ← inference.json preset (default prompt, fps, recipe constants)
├── src/casual_exo2ego/       ← the pipeline (stages, receipts, resolvers, DMD)
└── third_party/              ← vendored engines (musubi h3, EgoX, pi3, sam_body4d)

models/exo2ego/               ← body + scene assets (single physical location)
├── body/                      ← the single physical location
│   ├── sam3/
│   ├── sam-3d-body-dinov3/
│   └── moge-2-vitl-normal/
├── body-models/               ← SMPL-X neutral model + segmentation
└── pi3x/                      ← scene reconstruction model

models/diffusion_models/      ← minimax_h3_ref2va_pruned_int8_convrot.safetensors
models/vae/                   ← minimax_h3_video_vae_fp16.safetensors
models/text_encoders/         ← qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors
models/loras/                 ← ego_adapter_comfy.safetensors, DMD turbo LoRA
```

Prep intermediates live under `output/exo2ego/<video digest>/<selection>/` (or `data_root`),
one folder per person/window/size selection; stage receipts make re-runs resume.

## Models

### Generation — ComfyUI loaders (`UNETLoader` / `VAELoader` / `CLIPLoader` / LoRAs)

| Model | Path | Source |
|---|---|---|
| H3 base ref2va (int8 convrot) | `models/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors` | user-provided quantized repack of the [MiniMax-H3](https://github.com/ShihMengLi/casual_exo2ego/) ref2va checkpoint |
| H3 video VAE | `models/vae/minimax_h3_video_vae_fp16.safetensors` | Comfy-Org MiniMax-H3 release |
| Qwen3-VL encoder (nvfp4-awq) | `models/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` | user-provided nvfp4-awq quant of the MiniMax-H3 Qwen3-VL encoder |
| DMD 8-step turbo LoRA | `models/loras/minimax_h3_dmd_ref2va_8step_turbo_pruned.safetensors` | [`drbaph/MiniMax-H3-Turbo-Lora-ComfyUI`](https://huggingface.co/drbaph/MiniMax-H3-Turbo-Lora-ComfyUI) |
| Ego adapter | `models/loras/ego_adapter.safetensors` | [`MLShih/casual_exo2ego`](https://huggingface.co/MLShih/casual_exo2ego) (`weights/ego_adapter.safetensors`) — pre-converted comfy version at [`siraxe/Exo2Ego_comfy`](https://huggingface.co/siraxe/Exo2Ego_comfy/tree/main), or convert with `convert_ego_adapter.py` |

### Preparation — body + scene assets (`models/exo2ego/`)

| Model | Path | Source |
|---|---|---|
| MoGe-2 ViT-L normal | `models/exo2ego/body/moge-2-vitl-normal/model.pt` | [`Ruicheng/moge-2-vitl-normal`](https://huggingface.co/Ruicheng/moge-2-vitl-normal) |
| Pi3X | `models/exo2ego/pi3x/` (`model.safetensors`, `config.json`) | [`yyfz233/Pi3X`](https://huggingface.co/yyfz233/Pi3X) |
| SAM 3 | `models/exo2ego/body/sam3/sam3.pt` | mirror [`jetjodh/sam3`](https://huggingface.co/jetjodh/sam3) (`sam3.pt`, sha256-identical to the official checkpoint); official [`facebook/sam3`](https://huggingface.co/facebook/sam3) — **gated, manual download** |
| SAM-3D-Body-DiNOv3 | `models/exo2ego/body/sam-3d-body-dinov3/` (`model.ckpt`, `model_config.yaml`, `assets/mhr_model.pt`) | official [`facebook/sam-3d-body-dinov3`](https://huggingface.co/facebook/sam-3d-body-dinov3) is gated; mirror [`jetjodh/sam-3d-body-dinov3`](https://huggingface.co/jetjodh/sam-3d-body-dinov3) (also [`mingjiexie/`](https://huggingface.co/mingjiexie/sam-3d-body-dinov3), [`jonntd/`](https://huggingface.co/jonntd/sam-3d-body-dinov3)) is byte-identical |
| SMPL-X neutral | `models/exo2ego/body-models/smplx/SMPLX_NEUTRAL.npz` | official [smpl-x.is.tue.mpg.de](https://smpl-x.is.tue.mpg.de/) (registration); mirror [`artabatest/smplx_modelv2`](https://huggingface.co/artabatest/smplx_modelv2) |

The runtime resolver (`src/casual_exo2ego/common.py`) looks in `models/exo2ego/` first, then
falls through to the normal ComfyUI category folders for the H3 checkpoints.

## Conversion

```
python convert_ego_adapter.py models/loras/ego_adapter.safetensors
# → ego_adapter_comfy.safetensors (token-bank keys + per-bank scales folded in)
```

Converted (comfy-native) checkpoints are published at
[`siraxe/Exo2Ego_comfy`](https://huggingface.co/siraxe/Exo2Ego_comfy/resolve/main/ego_adapter_comfy.safetensors?download=true) — if present
there, download directly instead of converting.

## Licenses

- This repo: MIT (`LICENSE`, casual_exo2ego authors).
- Vendored engines and their licenses: see `licenses/THIRD_PARTY.md` and `licenses/DATASET_LICENSES.md`;
  per-model notes in `licenses/MiniMax-H3/`.
- Weight licenses follow their sources: SAM 3 / SAM-3D-Body-DiNOv3 under Meta's model license
  (gated downloads are license-bound to the requester), SMPL-X is research-only (non-commercial)
  per the MPII registration terms, MoGe-2 / Pi3X / MiniMax-H3 / Qwen3-VL derivatives follow their
  respective upstream terms.

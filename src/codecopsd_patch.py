"""CodecOPSD inside the MiniMax-H3 DiT for the Exo2Ego pack: a copy of ComfyUI-CodecOPSD's patch.py (the ref-row
LoRA module and the token-drop wrapper), extended so the ego adapter's token-routed banks (`token_lora`, read from
transformer_options like the core forward does) apply inside the replaced blocks too. That makes the Exo2Ego
CodecOPSD LoRA node able to run the CodecOPSD LoRA and the ego adapter on the same blocks, with the codec pruned
layout underneath. Aligned refs (Exo2Ego's prior/body4d/lattice, packed as "cond" segments) are kept in the drop
walk, and the token ranges are remapped onto the kept rows.

Differences from the copied file: no SageAttention wrapper, the stage log prints instead of reading
CODECOPSD_STAGE_LOG, and `load_lora` carries the one-entry LoRA cache here.
"""

import collections
import inspect
import json
import os
import time

import torch
import torch.nn.functional as F

import comfy.ldm.minimax.model as mm
import comfy.ldm.modules.attention as comfy_attention
import comfy.model_management
import comfy.model_patcher
import comfy.ops
import comfy.quant_ops
from comfy.ldm.modules.attention import AttentionTensorContainer, optimized_attention

TIMING = os.environ.get("CODECOPSD_TIMING", "1") == "1"  # one cuda sync per DiT call to time it (negligible)


def _log(record):
    print("[CodecOPSD] " + json.dumps(record), flush=True)


def _takes_preferred_attention():
    """Whether ComfyUI's attention wrapper reads `preferred_attention` (the per-layer attention choice that
    `Attention.forward` of the H3 DiT passes since ComfyUI v0.47.0; v0.37.0 has no such argument)."""
    try:
        return "preferred_attention" in inspect.getsource(comfy_attention.wrap_attn)
    except (AttributeError, OSError, TypeError):
        return hasattr(comfy_attention, "ComfyAttention")


PREFERRED_ATTENTION = _takes_preferred_attention()


# ----------------------------------------------------------------------------------------------------------------
# LoRA

# names of the cast-aware Linear layers per block (ComfyUI layout): the q / k / v down matrices are concatenated into
# one "qkv_down" (one GEMM for every present slice), the up matrices stay per slice
QKV = (("attn.to_q", "q_up"), ("attn.to_k", "k_up"), ("attn.to_v", "v_up"))
PAIRS = {"attn.to_out.0": ("out_down", "out_up"), "ff.net.0.proj": ("fc1_down", "fc1_up"),
         "ff.net.2": ("fc2_down", "fc2_up")}


class RefRowLoRA(torch.nn.Module):
    """Our CodecOPSD LoRA in ComfyUI's layout, made of ComfyUI cast-aware bf16 Linear layers (comfy.ops.manual_cast).

    It is a model of its own for ComfyUI's model management: `RefRowLoRA.load` wraps it in a ModelPatcher
    (`comfy.model_patcher.CoreModelPatcher`), and every BlockPatch returns that patcher from `models()`. ComfyUI then
    loads it together with the DiT when sampling starts, counts its bytes in the free-memory decisions and may
    offload it. The layers cast their weights to the compute device on use, so a partly loaded or offloaded LoRA
    still runs."""

    def __init__(self, shapes, meta):
        super().__init__()
        ops = comfy.ops.manual_cast
        device = comfy.model_management.unet_offload_device()
        self.blocks = torch.nn.ModuleList()
        for layer_shapes in shapes:
            d = torch.nn.ModuleDict()
            for name, (out_f, in_f) in layer_shapes.items():
                d[name] = ops.Linear(in_f, out_f, bias=False, device=device, dtype=torch.bfloat16)
            self.blocks.append(d)
        self.meta = meta  # per block: {"qkv": [(slice j, up layer, scale, rank)], "out_down": scale, ...}

    @classmethod
    def load(cls, state_dict, alpha, num_blocks):
        """(module, its ModelPatcher) from a diffusers-layout CodecOPSD LoRA state dict."""
        shapes, meta, sd = [], [], {}
        for i in range(num_blocks):
            w, m = {}, {}

            def get(t):
                a = state_dict.get(f"transformer_blocks.{i}.{t}.lora_A.weight")
                b = state_dict.get(f"transformer_blocks.{i}.{t}.lora_B.weight")
                return (None, None) if a is None else (a.to(torch.bfloat16), b.to(torch.bfloat16))

            present = [(j, up, *get(t)) for j, (t, up) in enumerate(QKV)]
            present = [x for x in present if x[2] is not None]
            if present:
                w["qkv_down"] = torch.cat([a for _, _, a, _ in present], 0)
                m["qkv"] = []
                for j, up, a, b in present:
                    w[up] = b
                    m["qkv"].append((j, up, alpha / a.shape[0], a.shape[0]))
            for t, (down, up) in PAIRS.items():
                a, b = get(t)
                if a is None:
                    continue
                if t == "ff.net.0.proj":  # diffusers [value; gate] -> ComfyUI fc1 [gate; value]
                    half = b.shape[0] // 2
                    b = torch.cat([b[half:], b[:half]], 0)
                w[down], w[up] = a, b
                m[down] = alpha / a.shape[0]
            shapes.append({k: tuple(v.shape) for k, v in w.items()})
            meta.append(m)
            sd.update({f"blocks.{i}.{k}.weight": v.contiguous() for k, v in w.items()})
        module = cls(shapes, meta)
        patcher = comfy.model_patcher.CoreModelPatcher(module, load_device=comfy.model_management.get_torch_device(),
                                                       offload_device=comfy.model_management.unet_offload_device())
        module.load_state_dict(sd, assign=patcher.is_dynamic())
        return module, patcher

    def bytes(self):
        return sum(p.numel() * p.element_size() for p in self.parameters())


_LORA_CACHE = {}


def load_lora(path, strength, num_blocks):
    """(RefRowLoRA module, its ModelPatcher), built once per file / strength / block count (one entry kept: the fp32
    file is read, converted to the bf16 layers and dropped)."""
    from safetensors import safe_open
    from safetensors.torch import load_file
    with safe_open(path, framework="pt") as f:
        meta = f.metadata() or {}
    alpha = float(meta.get("lora_alpha", 0)) or None
    if alpha is None:
        raise ValueError(f"{os.path.basename(path)}: no lora_alpha in its metadata (not a CodecOPSD LoRA)")
    key = (os.path.realpath(path), os.path.getmtime(path), alpha * float(strength), num_blocks)
    if key not in _LORA_CACHE:
        _LORA_CACHE.clear()
        _LORA_CACHE[key] = RefRowLoRA.load(load_file(path), alpha * float(strength), num_blocks)
    return _LORA_CACHE[key]


def _lora(x, down, up, scale):
    return up(down(x)).mul_(scale)


def ref_spans(layout):
    """Contiguous (start, stop) row spans of the reference picture / video rows of a packed layout."""
    spans = []
    for a, b, kind in layout.segments:
        if kind != "ref_img" or b <= a:
            continue
        if spans and spans[-1][1] == a:
            spans[-1] = (spans[-1][0], b)
        else:
            spans.append((a, b))
    return spans


def _attention(attn, x, rope_freqs, to, spans, lw, lm, ego=None, ranges=None):
    """ComfyUI's `Attention.forward` with the LoRA on the reference rows of qkv and out, plus the token-routed
    banks (`token_lora`, the ego adapter) when present."""
    s = x.shape[0]
    inner = attn.heads * attn.head_dim
    qkv = attn.qkv_proj(x)
    if "qkv" in lm:
        for a, b in spans:
            d = lw["qkv_down"](x[a:b])
            off = 0
            for j, up, scale, r in lm["qkv"]:
                qkv[a:b, j * inner:(j + 1) * inner] += lw[up](d[:, off:off + r]).mul_(scale)
                off += r
    if ego is not None:
        qkv = mm._token_lora_apply(qkv, x, ego["qkv"], ranges)
    q, k, v = qkv.split(inner, dim=-1)
    v = v.view(s, attn.heads, attn.head_dim)
    if rope_freqs is not None:
        q = q.view(1, s, attn.heads, attn.head_dim)
        k = k.view(1, s, attn.heads, attn.head_dim)
        qw = comfy.model_management.cast_to(attn.q_norm.weight, device=x.device)
        kw = comfy.model_management.cast_to(attn.k_norm.weight, device=x.device)
        rot = rope_freqs.shape[-3] * 2
        comfy.quant_ops.ck.rms_rope_split_half_(q, k, rope_freqs, qw, kw, epsilon=attn.q_norm.eps, rot_dim=rot)
        q, k = q[0], k[0]
    else:
        q = attn.q_norm(q.view(s, attn.heads, attn.head_dim))
        k = attn.k_norm(k.view(s, attn.heads, attn.head_dim))
    q = AttentionTensorContainer(q.transpose(0, 1).unsqueeze(0))
    k = AttentionTensorContainer(k.transpose(0, 1).unsqueeze(0))
    v = AttentionTensorContainer(v.transpose(0, 1).unsqueeze(0))
    extra = {}
    if PREFERRED_ATTENTION:  # as ComfyUI's own Attention.forward (v0.47.0): the layer's own attention choice, if any
        extra["preferred_attention"] = getattr(attn, "comfy_attention", None)
    o = optimized_attention(q, k, v, attn.heads, mask=None, skip_reshape=True, transformer_options=to,
                            **extra).squeeze(0)
    out = attn.out_proj(o)
    if "out_down" in lm:
        for a, b in spans:
            out[a:b] += _lora(o[a:b], lw["out_down"], lw["out_up"], lm["out_down"])
    if ego is not None:
        out = mm._token_lora_apply(out, o, ego["out"], ranges)
    return out


def _mlp(mlp, h, spans, lw, lm, ego=None, ranges=None):
    """ComfyUI's `MLP.forward` with the LoRA on the reference rows of fc1 and fc2, plus the token-routed banks
    (`token_lora`, the ego adapter) when present."""
    h1 = mlp.fc1(h)
    if "fc1_down" in lm:
        for a, b in spans:
            h1[a:b] += _lora(h[a:b], lw["fc1_down"], lw["fc1_up"], lm["fc1_down"])
    if ego is not None:
        h1 = mm._token_lora_apply(h1, h, ego["fc1"], ranges)
    acts = []
    if "fc2_down" in lm:  # the SwiGLU input of fc2 on the reference rows ([gate; value], as linear_input_act)
        for a, b in spans:
            gate, value = h1[a:b].chunk(2, dim=-1)
            acts.append(F.silu(gate).mul_(value))
    if ego is not None:
        # the banks' fc2 lora reads the SwiGLU activations, so the fused linear_input_act path splits here
        act = comfy.ops.INPUT_ACT_EAGER["swiglu"](h1)
        out = mlp.fc2(act)
        if acts:
            for (a, b), ref_act in zip(spans, acts):
                out[a:b] += _lora(ref_act, lw["fc2_down"], lw["fc2_up"], lm["fc2_down"])
        return mm._token_lora_apply(out, act, ego["fc2"], ranges)
    out = comfy.ops.linear_input_act(mlp.fc2, h1, "swiglu")
    if acts:
        for (a, b), act in zip(spans, acts):
            out[a:b] += _lora(act, lw["fc2_down"], lw["fc2_up"], lm["fc2_down"])
    return out


class BlockPatch:
    """patches_replace entry of one DiT block: `DiTBlock.forward` with the ref-row LoRA and, when the core hands
    them in (`token_lora` in the args), the ego adapter's token banks. `models()` hands the LoRA's ModelPatcher to
    ComfyUI's model management (loaded and counted with the DiT)."""

    def __init__(self, lora, patcher, index):
        self.lora, self.patcher, self.index = lora, patcher, index

    def models(self):
        return [self.patcher]

    def to(self, device_or_dtype):
        return self  # the weights move with the LoRA's ModelPatcher

    def __call__(self, args, extra):
        x, layout = args["img"], args["layout"]
        spans = ref_spans(layout)
        lm = self.lora.meta[self.index] if spans else {}
        token_lora = args.get("token_lora")
        if not lm:
            return extra["original_block"](args)  # the core block applies the token banks itself
        ego, ranges = (None, None) if token_lora is None else (token_lora[1], token_lora[0])
        lw = self.lora.blocks[self.index]
        block = extra.get("block") or args["transformer_options"]["codecopsd_blocks"][self.index]
        to = args["transformer_options"]
        t_emb, mod_segments, rope_freqs = args["t_emb"], args["mod_segments"], args["rope_freqs"]
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = block.adaln_proj(t_emb)
        h = mm._mod_scale_shift(block.norm1(x), shift_msa, scale_msa, mod_segments)
        x = mm._mod_gate(x, gate_msa, _attention(block.attn, h, rope_freqs, to, spans, lw, lm, ego, ranges),
                         mod_segments)
        h = mm._mod_scale_shift(block.norm2(x), shift_mlp, scale_mlp, mod_segments)
        return {"img": mm._mod_gate(x, gate_mlp, _mlp(block.mlp, h, spans, lw, lm, ego, ranges), mod_segments)}


# ----------------------------------------------------------------------------------------------------------------
# token drop


class _Layout:
    """A PackedLayout with some rows left out (same attributes `_forward` reads)."""


def codecopsd_info(payload):
    """(text_rows, [keep per payload ref, over its picture / video rows]) from the ref blocks the encode node wrote,
    or None."""
    refs = payload.get("refs") or []
    infos = [r.get("codecopsd") for r in refs]
    if not infos or all(i is None for i in infos):
        return None
    text_rows = next((i.get("text_rows") for i in infos if i is not None and i.get("text_rows") is not None), None)
    return text_rows, [None if i is None else i.get("keep") for i in infos]


def pruned_layout(text_len_kept, latent_t, lat_h, lat_w, audio_t, keyframes, refs, text_rows, ref_keeps):
    """The packed layout of the kept rows. `text_rows`: bool over the full presentation (None = every row);
    `ref_keeps`: bool per payload ref, over its picture / video token rows (None = every row; an audio ref and the
    audio rows before a reference video always stay). Positions are those of the full layout (full text length,
    every reference token), so a kept row keeps its rotary position."""
    full_text = text_len_kept if text_rows is None else int(text_rows.numel())
    full = mm.PackedLayout(full_text, latent_t, lat_h, lat_w, audio_t, keyframes=keyframes, refs=refs)
    keep = torch.ones(full.seq_len, dtype=torch.bool)
    # walk the ref segments in PackedLayout's order, after the text segment: a ref's rows are the segment its kind
    # packs (an aligned video ref packs as "cond"; a picture / unaligned video as "ref_img", after its ref_audio
    # rows when it has them)
    seg_i = 1
    for kf in keyframes or ():  # keyframe rows have no keep mask and stay
        seg_i += (kf.get("latent") is not None) + (kf.get("audio_latent") is not None)
    seg_keep = {}
    for i, k in enumerate(ref_keeps):
        blk = refs[i]
        kind = blk["kind"]
        if kind == "audio":
            seg_i += blk.get("ref_audio_t", 0) > 0
            continue
        if not blk.get("aligned_to_target") and blk.get("ref_audio_t", 0) > 0:
            seg_i += 1
        if k is not None:
            a, b, _ = full.segments[seg_i]
            if k.numel() != b - a:
                raise ValueError(f"keep mask of {k.numel()} rows for a reference of {b - a} rows")
            seg_keep[seg_i] = k.to(torch.bool)
        seg_i += 1
    segments = []
    for i, (a, b, kind) in enumerate(full.segments):
        if kind == "text" and text_rows is not None:
            keep[a:b] = text_rows.to(torch.bool)
        elif i in seg_keep:
            keep[a:b] = seg_keep[i]
        segments.append((kind, int(keep[a:b].sum())))
    lay = _Layout()
    lay.seq_len = int(keep.sum())
    lay.position_ids = full.position_ids[keep]
    img_keep = keep[full.img_pos]
    aud_keep = keep[full.audio_pos]
    new_index = torch.cumsum(keep.long(), 0) - 1
    lay.img_pos = new_index[full.img_pos[img_keep]]
    lay.img_update = full.img_update[img_keep]
    lay.audio_pos = new_index[full.audio_pos[aud_keep]]
    lay.audio_update = full.audio_update[aud_keep]
    lay.signature = (text_len_kept, latent_t, lat_h, lat_w, audio_t)
    off, seg_abs = 0, []
    for kind, n in segments:
        seg_abs.append((off, off + n, kind))
        off += n
    lay.segments = seg_abs
    lay.full_seq_len = full.seq_len
    # which condition video rows (keyframes, then references, in payload order) stay
    lay.cond_keep = img_keep[~full.img_update]
    # the ego adapter's token ranges follow the kept rows (a fully dropped range goes)
    ranges = []
    for a, b, bank in full.token_lora_ranges:
        kept = new_index[a:b][keep[a:b]]
        if kept.numel():
            ranges.append((int(kept[0]), int(kept[-1]) + 1, bank))
    lay.token_lora_ranges = tuple(ranges)
    return lay


_LAYOUT_CACHE = collections.OrderedDict()  # id(CodecOPSD entry) -> (entry, {shape key: pruned layout})
_LAYOUT_CACHE_SIZE = 8


def layout_cache(entry):
    """The pruned-layout cache of one conditioning's CodecOPSD entry. It lives here, not in the conditioning, so the
    encode node's output does not change during sampling. The entry is held while cached, so its id cannot be reused
    by another entry; the least recently used entry is dropped first."""
    hit = _LAYOUT_CACHE.get(id(entry))
    if hit is not None and hit[0] is entry:
        _LAYOUT_CACHE.move_to_end(id(entry))
        return hit[1]
    while len(_LAYOUT_CACHE) >= _LAYOUT_CACHE_SIZE:
        _LAYOUT_CACHE.popitem(last=False)
    _LAYOUT_CACHE[id(entry)] = (entry, {})
    return _LAYOUT_CACHE[id(entry)][1]


class DropWrapper:
    """DIFFUSION_MODEL wrapper: pruned layout + narrowed condition rows; also times each DiT call."""

    def __call__(self, executor, x, timestep, context, transformer_options, minimax_payload=None, **kwargs):
        model = executor.class_obj
        payload = minimax_payload or {}
        transformer_options["codecopsd_blocks"] = model.blocks
        # When the weights do not all fit on the GPU, ComfyUI prefetches the next block's weights on a side stream
        # (dynamic VRAM). Our block patch reads the block weights itself and can read them before the prefetch has
        # landed, which gave broken videos on 24 GB cards; here each block loads its weights when it runs (the same
        # as ComfyUI's --disable-async-offload, for this model only).
        transformer_options["prefetch_dynamic_vbars"] = False
        info = codecopsd_info(payload)
        t0 = None
        if TIMING:
            torch.cuda.synchronize(x[0].device)
            t0 = time.perf_counter()
        if info is None:
            out = executor(x, timestep, context, transformer_options, minimax_payload=minimax_payload, **kwargs)
            self._time(t0, x, payload.get("layout"), None)
            return out
        video_x, audio_x = x[0], x[1]
        lat_t, lat_h, lat_w = video_x.shape[2], (video_x.shape[3] + 1) // 2 * 2, (video_x.shape[4] + 1) // 2 * 2
        # the pruned layout is cached per conditioning (its CodecOPSD entry), shape and keyframe set
        cache = layout_cache(next(r["codecopsd"] for r in payload["refs"] if r.get("codecopsd") is not None))
        kfs = tuple((kf.get("resolved_frame_index"), None if kf.get("latent") is None else tuple(kf["latent"].shape),
                     None if kf.get("audio_latent") is None else tuple(kf["audio_latent"].shape))
                    for kf in payload.get("keyframes") or ())
        key = (context.shape[1], lat_t, lat_h, lat_w, audio_x.shape[-1], kfs)
        lay = cache.get(key)
        if lay is None:
            text_rows, keeps = info
            lay = pruned_layout(context.shape[1], lat_t, lat_h, lat_w, audio_x.shape[-1], payload.get("keyframes"),
                                payload.get("refs"), text_rows, keeps)
            cache[key] = lay
        new_payload = dict(payload)
        new_payload["layout"] = lay
        cond_keep = lay.cond_keep.to(video_x.device)
        original = type(model)._cond_video_rows

        def cond_rows(p, device):
            rows = original(model, p, device)
            return None if rows is None else rows[cond_keep]

        model._cond_video_rows = cond_rows
        try:
            out = executor(x, timestep, context, transformer_options, minimax_payload=new_payload, **kwargs)
        finally:
            del model._cond_video_rows
        self._time(t0, x, lay, payload.get("layout"))
        return out

    def _time(self, t0, x, layout, full):
        if t0 is None:
            return
        torch.cuda.synchronize(x[0].device)
        _log({"stage": "dit_call", "s": round(time.perf_counter() - t0, 4),
              "tokens": None if layout is None else int(layout.seq_len),
              "tokens_full": None if full is None else int(full.seq_len)})

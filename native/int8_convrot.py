"""ComfyUI int8_tensorwise + ConvRot layout: model profiles, weight quantizer, layer swap.

The stage loaders swap the profiled Linear layers for comfy mixed-precision ops, which
read the comfy_quant markers written here and dispatch F.linear to the int8 GEMM. The
marker JSON and the Hadamard rotation match the official MiniMax-H3 int8 checkpoints.
"""
import json
import re

import torch
import comfy.model_management
import comfy.ops
import comfy.quant_ops

GROUPSIZE = 256
SUPPORTED_GROUPSIZES = (GROUPSIZE, 64)

# Transformer-block projections quantized for Pi3X. The camera/point/confidence heads
# stay float32: they run outside autocast and feed the camera solve.
PI3X = re.compile(r'^(encoder\.blocks|depth_encoder\.blocks|decoder|pose_inject_blk)\.\d+'
                  r'\.(attn\.(qkv|proj)|mlp\.(fc1|fc2))$')

# DINOv3 backbone blocks of the vendored SAM3D-Body checkpoint. The decoder and MHR
# heads stay float32, mirroring the official int8 release of the native model.
SAM3D_BODY = re.compile(r'^backbone\.encoder\.blocks\.\d+\.(attn\.(qkv|proj)|mlp\.(w1|w2|w3))$')

# MoGe-2 ViT-L encoder blocks (the per-frame FOV estimator). The conv neck and heads
# stay float32.
MOGE = re.compile(r'^encoder\.backbone\.blocks\.\d+\.(attn\.(qkv|proj)|mlp\.(fc1|fc2))$')

# SAM3 video model: detector ViT trunk, CLIP text backbone, detector encoder/decoder
# attention outputs and FFNs, tracker memory attention and mask-decoder linears. The
# nn.MultiheadAttention in_proj weights (raw Parameters, not Linear modules), the
# embeddings, convs and the small scoring/mask heads stay float.
SAM3 = re.compile(
    r'^('
    r'detector\.backbone\.vision_backbone\.trunk\.blocks\.\d+\.(attn\.(qkv|proj)|mlp\.(fc1|fc2))'
    r'|detector\.backbone\.language_backbone\.encoder\.transformer\.resblocks\.\d+\.(attn\.out_proj|mlp\.(c_fc|c_proj))'
    r'|detector\.transformer\.(encoder|decoder)\.layers\.\d+\.(self_attn\.out_proj|cross_attn(\.|_image\.)out_proj|ca_text\.out_proj|linear[12])'
    r'|tracker\.transformer\.encoder\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|out_proj)|cross_attn_image\.(q_proj|k_proj|v_proj|out_proj)|linear[12])'
    r'|tracker\.sam_mask_decoder\.transformer\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|out_proj)|cross_attn_(token_to_image|image_to_token)\.(q_proj|k_proj|v_proj|out_proj)|mlp\.lin[12])'
    r'|tracker\.maskmem_backbone\.fuser\.layers\.\d+\.pwconv[12]'
    r')$')


def group_size(in_features):
    """Largest ConvRot group that divides the input width (256, else 64)."""
    for size in SUPPORTED_GROUPSIZES:
        if in_features % size == 0:
            return size
    raise ValueError('No ConvRot group divides in_features={}'.format(in_features))


def quantize(weight, groupsize=GROUPSIZE):
    """Int8 codes and per-output-row scale of one linear weight, ConvRot-rotated."""
    qdata, params = comfy.quant_ops.TensorWiseINT8Layout.quantize(
        weight, is_weight=True, per_channel=True, convrot=True,
        convrot_groupsize=groupsize, stochastic_rounding=0)
    return qdata, params.scale


def marker(groupsize=GROUPSIZE):
    """The per-layer JSON blob comfy's loader parses; byte-identical to the H3 int8 files."""
    payload = {'format': 'int8_tensorwise', 'convrot': True, 'convrot_groupsize': groupsize}
    return torch.tensor(list(json.dumps(payload).encode('utf-8')), dtype=torch.uint8)


def write_quantized(out, base, weight, device, groupsize=GROUPSIZE):
    """Add the weight/weight_scale/comfy_quant trio for one linear into a state dict."""
    qdata, scale = quantize(weight.to(device), groupsize)
    out[base + '.weight'] = qdata.cpu()
    out[base + '.weight_scale'] = scale.cpu()
    out[base + '.comfy_quant'] = marker(groupsize)


def operations():
    """Mixed-precision op factory for a bf16 compute path with int8 kernel dispatch."""
    return comfy.ops.mixed_precision_ops(
        compute_dtype=torch.bfloat16,
        disabled=comfy.ops.get_disabled_quant_formats(comfy.model_management.get_torch_device()))


def swap_linears(module, pattern, ops, prefix=''):
    """Replace the Linear leaves whose qualified names match ``pattern`` in place."""
    for name, child in list(module.named_children()):
        path = prefix + name
        if isinstance(child, torch.nn.Linear) and pattern.match(path):
            setattr(module, name, ops.Linear(child.in_features, child.out_features,
                                             bias=child.bias is not None))
        else:
            swap_linears(child, pattern, ops, path + '.')

"""Load the vendored SAM3D-Body model with the single int8 ConvRot file in models/detection.

The file keeps the raw checkpoint key names; the profiled DINOv3 block linears are swapped
for comfy mixed-precision ops, the fused-qkv bias is already mask-folded by the converter,
and the vendored loader fills the QuantizedTensor weights.
"""
from pathlib import Path

import folder_paths
from safetensors.torch import load_file

from .. import int8_convrot

INT8_FILE = 'sam3d_body_int8_conv.safetensors'
SMPLX_FILE = 'sam3d_body_SMPLX_NEUTRAL.npz'
MHR_FILE = 'sam3d_body_mhr_model.safetensors'
MHR_TORCHSCRIPT = 'sam3d_body_mhr_model.pt'
CONFIG_FILE = 'model_config.yaml'
SEGMENTATION_FILE = 'smplx_vert_segmentation.json'


def int8_path():
    return folder_paths.get_full_path('detection', INT8_FILE)


def _detection_file(name):
    path = folder_paths.get_full_path('detection', name)
    if path is None:
        raise FileNotFoundError('Missing models/detection/' + name)
    return Path(path)


def smplx_path():
    return _detection_file(SMPLX_FILE)


def mhr_path():
    """The converted safetensors rig, or the legacy TorchScript archive when only it exists."""
    path = folder_paths.get_full_path('detection', MHR_FILE)
    if path is not None:
        return Path(path)
    return _detection_file(MHR_TORCHSCRIPT)


def config_path():
    return Path(__file__).with_name(CONFIG_FILE)


def segmentation_path():
    return Path(__file__).with_name(SEGMENTATION_FILE)


def load_int8(model, path):
    int8_convrot.swap_linears(model, int8_convrot.SAM3D_BODY, int8_convrot.operations())
    from sam_3d_body.utils.checkpoint import load_state_dict
    load_state_dict(model, load_file(path), strict=False)

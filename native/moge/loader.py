"""Load MoGe-2 with ComfyUI int8 ConvRot encoder linears from models/detection.

The int8 file carries the model config in its header, so it needs no float checkpoint;
the encoder blocks are swapped for comfy mixed-precision ops before the safetensors load.
"""
import json

import folder_paths
from safetensors import safe_open
from safetensors.torch import load_file

from .. import int8_convrot
from moge.model.v2 import MoGeModel

INT8_FILE = 'moge2_int8_conv.safetensors'


def int8_path():
    return folder_paths.get_full_path('detection', INT8_FILE)


def load_moge_model(device, checkpoint=''):
    path = int8_path()
    if path is None:
        return MoGeModel.from_pretrained(checkpoint or 'Ruicheng/moge-2-vitl-normal').to(device)
    with safe_open(path, 'pt') as f:
        model_config = json.loads(f.metadata()['model_config'])
    model = MoGeModel(**model_config)
    int8_convrot.swap_linears(model, int8_convrot.MOGE, int8_convrot.operations())
    missing, unexpected = model.load_state_dict(load_file(path), strict=False)
    if missing or unexpected:
        raise ValueError('MoGe int8 checkpoint mismatch: missing={} unexpected={}'.format(
            missing[:4], unexpected[:4]))
    return model.eval().to(device)

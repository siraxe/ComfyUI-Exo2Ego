"""Load SAM3 with ComfyUI int8 ConvRot linears from models/detection.

The vendored builder constructs the model, this module swaps the profiled Linear layers
for comfy mixed-precision ops, and the safetensors load fills the QuantizedTensor weights.
The float sam3.pt remains the fallback.
"""
import folder_paths
from safetensors.torch import load_file

from .. import int8_convrot

INT8_FILE = 'sam3_int8_conv.safetensors'


def int8_path():
    return folder_paths.get_full_path('detection', INT8_FILE)


def load_int8_weights(model):
    """Swap the profiled linears and load the int8 file; False when it is absent."""
    path = int8_path()
    if path is None:
        return False
    int8_convrot.swap_linears(model, int8_convrot.SAM3, int8_convrot.operations())
    missing, unexpected = model.load_state_dict(load_file(path), strict=False)
    if missing or unexpected:
        raise ValueError('SAM3 int8 checkpoint mismatch: missing={} unexpected={}'.format(
            missing[:4], unexpected[:4]))
    return True

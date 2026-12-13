"""Load the single int8 ConvRot Pi3X from models/detection, else the float hub dir.

The int8 file carries every tensor, so it needs no config.json or float checkpoint; the
model is built with the pinned defaults (Pi3X(use_multimodal=True)) and the block linears
are swapped onto comfy mixed-precision ops before the safetensors load.
"""
import folder_paths
from safetensors.torch import load_file

from .. import int8_convrot

INT8_FILE = 'pi3x_int8_conv.safetensors'


def load_pi3x(checkpoint, local_files_only=True):
    from pi3.models.pi3x import Pi3X
    path = folder_paths.get_full_path('detection', INT8_FILE)
    if path is None:
        return Pi3X.from_pretrained(str(checkpoint), local_files_only=local_files_only)
    model = Pi3X()
    int8_convrot.swap_linears(model, int8_convrot.PI3X, int8_convrot.operations())
    missing, unexpected = model.load_state_dict(load_file(path), strict=False)
    if missing or unexpected:
        raise ValueError('Pi3X int8 checkpoint mismatch: missing={} unexpected={}'.format(
            missing[:4], unexpected[:4]))
    model.eval()
    return model

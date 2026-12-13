"""Native MHR rig: core ComfyUI's Python MHRRig, weights converted from the TorchScript release.

The body stage builds it in place of the TorchScript archive when the converted safetensors
file exists; the archive stays the fallback.
"""
import torch
from safetensors.torch import load_file

from comfy.ldm.sam3d_body.mhr.mhr_rig import MHRRig


def load_mhr_rig(mhr_model_path):
    if str(mhr_model_path).endswith('.safetensors'):
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        rig = MHRRig(device=device)
        missing, unexpected = rig.load_state_dict(load_file(str(mhr_model_path)))
        if missing or unexpected:
            raise ValueError('MHR rig mismatch: missing={} unexpected={}'.format(missing, unexpected))
        return rig.eval()
    return torch.jit.load(str(mhr_model_path), map_location=('cuda' if torch.cuda.is_available() else 'cpu'))

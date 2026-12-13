"""Convert the vendored musubi ego_adapter checkpoint to comfy token-bank keys.

Each of the 50 blocks' attention/MLP projections ships three banks (default,
body, lattice). The vendored forward scales bank b's delta by
alpha / rank * bank_multipliers[b] with the reference recipe's multipliers
(.8, 1, 1); that per-bank scale is stored here so the comfy model can apply
torch.add(org, up(down(x)), alpha=scale) unchanged.

Usage: python convert_ego_adapter.py <ego_adapter.safetensors> [<destination>]
"""
import argparse
import re
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

MULTIPLIERS = (("", "default", 0.8), ("body_", "body", 1.0), ("lattice_", "lattice", 1.0))
MODULE = re.compile(r"blocks_(\d+)_(attn_(?:qkv_proj|out_proj)|mlp_(?:fc1|fc2))")


def convert(source, destination):
    weights = load_file(source)
    out = {}
    modules = sorted(key.removeprefix("lora_unet_").rsplit(".", 2)[0] for key in weights if key.endswith(".alpha"))
    for module in modules:
        match = MODULE.fullmatch(module)
        if match is None:
            raise ValueError("Unsupported ego adapter module: {}".format(module))
        path = "blocks.{}.{}".format(match.group(1), match.group(2).replace("attn_", "attn.", 1).replace("mlp_", "mlp.", 1))
        alpha = float(weights["lora_unet_{}.alpha".format(module)].item())
        rank = weights["lora_unet_{}.lora_down.weight".format(module)].shape[0]
        for prefix, name, multiplier in MULTIPLIERS:
            for field in ("down", "up"):
                key = "lora_unet_{}.{}lora_{}.weight".format(module, prefix, field)
                if key not in weights:
                    raise ValueError("Missing ego adapter bank: {}".format(key))
                out["{}.{}_{}.weight".format(path, name, field)] = weights[key]
            out["{}.{}_scale".format(path, name)] = torch.tensor(alpha / rank * multiplier, dtype=torch.float32)
    save_file(out, destination)
    print("Wrote {} ({} tensors) from {}".format(destination, len(out), source))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path, nargs="?",
                        help="Default: <source parent>/<source stem>_comfy.safetensors")
    args = parser.parse_args()
    if args.destination is None:
        args.destination = args.source.with_name(args.source.stem + "_comfy.safetensors")
    convert(args.source, args.destination)

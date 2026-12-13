"""Exo2Ego: third-person exo video -> SAM-Body4D/Pi3X geometry -> MiniMax H3 ref2va -> first-person ego video."""
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parent / 'src'
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import casual_exo2ego.common  # bootstrap() also puts the engine, musubi-tuner, and sam_body4d dirs on sys.path.

from comfy_api.latest import ComfyExtension, io

try:
    from .nodes import NODE_LIST
except ImportError:
    NODE_LIST = []

# No module-level NODE_CLASS_MAPPINGS: the loader prefers the V1 branch whenever the
# attribute exists, even empty, and would register nothing before reaching the entrypoint.


class Exo2EgoExtension(ComfyExtension):
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return NODE_LIST


async def comfy_entrypoint() -> ComfyExtension:
    return Exo2EgoExtension()


__all__ = ["Exo2EgoExtension", "comfy_entrypoint"]
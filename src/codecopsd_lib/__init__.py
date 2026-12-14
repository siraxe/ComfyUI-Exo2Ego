"""On-Policy Codec Distillation for Efficient All-in-One Video Generation (CodecOPSD).

Authors: Boyang Wang, Kevin Blackburn-Matzen, Oindrila Saha, Matheus Gadelha, Zezhou Cheng

Copyright (c) 2026 The CodecOPSD Authors. All rights reserved.

The parts of the CodecOPSD package (src/codecopsd of the CodecOPSD repo) the ComfyUI nodes need, copied here so the
node pack installs on its own, without the repo's own dependencies (diffusers, transformers, a pinned PyTorch):

- codec_pruning/: codec pruning (codec.py and __init__.py, unchanged copies);
- configs/: the settings loader and the YAML files it reads (codec_pruning.yaml, minimax_h3_ref2va.yaml,
  minimax_h3_image.yaml), unchanged copies.

The compiled H.264 reader of codec pruning is the package codecopsd-codec (requirements.txt). Any change to the copied
files changes the masks: keep them equal to src/codecopsd of the repo.
"""

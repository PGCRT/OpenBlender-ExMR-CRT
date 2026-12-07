"""
ComfyUI-ExMR-CRT: ComfyUI custom node wrapper for twehrbein/ExMR with CRT-style AutoDL nodes.

Provides:
- AutoDL model loaders (CATEGORY: CRT/AutoDL/ExMR) matching CRT-Nodes conventions
  (Hugging Face Hub fast transfer, atomic .part writes, SHA256 checks, tqdm console progress,
   auto-unpacking of SMPL-X and chumpy-free MANO zips).
- Windows-native runtime shims (OpenCV fallback for TurboJPEG, single-process DataLoader/VO
  safety inside ComfyUI embedded Python, automatic ffmpeg PATH discovery).
- Video -> World-grounded SMPL-X motion capture node supporting native ComfyUI VIDEO,
  IMAGE batches, or raw file paths.
- Native skinned 55-bone SMPL-X GLB exporter compatible with ComfyUI Save3DAdvanced & Blender.
"""

from __future__ import annotations

import os
import sys

_ROOT = os.path.dirname(os.path.abspath(__file__))

from .py.autodl_nodes import (
    NODE_CLASS_MAPPINGS as AUTODL_NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS as AUTODL_NODE_DISPLAY_NAME_MAPPINGS,
)
from .py.exmr_nodes import (
    NODE_CLASS_MAPPINGS as EXMR_NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS as EXMR_NODE_DISPLAY_NAME_MAPPINGS,
)

NODE_CLASS_MAPPINGS = {}
NODE_CLASS_MAPPINGS.update(AUTODL_NODE_CLASS_MAPPINGS)
NODE_CLASS_MAPPINGS.update(EXMR_NODE_CLASS_MAPPINGS)

NODE_DISPLAY_NAME_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS.update(AUTODL_NODE_DISPLAY_NAME_MAPPINGS)
NODE_DISPLAY_NAME_MAPPINGS.update(EXMR_NODE_DISPLAY_NAME_MAPPINGS)

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
__version__ = "0.1.0"

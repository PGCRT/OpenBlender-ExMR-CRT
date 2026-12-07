# ComfyUI-ExMR-CRT

ComfyUI custom node wrapper for [twehrbein/ExMR](https://github.com/twehrbein/ExMR) (*Extremity Motion Refinement for Monocular Human Motion Capture*) with **CRT-style AutoDL nodes** and a native **skinned 55-bone SMPL-X GLB exporter**.

## Included Nodes

### AutoDL Nodes (`CRT/AutoDL/ExMR`)
All checkpoints are downloaded automatically with SHA256 verification and atomic writes into `<ComfyUI>/models/exmr/`:
- **ExMR All-in-One Models (CRT AutoDL)** (`CRTAutoDLExMRBundle`) — Single-node loader for `balanced`, `fast`, `accurate_simplevo`, or `accurate_dpvo`.
- **ExMR Model (CRT AutoDL)** (`CRTAutoDLExMRModel`) — `twehrbein/ExMR` (`exmr.safetensors`, `config.json`).
- **ExMR 2D Keypoints Model (CRT AutoDL)** (`CRTAutoDLExMRKeypointModel`) — `Sapiens2-1B` (`448x336` / `576x432` / `1024x768`) or `RTMW-x FP16 ONNX`.
- **ExMR Person Detector YOLO11 (CRT AutoDL)** (`CRTAutoDLExMRDetector`) — `YOLO11m` or `YOLO11x`.
- **ExMR HaMeR Hand Model (CRT AutoDL)** (`CRTAutoDLExMRHamerModel`) — HaMeR checkpoint + MANO mean params.
- **ExMR SAM 3D Body Backbone (CRT AutoDL)** (`CRTAutoDLExMRSAM3DBody`) — Uses Comfy-Org's ungated `sam_3d_body_dinov3_bf16.safetensors` / `sam_3d_body_dinov3_int8_convrot.safetensors` in `ComfyUI/models/detection/` (reuses the same checkpoint as CRT-Nodes, zero HF token required).
- **ExMR SMPL-X & MANO Setup (CRT AutoDL)** (`CRTAutoDLExMRBodyModels`) — Auto-detects and unpacks `models_smplx_v1_1.zip` and converts `mano_v1_2.zip` (`MANO_RIGHT.pkl` stripped of `chumpy` for Python 3.12+/NumPy 2).
- **ExMR DPVO Weights (CRT AutoDL)** (`CRTAutoDLExMRDPVO`) — Optional DPVO camera motion weights.

### Execution & Export Nodes (`CRT/ExMR`)
- **ExMR Assemble Models (CRT)** (`CRTExMRAssembleModels`) — Wire modular AutoDL nodes into one `EXMR_MODELS` bundle.
- **ExMR Video to 3D Motion (CRT)** (`CRTExMRRunVideo`) — Accepts ComfyUI `VIDEO` (`LoadVideo` / `Video Slice`), `IMAGE` batch, or `video_path`. Outputs world-grounded `EXMR_RESULTS`, `.bvh`, `_amass.npz`, and `results.pt`.
- **ExMR Export Skinned GLB (CRT)** (`CRTExMRExportGLB`) — Exports an animated, skinned 55-bone SMPL-X `.glb` (`FILE_3D_GLB`) compatible with ComfyUI `Save3DAdvanced` and Blender.

## One-Time Registration Assets
Only SMPL-X and MANO require free registration from MPI (all other models including SAM 3D Body DINOv3 auto-download without any token):
- Download `models_smplx_v1_1.zip` from https://smpl-x.is.tue.mpg.de
- Download `mano_v1_2.zip` from https://mano.is.tue.mpg.de
- Extract them (or drop the `.zip` files directly) anywhere inside `ComfyUI/custom_nodes/ComfyUI-ExMR-CRT/` (e.g. `body_models/smplx/SMPLX_NEUTRAL.npz` and `body_models/mano/MANO_RIGHT.pkl`) — the AutoDL node resolves them automatically relative to the custom node folder and converts `MANO_RIGHT.pkl` chumpy-free on first run.

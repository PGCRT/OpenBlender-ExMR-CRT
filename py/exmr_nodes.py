"""ComfyUI execution and export nodes for twehrbein/ExMR."""

from __future__ import annotations

import gc
import hashlib
import importlib.util
import math
import os
import shutil
import subprocess
import tempfile
import uuid
from io import BytesIO
from pathlib import Path

import folder_paths
import numpy as np
import torch

from .autodl_nodes import get_exmr_root
from .glb_exporter import build_smplx_glb
from .runtime_compat import ensure_exmr_environment


def _materialize_video_input(
    video=None,
    images: torch.Tensor | None = None,
    video_path: str = "",
    fps: float = 30.0,
    work_dir: Path | None = None,
) -> tuple[Path, bool]:
    """Resolve ComfyUI VIDEO object, IMAGE tensor batch, or file path into a local .mp4 path.

    Returns (path, is_temp_file).
    """
    if video is not None:
        # Check if ComfyUI VIDEO carries an active trim (Video Slice) or crop (Crop Video).
        # get_stream_source() returns the raw UNTRIMMED/UNCROPPED file, so we must only take
        # the zero-copy shortcut when neither trim nor crop is active!
        has_trim = False
        if hasattr(video, "get_active_trim_window"):
            try:
                t_start, t_dur = video.get_active_trim_window()
                has_trim = (float(t_start or 0.0) > 1e-6) or (float(t_dur or 0.0) > 1e-6)
            except Exception:
                has_trim = False
        has_crop = False
        if hasattr(video, "get_active_crop_rect"):
            try:
                has_crop = video.get_active_crop_rect() is not None
            except Exception:
                has_crop = False

        # ComfyUI native VIDEO object (comfy_api VideoInput / VideoFromFile)
        if hasattr(video, "get_stream_source"):
            src = video.get_stream_source()
            if isinstance(src, (str, os.PathLike)):
                if os.path.isdir(src):
                    raise ValueError(
                        f"[ComfyUI-ExMR-CRT] No video file selected in LoadVideo (got directory: {src}). "
                        "Select a video file in the Load Video node and run again."
                    )
                if not has_trim and not has_crop and os.path.isfile(src):
                    return Path(src), False
        if hasattr(video, "save_to"):
            tmp_dir = work_dir or Path(tempfile.gettempdir())
            tmp_dir.mkdir(parents=True, exist_ok=True)
            tmp_mp4 = tmp_dir / f"exmr_input_{uuid.uuid4().hex[:8]}.mp4"
            video.save_to(str(tmp_mp4))
            return tmp_mp4, True
        if isinstance(video, (str, os.PathLike)) and os.path.isfile(video):
            return Path(video), False

    if video_path and video_path.strip():
        cand = Path(video_path.strip().strip('"'))
        if cand.is_file():
            return cand, False
        in_dir = Path(folder_paths.get_input_directory())
        cand2 = in_dir / video_path.strip()
        if cand2.is_file():
            return cand2, False
        raise FileNotFoundError(f"[ComfyUI-ExMR-CRT] Video file not found: {video_path}")

    if images is not None and isinstance(images, torch.Tensor) and images.ndim == 4 and images.shape[0] > 0:
        import cv2

        tmp_dir = work_dir or Path(tempfile.gettempdir())
        tmp_dir.mkdir(parents=True, exist_ok=True)
        tmp_mp4 = tmp_dir / f"exmr_frames_{uuid.uuid4().hex[:8]}.mp4"
        frames_np = (images.detach().cpu().clamp(0.0, 1.0).numpy() * 255.0).round().astype(np.uint8)
        _, h, w, _ = frames_np.shape
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(tmp_mp4), fourcc, max(1.0, float(fps)), (w, h))
        try:
            for fr in frames_np:
                writer.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
        finally:
            writer.release()
        if not tmp_mp4.is_file() or tmp_mp4.stat().st_size == 0:
            raise RuntimeError("[ComfyUI-ExMR-CRT] Failed to write temporary MP4 from IMAGE batch")
        return tmp_mp4, True

    raise ValueError(
        "[ComfyUI-ExMR-CRT] Provide at least one video source: connect `video` (LoadVideo/Video Slice), "
        "`images` (IMAGE batch), or set `video_path`."
    )


def _wrap_comfy_file3d(glb_bytes: bytes):
    """Wrap GLB bytes in ComfyUI's native Types.File3D when available."""
    try:
        from comfy_api.latest import Types

        return Types.File3D(BytesIO(glb_bytes), file_format="glb")
    except Exception:
        return BytesIO(glb_bytes)


class CRTExMRResizeVideo:
    """Streaming ffmpeg megapixel cap for VIDEO inputs (runs BEFORE Video Slice / MoGe-3 / ExMR)."""

    CATEGORY = "CRT/ExMR"
    RETURN_TYPES = ("VIDEO", "INT", "INT")
    RETURN_NAMES = ("video", "width", "height")
    FUNCTION = "limit_resolution"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "video": ("VIDEO",),
                "max_megapixels": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.1,
                        "max": 16.0,
                        "step": 0.1,
                        "tooltip": "Downscale video via streaming ffmpeg when W*H exceeds this megapixel limit (preserves aspect ratio & FPS using minimal RAM).",
                    },
                ),
            }
        }

    def limit_resolution(self, video, max_megapixels: float = 1.0):
        ensure_exmr_environment()
        import cv2
        from comfy_api.latest import InputImpl

        temp_root = Path(folder_paths.get_temp_directory()) / "exmr_scaled"
        temp_root.mkdir(parents=True, exist_ok=True)
        src_path, is_temp = _materialize_video_input(video=video, work_dir=temp_root)

        try:
            cap = cv2.VideoCapture(str(src_path))
            try:
                ok, frame = cap.read()
                if ok and frame is not None:
                    h, w = frame.shape[:2]
                else:
                    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
                    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            finally:
                cap.release()

            if w <= 0 or h <= 0:
                return (video, w, h)

            limit_px = float(max_megapixels) * 1_000_000.0
            if limit_px <= 0.0 or (w * h) <= limit_px:
                return (video, w, h)

            scale = math.sqrt(limit_px / float(w * h))
            new_w = max(16, int(round((w * scale) / 2.0)) * 2)
            new_h = max(16, int(round((h * scale) / 2.0)) * 2)

            st = src_path.stat()
            key_src = f"{src_path.resolve()}|{st.st_size}|{st.st_mtime_ns}|{new_w}x{new_h}"
            cache_key = hashlib.sha1(key_src.encode("utf-8")).hexdigest()[:16]
            out_mp4 = temp_root / f"scaled_{cache_key}_{new_w}x{new_h}.mp4"

            if not out_mp4.is_file() or out_mp4.stat().st_size == 0:
                ffmpeg_exe = shutil.which("ffmpeg")
                if not ffmpeg_exe:
                    raise RuntimeError("[ComfyUI-ExMR-CRT] ffmpeg not found for CRTExMRResizeVideo")
                part_mp4 = temp_root / f"scaled_{cache_key}_{uuid.uuid4().hex[:6]}.part.mp4"
                cmd = [
                    ffmpeg_exe,
                    "-y",
                    "-v",
                    "error",
                    "-i",
                    str(src_path),
                    "-vf",
                    f"scale={new_w}:{new_h}:flags=area",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "veryfast",
                    "-crf",
                    "18",
                    "-pix_fmt",
                    "yuv420p",
                    "-an",
                    str(part_mp4),
                ]
                print(
                    f"[ComfyUI-ExMR-CRT] Downscaling video {w}x{h} ({w * h / 1e6:.2f} MP) -> "
                    f"{new_w}x{new_h} ({new_w * new_h / 1e6:.2f} MP) via streaming ffmpeg",
                    flush=True,
                )
                try:
                    subprocess.run(cmd, check=True)
                    os.replace(part_mp4, out_mp4)
                except Exception:
                    try:
                        part_mp4.unlink(missing_ok=True)
                    except OSError:
                        pass
                    raise

            return (InputImpl.VideoFromFile(str(out_mp4)), new_w, new_h)
        finally:
            if is_temp:
                try:
                    src_path.unlink(missing_ok=True)
                except OSError:
                    pass


class CRTExMRAssembleModels:
    """Combine modular CRT AutoDL ExMR nodes into one `EXMR_MODELS` bundle."""

    CATEGORY = "CRT/ExMR"
    RETURN_TYPES = ("EXMR_MODELS",)
    RETURN_NAMES = ("exmr_models",)
    FUNCTION = "assemble"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "exmr_weights": ("EXMR_WEIGHTS",),
                "pose_model": ("EXMR_POSE_MODEL",),
                "detector": ("EXMR_DETECTOR",),
                "hamer_model": ("EXMR_HAMER",),
                "sam3d_body": ("EXMR_SAM3D",),
                "body_models": ("EXMR_BODY_MODELS",),
            },
            "optional": {
                "dpvo_model": ("EXMR_DPVO",),
            },
        }

    def assemble(
        self,
        exmr_weights,
        pose_model,
        detector,
        hamer_model,
        sam3d_body,
        body_models,
        dpvo_model=None,
    ):
        root = exmr_weights.get("root") or str(get_exmr_root())
        return (
            {
                "checkpoint_dir": root,
                "sam3d_path": sam3d_body.get("sam3d_path", ""),
                "sam3d_filename": sam3d_body.get("sam3d_filename", ""),
                "detector": detector.get("detector", "yolo11m"),
                "pose_backend": pose_model.get("pose_backend", "sapiens2"),
                "sapiens2_resolution": pose_model.get("sapiens2_resolution", "448x336"),
                "vo": "dpvo" if dpvo_model is not None else "simplevo",
            },
        )


class CRTExMRRunVideo:
    """Run twehrbein/ExMR on a monocular video to recover world-grounded SMPL-X body + hand + foot motion."""

    CATEGORY = "CRT/ExMR"
    RETURN_TYPES = ("EXMR_RESULTS", "STRING", "STRING", "STRING", "FLOAT", "INT")
    RETURN_NAMES = ("exmr_results", "bvh_path", "amass_npz_path", "results_pt_path", "fps", "frame_count")
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "exmr_models": ("EXMR_MODELS",),
                "static_cam": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Enable if the camera does not move (skips visual odometry and gives the cleanest world trajectory).",
                    },
                ),
                "snap_to_ground": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Keep the character grounded on flat floor Y=0 (removes vertical drift over time).",
                    },
                ),
                "smoothing": (["global", "both", "none"], {"default": "global"}),
                "fps30": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Resample high-FPS (e.g. 60fps) video to 30fps before inference for faster runs.",
                    },
                ),
                "start_sec": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 3600.0, "step": 0.1}),
                "end_sec": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 3600.0,
                        "step": 0.1,
                        "tooltip": "End time in seconds (0 = full video).",
                    },
                ),
                "focal_length_mm": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 500.0,
                        "step": 0.5,
                        "tooltip": "Full-frame equivalent focal length in mm (0 = ExMR default ~53 deg FoV / 43 mm).",
                    },
                ),
                "export_fps": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 240.0,
                        "step": 1.0,
                        "tooltip": "Target FPS for exported BVH/AMASS/GLB (0 = native video FPS).",
                    },
                ),
                "filename_prefix": ("STRING", {"default": "exmr/exmr_motion", "multiline": False}),
            },
            "optional": {
                "video": ("VIDEO",),
                "images": ("IMAGE",),
                "video_path": ("STRING", {"default": "", "multiline": False}),
                "input_fps": (
                    "FLOAT",
                    {
                        "default": 30.0,
                        "min": 1.0,
                        "max": 240.0,
                        "step": 1.0,
                        "tooltip": "Only used when feeding an IMAGE tensor batch without a VIDEO container.",
                    },
                ),
                "fov_vertical_deg": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 170.0,
                        "step": 0.1,
                        "tooltip": "Optional vertical FoV in degrees (e.g. from MoGeGeometryToFOV axis=vertical). Auto-converted to 35mm equivalent focal length when focal_length_mm is 0.",
                    },
                ),
            },
        }

    @staticmethod
    def _fov_vertical_to_f_mm(video_path: Path, fov_vertical_deg: float) -> float | None:
        if not fov_vertical_deg or fov_vertical_deg <= 0.0 or fov_vertical_deg >= 179.0:
            return None
        import cv2

        cap = cv2.VideoCapture(str(video_path))
        try:
            ok, frame = cap.read()
            if ok and frame is not None:
                h, w = frame.shape[:2]
            else:
                w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
                h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        finally:
            cap.release()
        if w <= 0 or h <= 0:
            return None
        f_px = float(h) / (2.0 * math.tan(math.radians(float(fov_vertical_deg)) * 0.5))
        ff_diag = math.hypot(36.0, 24.0)
        img_diag = math.hypot(float(w), float(h))
        return max(1.0, f_px * (ff_diag / img_diag))

    def run(
        self,
        exmr_models: dict,
        static_cam: bool,
        snap_to_ground: bool,
        smoothing: str,
        fps30: bool,
        start_sec: float,
        end_sec: float,
        focal_length_mm: float,
        export_fps: float,
        filename_prefix: str,
        video=None,
        images=None,
        video_path: str = "",
        input_fps: float = 30.0,
        fov_vertical_deg: float = 0.0,
    ):
        ensure_exmr_environment()
        import comfy.model_management as mm
        from exmr.assets import Assets
        from exmr.pipeline import Options, run_video

        mm.unload_all_models()
        mm.soft_empty_cache()

        out_root = Path(folder_paths.get_output_directory())
        prefix_clean = (filename_prefix or "exmr/exmr_motion").replace("\\", "/").strip("/")
        run_dir = out_root / f"{prefix_clean}_{uuid.uuid4().hex[:8]}"
        run_dir.mkdir(parents=True, exist_ok=True)

        src_path, is_temp = _materialize_video_input(
            video=video,
            images=images,
            video_path=video_path,
            fps=input_fps,
            work_dir=run_dir,
        )

        try:
            ckpt_dir = Path(exmr_models.get("checkpoint_dir") or get_exmr_root())
            sam3d_path_str = exmr_models.get("sam3d_path", "")

            class _ComfyExMRAssets(Assets):
                @property
                def sam_3d_body(self):
                    if sam3d_path_str and Path(sam3d_path_str).is_file():
                        return Path(sam3d_path_str)
                    return super().sam_3d_body

                def check(self, pose_backend, detector, use_dpvo):
                    if sam3d_path_str and Path(sam3d_path_str).is_file():
                        required = {
                            "ExMR weights": self.exmr,
                            "SMPL-X body model": self.smplx,
                            "YOLO11 person detector": self.yolo(detector),
                            "SAM 3D Body (Comfy-Org safetensors)": Path(sam3d_path_str),
                            "HaMeR checkpoint": self.hamer / "hamer_ckpts" / "checkpoints" / "hamer.ckpt",
                            "MANO right hand model": self.hamer / "data" / "mano" / "MANO_RIGHT.pkl",
                        }
                        if pose_backend == "sapiens2":
                            required["Sapiens2 1B pose weights"] = self.sapiens2
                        elif pose_backend == "rtmw":
                            required["RTMW-x ONNX model"] = self.rtmw
                        if use_dpvo:
                            required["DPVO weights"] = self.dpvo
                        missing = [f"  - {n}: {p}" for n, p in required.items() if not p.exists()]
                        if missing:
                            raise FileNotFoundError(
                                "Missing ExMR model files:\n" + "\n".join(missing)
                            )
                        return
                    return super().check(pose_backend, detector, use_dpvo)

            assets = _ComfyExMRAssets(ckpt_dir)
            resolved_f_mm = float(focal_length_mm) if focal_length_mm > 0.0 else None
            if resolved_f_mm is None and fov_vertical_deg > 0.0:
                resolved_f_mm = self._fov_vertical_to_f_mm(src_path, fov_vertical_deg)
                if resolved_f_mm is not None:
                    print(
                        f"[ComfyUI-ExMR-CRT] Converted MoGe vertical FoV {fov_vertical_deg:.2f} deg -> "
                        f"f_mm={resolved_f_mm:.2f} mm",
                        flush=True,
                    )

            vo_choice = exmr_models.get("vo", "simplevo")
            if vo_choice == "dpvo" and not bool(static_cam) and importlib.util.find_spec("dpvo") is None:
                print(
                    "[ComfyUI-ExMR-CRT] DPVO CUDA extension is not installed on Windows; "
                    "falling back to SimpleVO (native pycolmap + SIFT).",
                    flush=True,
                )
                vo_choice = "simplevo"

            opts = Options(
                pose_backend=exmr_models.get("pose_backend", "sapiens2"),
                sapiens2_resolution=exmr_models.get("sapiens2_resolution", "448x336"),
                detector=exmr_models.get("detector", "yolo11m"),
                static_cam=bool(static_cam),
                vo=vo_choice,
                start=float(start_sec) if start_sec > 0.0 else None,
                end=float(end_sec) if end_sec > 0.0 else None,
                f_mm=resolved_f_mm,
                fps30=bool(fps30),
                snap_to_ground=bool(snap_to_ground),
                export_fps=float(export_fps) if export_fps > 0.0 else None,
                smoothing=str(smoothing),
                render=False,
                keep_frames=False,
            )

            print(
                f"[ComfyUI-ExMR-CRT] Running ExMR on {src_path.name} "
                f"(detector={opts.detector}, pose={opts.pose_backend}, static_cam={opts.static_cam}, "
                f"snap_to_ground={opts.snap_to_ground})",
                flush=True,
            )
            results = run_video(src_path, run_dir, options=opts, assets=assets)
        finally:
            if is_temp:
                try:
                    src_path.unlink(missing_ok=True)
                except OSError:
                    pass
            try:
                mm.soft_empty_cache()
            except Exception:
                pass
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()

        stem = src_path.stem
        bvh_path = str(run_dir / f"{stem}.bvh")
        amass_path = str(run_dir / f"{stem}_amass.npz")
        results_pt_path = str(run_dir / "results.pt")
        out_fps = float(export_fps) if export_fps > 0.0 else float(results.get("fps", 30.0))
        num_frames = int(results["smplx_global"]["transl"].shape[0])

        payload = {
            "results": results,
            "checkpoint_dir": str(ckpt_dir),
            "smplx_path": str(assets.smplx),
            "output_dir": str(run_dir),
            "stem": stem,
            "fps": float(results.get("fps", 30.0)),
            "export_fps": out_fps,
            "bvh_path": bvh_path,
            "amass_npz_path": amass_path,
            "results_pt_path": results_pt_path,
        }
        return (payload, bvh_path, amass_path, results_pt_path, out_fps, num_frames)


class CRTExMRExportGLB:
    """Export ExMR world-grounded SMPL-X results to an animated skinned 55-bone GLB (for Save3DAdvanced / Blender)."""

    CATEGORY = "CRT/ExMR"
    RETURN_TYPES = ("FILE_3D_GLB", "STRING")
    RETURN_NAMES = ("model_3d", "glb_path")
    FUNCTION = "export_glb"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "exmr_results": ("EXMR_RESULTS",),
                "space": (["global", "incam"], {"default": "global"}),
                "export_fps": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 240.0,
                        "step": 1.0,
                        "tooltip": "Override output GLB frame rate (0 = use ExMR result FPS).",
                    },
                ),
                "filename_prefix": ("STRING", {"default": "3d/exmr_rig", "multiline": False}),
            }
        }

    def export_glb(self, exmr_results: dict, space: str, export_fps: float, filename_prefix: str):
        ensure_exmr_environment()
        from exmr.body_models.smplx_model import SmplxModel
        from exmr.export import resample_motion

        results = exmr_results["results"]
        key = "smplx_global" if space == "global" else "smplx_incam"
        motion = results[key]
        src_fps = float(exmr_results.get("fps", results.get("fps", 30.0)))
        target_fps = float(export_fps) if export_fps > 0.0 else float(exmr_results.get("export_fps", src_fps))
        if abs(target_fps - src_fps) > 1e-3:
            motion = resample_motion(motion, src_fps, target_fps)

        smplx_path = Path(exmr_results["smplx_path"])
        smplx_model = SmplxModel(smplx_path)
        glb_bytes = build_smplx_glb(
            motion,
            smplx_model,
            fps=target_fps,
            rig_name=f"ExMR_{exmr_results.get('stem', 'Rig')}",
        )

        out_root = Path(folder_paths.get_output_directory())
        rel = (filename_prefix or "3d/exmr_rig").replace("\\", "/").strip("/")
        dest = out_root / f"{rel}_{uuid.uuid4().hex[:8]}.glb"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(glb_bytes)
        print(f"[ComfyUI-ExMR-CRT] Exported skinned SMPL-X GLB ({len(glb_bytes) / 1e6:.2f} MB): {dest}", flush=True)

        return (_wrap_comfy_file3d(glb_bytes), str(dest))


NODE_CLASS_MAPPINGS = {
    "CRTExMRResizeVideo": CRTExMRResizeVideo,
    "CRTExMRAssembleModels": CRTExMRAssembleModels,
    "CRTExMRRunVideo": CRTExMRRunVideo,
    "CRTExMRExportGLB": CRTExMRExportGLB,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "CRTExMRResizeVideo": "ExMR Limit Video Resolution (CRT)",
    "CRTExMRAssembleModels": "ExMR Assemble Models (CRT)",
    "CRTExMRRunVideo": "ExMR Video to 3D Motion (CRT)",
    "CRTExMRExportGLB": "ExMR Export Skinned GLB (CRT)",
}

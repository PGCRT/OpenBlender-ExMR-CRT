"""Windows-native & ComfyUI-embedded-Python runtime shims for twehrbein/ExMR."""

from __future__ import annotations

import gc
import os
import shutil
import sys
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

_SHIMS_APPLIED = False

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
VENDOR_EXMR_ROOT = PACKAGE_ROOT / "vendor" / "ExMR"
VENDOR_SAM3D_ROOT = VENDOR_EXMR_ROOT / "third_party" / "sam-3d-body"


def _ensure_ffmpeg_on_path() -> None:
    """Make sure `ffmpeg` is resolvable via subprocess on Windows."""
    if shutil.which("ffmpeg"):
        return
    try:
        import imageio_ffmpeg

        exe = Path(imageio_ffmpeg.get_ffmpeg_exe())
        if exe.is_file():
            # If the binary is named ffmpeg-win-x86_64-*.exe, create a lightweight
            # sibling copy/shim or directory containing ffmpeg.exe when needed.
            if exe.name.lower() == "ffmpeg.exe":
                os.environ["PATH"] = str(exe.parent) + os.pathsep + os.environ.get("PATH", "")
                return
            shim_dir = PACKAGE_ROOT / ".ffmpeg_bin"
            shim_dir.mkdir(parents=True, exist_ok=True)
            target = shim_dir / "ffmpeg.exe"
            if not target.is_file():
                shutil.copy2(exe, target)
            os.environ["PATH"] = str(shim_dir) + os.pathsep + os.environ.get("PATH", "")
    except Exception:
        pass


def _install_turbojpeg_fallback() -> None:
    """If PyTurboJPEG / libjpeg-turbo DLL is unavailable on Windows, provide an OpenCV shim."""
    try:
        from turbojpeg import TJPF_RGB, TurboJPEG  # noqa: F401

        TurboJPEG()
        return
    except Exception:
        pass

    import cv2
    import numpy as np

    mod = types.ModuleType("turbojpeg")
    mod.TJPF_RGB = 0
    mod.TJPF_BGR = 1

    class _Cv2TurboJPEG:
        def decode(self, jpeg_buf, pixel_format=0):
            arr = np.frombuffer(jpeg_buf, dtype=np.uint8)
            bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if bgr is None:
                raise RuntimeError("Failed to decode JPEG buffer via OpenCV fallback")
            if pixel_format == mod.TJPF_RGB:
                return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            return bgr

    mod.TurboJPEG = _Cv2TurboJPEG
    sys.modules["turbojpeg"] = mod


def _install_pyrender_fallback() -> None:
    """Stub `pyrender` when absent: HaMeR imports it for type annotations even with init_renderer=False."""
    if "pyrender" in sys.modules:
        return
    try:
        import pyrender  # noqa: F401
        return
    except Exception:
        pass

    mod = types.ModuleType("pyrender")

    class _Stub:
        def __init__(self, *args, **kwargs):
            pass

    for name in (
        "Node",
        "Scene",
        "Mesh",
        "DirectionalLight",
        "PointLight",
        "IntrinsicsCamera",
        "OffscreenRenderer",
        "MetallicRoughnessMaterial",
        "RenderFlags",
    ):
        setattr(mod, name, _Stub)
    sys.modules["pyrender"] = mod


def _ensure_dependencies_installed() -> None:
    """Auto-install any missing ExMR inference deps on first use (0 ms when already present)."""
    try:
        import importlib.util

        install_py = PACKAGE_ROOT / "install.py"
        if not install_py.is_file():
            return
        required = ("smplx", "lap", "pycolmap", "prettytable", "termcolor", "yacs", "roma", "trimesh", "hamer", "sapiens")
        if all(importlib.util.find_spec(m) is not None for m in required):
            return
        spec = importlib.util.spec_from_file_location("_ob_exmr_install", str(install_py))
        if spec and spec.loader:
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            mod.install_missing_dependencies()
    except Exception as exc:
        print(f"[OpenBlender-ExMR-CRT] Dependency auto-check warning: {exc}", flush=True)


def ensure_exmr_environment() -> Path:
    """Add vendored ExMR to sys.path and apply safe Windows/ComfyUI runtime shims once."""
    global _SHIMS_APPLIED

    _ensure_dependencies_installed()

    if not VENDOR_EXMR_ROOT.is_dir():
        raise RuntimeError(
            f"[ComfyUI-ExMR-CRT] Vendored ExMR repo not found at {VENDOR_EXMR_ROOT}.\n"
            "Run inside ComfyUI-ExMR-CRT:\n"
            "  git clone --recursive https://github.com/twehrbein/ExMR.git vendor/ExMR"
        )

    for p in (str(VENDOR_EXMR_ROOT), str(VENDOR_SAM3D_ROOT)):
        if os.path.isdir(p) and p not in sys.path:
            sys.path.insert(0, p)

    if _SHIMS_APPLIED:
        return VENDOR_EXMR_ROOT

    _ensure_ffmpeg_on_path()
    _install_turbojpeg_fallback()
    _install_pyrender_fallback()

    if sys.platform == "win32":
        # 1. Avoid ProcessPoolExecutor spawning duplicate ComfyUI processes on Windows.
        try:
            import exmr.pipeline as exmr_pipeline

            def _win_in_background(fn, *args):
                executor = ThreadPoolExecutor(1)
                future = executor.submit(fn, *args)
                executor.shutdown(wait=False)
                return future

            exmr_pipeline._in_background = _win_in_background
        except Exception:
            pass

        # 2. Avoid PyTorch DataLoader(num_workers=8) spawning ComfyUI child processes on Windows.
        try:
            import exmr.preprocessing.body_features as bf

            _orig_bf_init = bf.SamBodyFeatures.__init__

            def _win_bf_init(self, checkpoint_dir, fp16=False, batch_size=32, num_workers=8, device="cuda"):
                return _orig_bf_init(self, checkpoint_dir, fp16=fp16, batch_size=batch_size, num_workers=0, device=device)

            bf.SamBodyFeatures.__init__ = _win_bf_init
        except Exception:
            pass

        try:
            import exmr.preprocessing.hand_features as hf

            _orig_hf_init = hf.HamerHandFeatures.__init__

            def _win_hf_init(self, data_dir, fp16=True, batch_size=16, num_workers=8, device="cuda"):
                return _orig_hf_init(self, data_dir, fp16=fp16, batch_size=batch_size, num_workers=0, device=device)

            hf.HamerHandFeatures.__init__ = _win_hf_init
        except Exception:
            pass

        try:
            import exmr.preprocessing.keypoints.sapiens2 as s2

            _orig_s2_init = s2.Sapiens2Keypoints.__init__

            def _win_s2_init(self, checkpoint, resolution="1024x768", num_workers=2, device="cuda:0"):
                return _orig_s2_init(self, checkpoint, resolution=resolution, num_workers=0, device=device)

            s2.Sapiens2Keypoints.__init__ = _win_s2_init
        except Exception:
            pass

        try:
            import exmr.preprocessing.keypoints.rtmw as rtmw_mod

            _orig_rtmw_init = rtmw_mod.RTMWKeypoints.__init__

            def _win_rtmw_init(self, checkpoint, sha256=None, batch_size=32, num_workers=8, device_id=0):
                return _orig_rtmw_init(self, checkpoint, sha256=sha256, batch_size=batch_size, num_workers=0, device_id=device_id)

            rtmw_mod.RTMWKeypoints.__init__ = _win_rtmw_init
        except Exception:
            pass

        # 3. Guard glibc srand() call inside SimpleVO._reset_random_state on Windows.
        try:
            import ctypes
            import ctypes.util
            import cv2
            import pycolmap
            import exmr.preprocessing.visual_odometry as vo_mod

            def _win_reset_random_state():
                pycolmap.set_random_seed(0)
                libc_name = ctypes.util.find_library("c") or "msvcrt"
                try:
                    ctypes.CDLL(libc_name).srand(1)
                except Exception:
                    pass
                cv2.setRNGSeed(0)

            vo_mod._reset_random_state = _win_reset_random_state
        except Exception:
            pass

    _harden_simplevo_empty_frames()
    _install_comfy_sam3d_body_bridge()
    _SHIMS_APPLIED = True
    return VENDOR_EXMR_ROOT


def _harden_simplevo_empty_frames() -> None:
    """Prevent SimpleVO from crashing on black/fade/featureless frames where SIFT finds <2 keypoints."""
    try:
        import cv2
        import numpy as np
        import pycolmap
        from tqdm import tqdm
        import exmr.preprocessing.visual_odometry as vo_mod
    except Exception:
        return

    if getattr(vo_mod, "_CRT_HARDENED_MATCH", False):
        return

    def _safe_match(features0, features1):
        (kp0, des0), (kp1, des1) = features0, features1
        if des0 is None or des1 is None or len(des0) < 2 or len(des1) < 2:
            empty = np.empty((0, 2), dtype=np.float32)
            return empty, empty
        d0 = np.ascontiguousarray(des0, dtype=np.float32)
        d1 = np.ascontiguousarray(des1, dtype=np.float32)
        flann = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=50))
        raw = flann.knnMatch(d0, d1, k=2)
        good = [pair[0] for pair in raw if len(pair) == 2 and pair[0].distance < 0.7 * pair[1].distance]
        if not good:
            empty = np.empty((0, 2), dtype=np.float32)
            return empty, empty
        pts0 = np.float32([kp0[m.queryIdx].pt for m in good]).reshape(-1, 2)
        pts1 = np.float32([kp1[m.trainIdx].pt for m in good]).reshape(-1, 2)
        return pts0, pts1

    def _safe_poses(self, frame_dir):
        vo_mod._reset_random_state()
        paths = vo_mod.frame_paths(frame_dir)
        sample_idxs = sorted({*range(0, len(paths), self.step), len(paths) - 1})
        frames = [
            cv2.cvtColor(
                cv2.resize(img, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA),
                cv2.COLOR_BGR2RGB,
            )
            for img in vo_mod.read_frames([paths[i] for i in sample_idxs])
        ]
        H, W = frames[0].shape[:2]
        focal_length = (W**2 + H**2) ** 0.5 / (24**2 + 36**2) ** 0.5 * self.f_mm
        camera = pycolmap.Camera(
            camera_id=0,
            model="SIMPLE_PINHOLE",
            width=W,
            height=H,
            params=[focal_length, W / 2, H / 2],
        )
        options = pycolmap.TwoViewGeometryOptions(
            min_num_inliers=10,
            min_E_F_inlier_ratio=0.8,
            max_H_inlier_ratio=0.9,
            compute_relative_pose=True,
        )

        T_w2c = [np.eye(4)]
        features = self._features(frames[0])
        for frame in tqdm(frames[1:], desc="Visual odometry", disable=not self.progress):
            prev, features = features, self._features(frame)
            pts0, pts1 = _safe_match(prev, features)
            T_delta = np.eye(4)
            if len(pts0) >= 10:
                matches = np.stack([np.arange(len(pts0)), np.arange(len(pts0))], axis=-1)
                try:
                    answer = pycolmap.estimate_calibrated_two_view_geometry(
                        camera,
                        pts0.astype(np.float64),
                        camera,
                        pts1.astype(np.float64),
                        matches=matches,
                        options=options,
                    )
                    if answer is not None and getattr(answer, "cam2_from_cam1", None) is not None:
                        mat = answer.cam2_from_cam1.matrix().astype(np.float32)
                        if np.isfinite(mat).all():
                            T_delta[:3] = mat
                except Exception:
                    pass
            T_w2c.append(T_delta @ T_w2c[-1])

        return vo_mod._interpolate_poses(T_w2c, sample_idxs)

    vo_mod._match = _safe_match
    vo_mod.SimpleVO.poses = _safe_poses
    vo_mod._CRT_HARDENED_MATCH = True


def _install_comfy_sam3d_body_bridge() -> None:
    """Allow ExMR's SamBodyFeatures to load Comfy-Org's ungated .safetensors natively via ComfyUI."""
    try:
        import torch
        import exmr.preprocessing.body_features as bf
    except Exception:
        return

    if getattr(bf, "_CRT_COMFY_BRIDGE", False):
        return

    _OrigSamBodyFeatures = bf.SamBodyFeatures

    class ComfySamBodyFeatures:
        """Drop-in replacement for ExMR's SamBodyFeatures using ComfyUI's native SAM3DBody loader.

        When `checkpoint_dir` points to a Comfy-Org `.safetensors` file (e.g.
        `models/detection/sam_3d_body_dinov3_bf16.safetensors` or `_int8_convrot.safetensors`),
        loads it directly through ComfyUI's ungated `SAM3DBody_Loader` with zero HF token and
        zero torch.hub DINOv3 download. Falls back to upstream ExMR `SamBodyFeatures` if given
        a legacy `facebook/sam-3d-body-dinov3` directory.
        """

        TOKEN_DIM = 1024

        def __init__(self, checkpoint_dir, fp16=False, batch_size=8, num_workers=0, device="cuda"):
            ckpt = Path(checkpoint_dir)
            if ckpt.is_dir() and (ckpt / "model.ckpt").is_file():
                self._legacy = _OrigSamBodyFeatures(
                    ckpt, fp16=fp16, batch_size=min(int(batch_size), 8), num_workers=0, device=device
                )
                return

            self._legacy = None
            import comfy.model_management as mm
            from comfy_extras.nodes_sam3d_body import SAM3DBody_Loader

            self._mm = mm
            # Cap chunk size at 8 to prevent RAM/VRAM spikes on 4K videos (3840x2160).
            self.batch_size = max(1, min(int(batch_size), 8))
            self.device = mm.get_torch_device()

            # Load via ComfyUI's native SAM3DBody_Loader (handles BF16 & INT8 ConvRot)
            res = SAM3DBody_Loader.execute(model_file=ckpt.name)
            self.patcher = res.result[0] if isinstance(res.result, (tuple, list)) else res.result
            self.model = self.patcher.model
            self._tokens = None
            self._hook = self.model.decoder.register_forward_hook(self._store_tokens)

        def _store_tokens(self, _module, _inputs, output):
            self._tokens = output[0].detach()

        @torch.no_grad()
        def __call__(self, frame_dir, bbx_xyxy, K_fullimg):
            if self._legacy is not None:
                return self._legacy(frame_dir, bbx_xyxy, K_fullimg)

            import cv2
            import torch
            from tqdm import tqdm
            from comfy.ldm.sam3d_body.utils import prepare_batch

            frame_dir = Path(frame_dir)
            L = int(len(bbx_xyxy))
            bs = min(self.batch_size, max(1, L))
            mem_req = self.model.memory_used_forward(bs, with_hand_refinement=False)
            self._mm.load_models_gpu([self.patcher], memory_required=mem_req)

            tokens = torch.zeros((L, self.TOKEN_DIM), dtype=torch.float32)
            input_size = tuple(self.model.image_size)
            try:
                with tqdm(total=L, desc="SAM 3D Body features (Comfy-Org)", unit="frame") as pbar:
                    for start in range(0, L, bs):
                        end = min(L, start + bs)
                        imgs = []
                        for idx in range(start, end):
                            bgr = cv2.imread(str(frame_dir / f"{idx:06d}.jpg"))
                            if bgr is None:
                                raise RuntimeError(f"Could not read frame {frame_dir / f'{idx:06d}.jpg'}")
                            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                            imgs.append(torch.from_numpy(rgb))

                        boxes_chunk = bbx_xyxy[start:end].float()
                        cam_int = K_fullimg[start : start + 1].float()
                        batch = prepare_batch(
                            imgs,
                            boxes_chunk,
                            input_size=input_size,
                            bbox_padding=1.25,
                            aspect_ratio=0.75,
                            masks=None,
                            masks_score=None,
                            cam_int=cam_int,
                        )
                        for k, v in batch.items():
                            if isinstance(v, torch.Tensor):
                                batch[k] = v.to(self.device, non_blocking=True)

                        self.model._initialize_batch(batch)
                        self.model.forward_step(batch, decoder_type="body")
                        tokens[start:end] = self._tokens[:, 0].float().cpu()
                        self._tokens = None
                        del imgs, batch, boxes_chunk, cam_int
                        pbar.update(end - start)
            finally:
                try:
                    self._hook.remove()
                except Exception:
                    pass
                self._tokens = None
                self.model = None
                self.patcher = None
                try:
                    self._mm.unload_all_models()
                    self._mm.soft_empty_cache()
                except Exception:
                    pass
                gc.collect()

            if not torch.isfinite(tokens).all():
                raise RuntimeError("Non-finite SAM 3D Body features from Comfy-Org backbone.")
            return tokens

    bf.SamBodyFeatures = ComfySamBodyFeatures
    bf._CRT_COMFY_BRIDGE = True

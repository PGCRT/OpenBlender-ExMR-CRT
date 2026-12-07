"""CRT-style AutoDL nodes for twehrbein/ExMR.

All models are stored under `<ComfyUI>/models/exmr/` following ExMR's exact
`exmr/assets.py` directory layout so ExMR's `Assets(root)` works out of the box.
"""

from __future__ import annotations

import hashlib
import io
import os
import pickle
import shutil
import tempfile
import zipfile
from pathlib import Path

import folder_paths
import numpy as np
import scipy.sparse
import torch

from .download_utils import (
    download_hf_file,
    verify_sha256,
)

# ---------------------------------------------------------------------------
# Pinned upstream revisions & checksums (matching twehrbein/ExMR download_models.py)
# ---------------------------------------------------------------------------

EXMR_REPO, EXMR_REVISION = "twehrbein/ExMR", "8debd2e34262fcc63384f7e04d39ca784b0aec21"
SAPIENS2_REPO, SAPIENS2_REVISION = (
    "facebook/sapiens2-pose-1b",
    "f5fed8b97b99698d5eea1d14ff0855d0b4c3f000",
)
COMFY_SAM3D_MODELS = {
    "BF16": {
        "filename": "sam_3d_body_dinov3_bf16.safetensors",
        "repo_id": "Comfy-Org/sam-3d-body",
        "repo_path": "detection/sam_3d_body_dinov3_bf16.safetensors",
    },
    "INT8 ConvRot": {
        "filename": "sam_3d_body_dinov3_int8_convrot.safetensors",
        "repo_id": "Comfy-Org/sam-3d-body",
        "repo_path": "detection/sam_3d_body_dinov3_int8_convrot.safetensors",
    },
}
YOLO_REPO = "Ultralytics/YOLO11"
HAMER_SPACE, HAMER_SPACE_REVISION = (
    "geopavlakos/HaMeR",
    "aabc78ee4fd1f1ccf1a55fdd4225bf84df0e680a",
)
RTMW_SHA256 = "957ddb5ed34576593a918b3e514003ab9cc85d037309b9a23d9e0209530e98ed"
MANO_RIGHT_ARRAYS_SHA256 = "a7a63a5c0b352fbf7e1b8a565e353e126c63066de0cc0c9f8af031dff59d98c2"

SHA256: dict[str, str | tuple[str, ...]] = {
    "exmr/exmr.safetensors": "8d3947310c30444ec59dae4662574d7a32bf83af30320eeac87146529ff2fda5",
    "exmr/config.json": "b29ad86d7916a7f54154c1a20fb07d3bc9d794da4d671c88ba0cf75a5cec8c43",
    "body_models/smplx/SMPLX_NEUTRAL.npz": (
        "376021446ddc86e99acacd795182bbef903e61d33b76b9d8b359c2b0865bd992"
    ),
    "yolo/yolo11m.pt": "d5ffc1a674953a08e11a8d21e022781b1b23a19b730afc309290bd9fb5305b95",
    "yolo/yolo11x.pt": "7bc158aa95c0ebfdd87f70f01653c1131b93e92522dbe15c228bcd742e773a24",
    "sapiens2/sapiens2_1b_pose.safetensors": (
        "2dab7014a17e99e460c18817325a71dd7a81ce48d87027f01c2ee7d7b3af969f"
    ),
    "rtmw/rtmw-x_384x288_fp16.onnx": RTMW_SHA256,
    "sam-3d-body-dinov3/model.ckpt": (
        "b5a2f9d305dd02626b967aa2e86021fba07065df66ce7a7e00ffb9664f150abf"
    ),
    "sam-3d-body-dinov3/model_config.yaml": (
        "1012fc3f39cb5e90e3f8fbadf7bded31604bfafdce0321d17a7c1a2d3f08b88d"
    ),
    "sam-3d-body-dinov3/assets/mhr_model.pt": (
        "352e271a6c42729c68554ceaea0c955e866970160c31e35506d782dc0f7377bc"
    ),
    "hamer/hamer_ckpts/checkpoints/hamer.ckpt": (
        "e5cc06f294d88a92dee24e603480aab04de532b49f0e08200804ee7d90e16f53"
    ),
    "hamer/hamer_ckpts/model_config.yaml": (
        "0e5eeb82752e47dfd01db8e13ccc4c5eba9bf83f53da8285523b8d3e87247aa3",
        "2217f6bcf27ae4c074e2a33a3409d822bbfd02931373deedb9f71287adeabe16",
    ),
    "hamer/hamer_ckpts/dataset_config.yaml": (
        "392d10aece296152769328f14bb1c0137d6ea2f50f7e69f716ee00e9ad6ac343"
    ),
    "hamer/data/mano_mean_params.npz": (
        "efc0ec58e4a5cef78f3abfb4e8f91623b8950be9eff8b8e0dbb0d036ebc63988"
    ),
    "dpvo/dpvo.pth": "30d02dc2b88a321cf99aad8e4ea1152a44d791b5b65bf95ad036922819c0ff12",
}


def get_exmr_root() -> Path:
    """Return `<ComfyUI>/models/exmr` and register it with ComfyUI `folder_paths`."""
    root = Path(folder_paths.models_dir) / "exmr"
    root.mkdir(parents=True, exist_ok=True)
    try:
        folder_paths.add_model_folder_path("exmr", str(root))
    except Exception:
        pass
    return root


# ---------------------------------------------------------------------------
# Pure-Python chumpy-free MANO_RIGHT.pkl converter (Python 3.12+/NumPy 2 safe)
# ---------------------------------------------------------------------------


class _ChumpyStub:
    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        self.state = state


class _ManoUnpickler(pickle.Unpickler):
    ALLOWED = {
        ("numpy", "ndarray"),
        ("numpy", "dtype"),
        ("numpy.core.multiarray", "_reconstruct"),
        ("numpy._core.multiarray", "_reconstruct"),
        ("scipy.sparse.csc", "csc_matrix"),
        ("scipy.sparse._csc", "csc_matrix"),
        ("__builtin__", "set"),
        ("builtins", "set"),
        ("__builtin__", "object"),
        ("builtins", "object"),
        ("copy_reg", "_reconstructor"),
        ("copyreg", "_reconstructor"),
    }

    def find_class(self, module, name):
        if module in ("chumpy.ch", "chumpy.reordering"):
            return type(name, (_ChumpyStub,), {})
        if (module, name) not in self.ALLOWED:
            raise pickle.UnpicklingError(f"Unexpected object in MANO pickle: {module}.{name}")
        if name == "csc_matrix":
            return scipy.sparse.csc_matrix
        return super().find_class(module, name)


def _resolve_chumpy(obj):
    kind, state = type(obj).__name__, obj.state
    if kind == "Ch":
        return np.asarray(state["x"])
    if kind == "Select":
        a = _resolve_chumpy(state["a"])
        return a.ravel()[np.asarray(state["idxs"]).ravel()].reshape(state["preferred_shape"])
    raise RuntimeError(f"Unsupported chumpy object in MANO model: {kind}")


def _load_mano_chumpy_free(source) -> dict:
    if isinstance(source, (str, Path)):
        with open(source, "rb") as fh:
            return _load_mano_chumpy_free(fh)
    model = _ManoUnpickler(source, encoding="latin1").load()
    for k, v in model.items():
        if isinstance(v, _ChumpyStub):
            model[k] = _resolve_chumpy(v)
    return model


def _mano_arrays_sha256(model: dict) -> str:
    digest = hashlib.sha256()
    for key in sorted(model):
        value = model[key]
        if scipy.sparse.issparse(value):
            value = value.toarray()
        value = np.ascontiguousarray(value) if isinstance(value, np.ndarray) else str(value)
        digest.update(key.encode() + b"\0")
        if isinstance(value, np.ndarray):
            digest.update(f"{value.dtype.str}{value.shape}".encode() + value.tobytes())
        else:
            digest.update(value.encode())
    return digest.hexdigest()


def _find_zip_member(zf: zipfile.ZipFile, suffix: str) -> str:
    matches = [n for n in zf.namelist() if n.replace("\\", "/").endswith(suffix)]
    if len(matches) != 1:
        raise RuntimeError(f"Expected 1 '*/{suffix}' inside {zf.filename}, found {matches}")
    return matches[0]


# ---------------------------------------------------------------------------
# Individual component ensure helpers
# ---------------------------------------------------------------------------


def ensure_exmr_weights(root: Path | None = None) -> Path:
    root = root or get_exmr_root()
    for filename, rel in (
        ("exmr.safetensors", "exmr/exmr.safetensors"),
        ("config.json", "exmr/config.json"),
    ):
        download_hf_file(
            EXMR_REPO,
            filename,
            root / rel,
            revision=EXMR_REVISION,
            expected_sha256=SHA256[rel],
            label=rel,
        )
    return root / "exmr" / "exmr.safetensors"


def ensure_detector(detector: str = "yolo11m", root: Path | None = None) -> Path:
    root = root or get_exmr_root()
    if detector not in ("yolo11m", "yolo11x"):
        raise ValueError(f"Unknown ExMR detector: {detector!r}")
    rel = f"yolo/{detector}.pt"
    download_hf_file(
        YOLO_REPO,
        f"{detector}.pt",
        root / rel,
        revision="main",
        expected_sha256=SHA256[rel],
        label=rel,
    )
    return root / rel


def ensure_keypoints(pose_backend: str = "sapiens2", root: Path | None = None) -> Path:
    root = root or get_exmr_root()
    if pose_backend == "sapiens2":
        rel = "sapiens2/sapiens2_1b_pose.safetensors"
        download_hf_file(
            SAPIENS2_REPO,
            "sapiens2_1b_pose.safetensors",
            root / rel,
            revision=SAPIENS2_REVISION,
            expected_sha256=SHA256[rel],
            label=rel,
        )
        return root / rel
    if pose_backend == "rtmw":
        rel = "rtmw/rtmw-x_384x288_fp16.onnx"
        download_hf_file(
            EXMR_REPO,
            "rtmw-x_384x288_fp16.onnx",
            root / rel,
            revision=EXMR_REVISION,
            expected_sha256=SHA256[rel],
            label=rel,
        )
        return root / rel
    raise ValueError(f"Unknown pose_backend: {pose_backend!r}")


def ensure_comfy_sam3d_body(variant: str = "BF16") -> Path:
    """Download/reuse Comfy-Org's ungated SAM 3D Body DINOv3 safetensors in `models/detection/`."""
    spec = COMFY_SAM3D_MODELS.get(variant) or COMFY_SAM3D_MODELS["BF16"]
    det_dir = Path(folder_paths.models_dir) / "detection"
    det_dir.mkdir(parents=True, exist_ok=True)
    dest = det_dir / spec["filename"]
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    download_hf_file(
        spec["repo_id"],
        spec["repo_path"],
        dest,
        revision="main",
        label=spec["filename"],
    )
    return dest


def ensure_hamer(root: Path | None = None) -> Path:
    root = root or get_exmr_root()
    hamer_rels = [rel for rel in SHA256 if rel.startswith("hamer/")]
    missing = [rel for rel in hamer_rels if not (root / rel).is_file()]
    for rel in missing:
        hf_name = f"_DATA/{rel.removeprefix('hamer/')}"
        download_hf_file(
            HAMER_SPACE,
            hf_name,
            root / rel,
            revision=HAMER_SPACE_REVISION,
            repo_type="space",
            expected_sha256=SHA256[rel],
            label=rel,
        )
    return root / "hamer"


def ensure_dpvo(root: Path | None = None) -> Path:
    """Resolve `dpvo.pth` strictly from the local custom-node folder or `models/exmr/dpvo/`."""
    root = root or get_exmr_root()
    rel = "dpvo/dpvo.pth"
    dest = root / rel
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    local_pth = _find_local_file("dpvo.pth", [PACKAGE_ROOT, root])
    if local_pth is not None:
        verify_sha256(local_pth, SHA256[rel])
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(local_pth, dest)
        print(f"[CRT-ExMR AutoDL] Installed local DPVO weights: {dest}", flush=True)
        return dest
    raise FileNotFoundError(
        f"[CRT-ExMR AutoDL] Local DPVO weights (`dpvo.pth`) not found inside `{PACKAGE_ROOT / 'dpvo'}` "
        f"or `{dest.parent}`. Note: on Windows you do not need DPVO — ExMR uses SimpleVO natively "
        f"for moving cameras (`static_cam = False`)."
    )


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def _find_local_file(target_name: str, search_roots: list[Path]) -> Path | None:
    """Find an already-extracted file (case-insensitive) inside relative custom-node / model folders."""
    target_low = target_name.lower()
    for base in search_roots:
        if not base.is_dir():
            continue
        for root_dir, dirs, files in os.walk(base):
            # Skip vendored source repos & caches
            dirs[:] = [d for d in dirs if d not in ("vendor", "__pycache__", ".git", "workflows")]
            for fn in files:
                if fn.lower() == target_low:
                    return Path(root_dir) / fn
    return None


def _auto_find_archive(search_roots: list[Path], default_names: tuple[str, ...]) -> Path | None:
    for d in search_roots:
        if not d.is_dir():
            continue
        for name in default_names:
            cand = d / name
            if cand.is_file():
                return cand
    return None


def ensure_body_models(root: Path | None = None) -> tuple[Path, Path]:
    """Ensure `SMPLX_NEUTRAL.npz` & chumpy-free `MANO_RIGHT.pkl` exist in `models/exmr/`.

    Automatically discovers extracted files OR `.zip` archives relative to the custom node folder
    (`ComfyUI-ExMR-CRT/`), `ComfyUI/models/exmr/`, or `~/Downloads` — zero manual path widgets.
    """
    root = root or get_exmr_root()
    smplx_rel = "body_models/smplx/SMPLX_NEUTRAL.npz"
    smplx_dest = root / smplx_rel
    mano_dest = root / "hamer" / "data" / "mano" / "MANO_RIGHT.pkl"

    file_search_roots = [PACKAGE_ROOT, root]
    zip_search_roots = [
        PACKAGE_ROOT,
        PACKAGE_ROOT / "body_models",
        root,
        Path(folder_paths.models_dir),
        Path.home() / "Downloads",
    ]

    missing_msgs: list[str] = []

    if not smplx_dest.is_file():
        local_npz = _find_local_file("SMPLX_NEUTRAL.npz", file_search_roots)
        if local_npz is not None:
            print(f"[CRT-ExMR AutoDL] Found SMPLX_NEUTRAL.npz at {local_npz}", flush=True)
            verify_sha256(local_npz, SHA256[smplx_rel])
            smplx_dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(local_npz, smplx_dest)
            print(f"[CRT-ExMR AutoDL] Installed {smplx_dest}", flush=True)
        else:
            part0 = _find_local_file("SMPLX_NEUTRAL.npz.part00", file_search_roots)
            if part0 is not None:
                parts = sorted(part0.parent.glob("SMPLX_NEUTRAL.npz.part*"))
                print(
                    f"[CRT-ExMR AutoDL] Reassembling SMPLX_NEUTRAL.npz from {len(parts)} local parts...",
                    flush=True,
                )
                smplx_dest.parent.mkdir(parents=True, exist_ok=True)
                tmp_npz = smplx_dest.with_name(f"{smplx_dest.name}.part")
                try:
                    with tmp_npz.open("wb") as dst:
                        for pf in parts:
                            with pf.open("rb") as src:
                                shutil.copyfileobj(src, dst, 1 << 20)
                    verify_sha256(tmp_npz, SHA256[smplx_rel])
                    os.replace(tmp_npz, smplx_dest)
                except Exception:
                    try:
                        tmp_npz.unlink(missing_ok=True)
                    except OSError:
                        pass
                    raise
                print(f"[CRT-ExMR AutoDL] Installed {smplx_dest}", flush=True)
            else:
                zpath = _auto_find_archive(zip_search_roots, ("models_smplx_v1_1.zip",))
                if zpath is not None:
                    print(f"[CRT-ExMR AutoDL] Unpacking SMPLX_NEUTRAL.npz from {zpath}...", flush=True)
                    with tempfile.TemporaryDirectory(dir=root) as tmp, zipfile.ZipFile(zpath) as zf:
                        member = _find_zip_member(zf, "smplx/SMPLX_NEUTRAL.npz")
                        extracted = Path(zf.extract(member, tmp))
                        verify_sha256(extracted, SHA256[smplx_rel])
                        smplx_dest.parent.mkdir(parents=True, exist_ok=True)
                        shutil.move(str(extracted), str(smplx_dest))
                    print(f"[CRT-ExMR AutoDL] Installed {smplx_dest}", flush=True)
                else:
                    missing_msgs.append(
                        f"- SMPL-X missing: place `SMPLX_NEUTRAL.npz` (or `models_smplx_v1_1.zip` from "
                        f"https://smpl-x.is.tue.mpg.de) inside `{PACKAGE_ROOT}` (e.g. `{PACKAGE_ROOT / 'body_models' / 'smplx'}`)."
                    )

    if not mano_dest.is_file():
        local_pkl = _find_local_file("MANO_RIGHT.pkl", file_search_roots)
        if local_pkl is not None:
            print(f"[CRT-ExMR AutoDL] Converting MANO_RIGHT.pkl (chumpy-free) from {local_pkl}...", flush=True)
            model = _load_mano_chumpy_free(local_pkl)
            actual = _mano_arrays_sha256(model)
            if actual != MANO_RIGHT_ARRAYS_SHA256:
                raise RuntimeError(
                    f"[CRT-ExMR AutoDL] MANO_RIGHT.pkl checksum mismatch (expected MANO v1.2):\n"
                    f"  expected {MANO_RIGHT_ARRAYS_SHA256}\n  got      {actual}"
                )
            mano_dest.parent.mkdir(parents=True, exist_ok=True)
            tmp_pkl = mano_dest.with_name(f"{mano_dest.name}.part")
            with tmp_pkl.open("wb") as fh:
                pickle.dump(model, fh)
            os.replace(tmp_pkl, mano_dest)
            print(f"[CRT-ExMR AutoDL] Installed chumpy-free {mano_dest}", flush=True)
        else:
            zpath = _auto_find_archive(zip_search_roots, ("mano_v1_2.zip",))
            if zpath is not None:
                print(f"[CRT-ExMR AutoDL] Converting MANO_RIGHT.pkl (chumpy-free) from {zpath}...", flush=True)
                with zipfile.ZipFile(zpath) as zf:
                    member = _find_zip_member(zf, "models/MANO_RIGHT.pkl")
                    model = _load_mano_chumpy_free(io.BytesIO(zf.read(member)))
                actual = _mano_arrays_sha256(model)
                if actual != MANO_RIGHT_ARRAYS_SHA256:
                    raise RuntimeError(
                        f"[CRT-ExMR AutoDL] MANO_RIGHT.pkl checksum mismatch (expected MANO v1.2):\n"
                        f"  expected {MANO_RIGHT_ARRAYS_SHA256}\n  got      {actual}"
                    )
                mano_dest.parent.mkdir(parents=True, exist_ok=True)
                tmp_pkl = mano_dest.with_name(f"{mano_dest.name}.part")
                with tmp_pkl.open("wb") as fh:
                    pickle.dump(model, fh)
                os.replace(tmp_pkl, mano_dest)
                print(f"[CRT-ExMR AutoDL] Installed chumpy-free {mano_dest}", flush=True)
            else:
                missing_msgs.append(
                    f"- MANO missing: place `MANO_RIGHT.pkl` (or `mano_v1_2.zip` from "
                    f"https://mano.is.tue.mpg.de) inside `{PACKAGE_ROOT}` (e.g. `{PACKAGE_ROOT / 'body_models' / 'mano'}`)."
                )

    if missing_msgs:
        raise FileNotFoundError(
            "[CRT-ExMR AutoDL] Registration-required body model files are missing:\n"
            + "\n".join(missing_msgs)
        )

    return smplx_dest, mano_dest


# ---------------------------------------------------------------------------
# ComfyUI AutoDL Nodes (CRT/AutoDL/ExMR)
# ---------------------------------------------------------------------------


class CRTAutoDLExMRModel:
    CATEGORY = "CRT/AutoDL/ExMR"
    RETURN_TYPES = ("EXMR_WEIGHTS",)
    RETURN_NAMES = ("exmr_weights",)
    FUNCTION = "load_model"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}}

    def load_model(self):
        root = get_exmr_root()
        path = ensure_exmr_weights(root)
        return ({"root": str(root), "exmr_path": str(path)},)


class CRTAutoDLExMRKeypointModel:
    CATEGORY = "CRT/AutoDL/ExMR"
    RETURN_TYPES = ("EXMR_POSE_MODEL",)
    RETURN_NAMES = ("pose_model",)
    FUNCTION = "load_model"

    OPTIONS = {
        "Sapiens2-1B (Balanced / Accurate)": ("sapiens2", "448x336"),
        "Sapiens2-1B 576x432": ("sapiens2", "576x432"),
        "Sapiens2-1B 1024x768 (Max Detail)": ("sapiens2", "1024x768"),
        "RTMW-x FP16 ONNX (Fast)": ("rtmw", "448x336"),
    }

    @classmethod
    def INPUT_TYPES(cls):
        names = list(cls.OPTIONS.keys())
        return {
            "required": {
                "model_name": (names, {"default": names[0]}),
            }
        }

    def load_model(self, model_name: str):
        root = get_exmr_root()
        backend, res = self.OPTIONS[model_name]
        path = ensure_keypoints(backend, root)
        return (
            {
                "root": str(root),
                "pose_backend": backend,
                "sapiens2_resolution": res,
                "path": str(path),
            },
        )


class CRTAutoDLExMRDetector:
    CATEGORY = "CRT/AutoDL/ExMR"
    RETURN_TYPES = ("EXMR_DETECTOR",)
    RETURN_NAMES = ("detector",)
    FUNCTION = "load_model"

    OPTIONS = {
        "YOLO11m (Fast / Balanced)": "yolo11m",
        "YOLO11x (Accurate)": "yolo11x",
    }

    @classmethod
    def INPUT_TYPES(cls):
        names = list(cls.OPTIONS.keys())
        return {
            "required": {
                "model_name": (names, {"default": names[0]}),
            }
        }

    def load_model(self, model_name: str):
        root = get_exmr_root()
        det = self.OPTIONS[model_name]
        path = ensure_detector(det, root)
        return ({"root": str(root), "detector": det, "path": str(path)},)


class CRTAutoDLExMRHamerModel:
    CATEGORY = "CRT/AutoDL/ExMR"
    RETURN_TYPES = ("EXMR_HAMER",)
    RETURN_NAMES = ("hamer_model",)
    FUNCTION = "load_model"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}}

    def load_model(self):
        root = get_exmr_root()
        path = ensure_hamer(root)
        return ({"root": str(root), "hamer_dir": str(path)},)


class CRTAutoDLExMRSAM3DBody:
    """Download/reuse Comfy-Org's ungated SAM 3D Body DINOv3 safetensors (same as CRT-Nodes)."""

    CATEGORY = "CRT/AutoDL/ExMR"
    RETURN_TYPES = ("EXMR_SAM3D",)
    RETURN_NAMES = ("sam3d_body",)
    FUNCTION = "load_model"

    @classmethod
    def INPUT_TYPES(cls):
        names = list(COMFY_SAM3D_MODELS.keys())
        return {
            "required": {
                "model_name": (names, {"default": names[0]}),
            },
        }

    def load_model(self, model_name: str = "BF16"):
        root = get_exmr_root()
        path = ensure_comfy_sam3d_body(model_name)
        return ({"root": str(root), "sam3d_path": str(path), "sam3d_filename": path.name},)


class CRTAutoDLExMRBodyModels:
    """Auto-discovers SMPL-X & MANO relative to the ComfyUI-ExMR-CRT custom node folder."""

    CATEGORY = "CRT/AutoDL/ExMR"
    RETURN_TYPES = ("EXMR_BODY_MODELS",)
    RETURN_NAMES = ("body_models",)
    FUNCTION = "load_model"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}}

    def load_model(self):
        root = get_exmr_root()
        smplx_path, mano_path = ensure_body_models(root)
        return (
            {
                "root": str(root),
                "smplx_path": str(smplx_path),
                "mano_path": str(mano_path),
            },
        )


class CRTAutoDLExMRDPVO:
    CATEGORY = "CRT/AutoDL/ExMR"
    RETURN_TYPES = ("EXMR_DPVO",)
    RETURN_NAMES = ("dpvo_model",)
    FUNCTION = "load_model"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}}

    def load_model(self):
        root = get_exmr_root()
        path = ensure_dpvo(root)
        return ({"root": str(root), "vo": "dpvo", "path": str(path)},)


class CRTAutoDLExMRBundle:
    """All-in-one CRT AutoDL bundle for ExMR (downloads all needed checkpoints for the chosen preset)."""

    CATEGORY = "CRT/AutoDL/ExMR"
    RETURN_TYPES = ("EXMR_MODELS",)
    RETURN_NAMES = ("exmr_models",)
    FUNCTION = "load_models"

    PRESETS = {
        "balanced (YOLO11m + Sapiens2-1B 448x336 + SimpleVO)": dict(
            detector="yolo11m",
            pose_backend="sapiens2",
            sapiens2_resolution="448x336",
            vo="simplevo",
        ),
        "fast (YOLO11m + RTMW-x ONNX + SimpleVO)": dict(
            detector="yolo11m",
            pose_backend="rtmw",
            sapiens2_resolution="448x336",
            vo="simplevo",
        ),
        "accurate_simplevo (YOLO11x + Sapiens2-1B 1024x768 + SimpleVO)": dict(
            detector="yolo11x",
            pose_backend="sapiens2",
            sapiens2_resolution="1024x768",
            vo="simplevo",
        ),
        "accurate_dpvo (YOLO11x + Sapiens2-1B 1024x768 + DPVO)": dict(
            detector="yolo11x",
            pose_backend="sapiens2",
            sapiens2_resolution="1024x768",
            vo="dpvo",
        ),
    }

    @classmethod
    def INPUT_TYPES(cls):
        presets = list(cls.PRESETS.keys())
        sam_opts = list(COMFY_SAM3D_MODELS.keys())
        return {
            "required": {
                "preset": (presets, {"default": presets[0]}),
                "sam3d_precision": (sam_opts, {"default": sam_opts[0]}),
            },
        }

    def load_models(self, preset: str, sam3d_precision: str = "BF16"):
        cfg = dict(self.PRESETS[preset])
        root = get_exmr_root()
        ensure_exmr_weights(root)
        ensure_detector(cfg["detector"], root)
        ensure_keypoints(cfg["pose_backend"], root)
        ensure_hamer(root)
        sam3d_path = ensure_comfy_sam3d_body(sam3d_precision)
        if cfg["vo"] == "dpvo":
            ensure_dpvo(root)
        ensure_body_models(root)
        return (
            {
                "checkpoint_dir": str(root),
                "sam3d_path": str(sam3d_path),
                "sam3d_filename": sam3d_path.name,
                "detector": cfg["detector"],
                "pose_backend": cfg["pose_backend"],
                "sapiens2_resolution": cfg["sapiens2_resolution"],
                "vo": cfg["vo"],
            },
        )


NODE_CLASS_MAPPINGS = {
    "CRTAutoDLExMRBundle": CRTAutoDLExMRBundle,
    "CRTAutoDLExMRModel": CRTAutoDLExMRModel,
    "CRTAutoDLExMRKeypointModel": CRTAutoDLExMRKeypointModel,
    "CRTAutoDLExMRDetector": CRTAutoDLExMRDetector,
    "CRTAutoDLExMRHamerModel": CRTAutoDLExMRHamerModel,
    "CRTAutoDLExMRSAM3DBody": CRTAutoDLExMRSAM3DBody,
    "CRTAutoDLExMRBodyModels": CRTAutoDLExMRBodyModels,
    "CRTAutoDLExMRDPVO": CRTAutoDLExMRDPVO,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "CRTAutoDLExMRBundle": "ExMR All-in-One Models (CRT AutoDL)",
    "CRTAutoDLExMRModel": "ExMR Model (CRT AutoDL)",
    "CRTAutoDLExMRKeypointModel": "ExMR 2D Keypoints Model (CRT AutoDL)",
    "CRTAutoDLExMRDetector": "ExMR Person Detector YOLO11 (CRT AutoDL)",
    "CRTAutoDLExMRHamerModel": "ExMR HaMeR Hand Model (CRT AutoDL)",
    "CRTAutoDLExMRSAM3DBody": "ExMR SAM 3D Body Backbone (CRT AutoDL)",
    "CRTAutoDLExMRBodyModels": "ExMR SMPL-X & MANO Setup (CRT AutoDL)",
    "CRTAutoDLExMRDPVO": "ExMR DPVO Weights (CRT AutoDL)",
}

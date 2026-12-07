"""Skinned 55-bone SMPL-X glTF 2.0 (.glb) exporter for ExMR world-frame results."""

from __future__ import annotations

import json
import struct
from typing import Any

import numpy as np
import torch

_FLOAT = 5126
_USHORT = 5123
_UINT = 5125
_ARRAY_BUFFER = 34962
_ELEMENT_ARRAY_BUFFER = 34963


def _pad4(buf: bytes, fill: bytes = b"\x00") -> bytes:
    rem = (4 - (len(buf) % 4)) % 4
    return buf + fill * rem


def _axis_angle_to_quat_xyzw(aa: np.ndarray) -> np.ndarray:
    """Convert axis-angle (..., 3) radians -> unit quaternion (..., 4) xyzw."""
    aa = np.asarray(aa, dtype=np.float64)
    angles = np.linalg.norm(aa, axis=-1, keepdims=True)
    half = 0.5 * angles
    small = angles < 1e-8
    safe_angles = np.where(small, 1.0, angles)
    scale = np.where(small, 0.5, np.sin(half) / safe_angles)
    xyz = aa * scale
    w = np.cos(half)
    q = np.concatenate([xyz, w], axis=-1)
    norms = np.linalg.norm(q, axis=-1, keepdims=True)
    q = q / np.maximum(norms, 1e-12)
    return q.astype(np.float32)


def _sign_fix_quats(q_seq: np.ndarray) -> np.ndarray:
    """Keep consecutive quaternions (L, 4) in the same hemisphere for smooth slerp."""
    out = np.array(q_seq, dtype=np.float64, copy=True)
    for t in range(1, out.shape[0]):
        if np.dot(out[t - 1], out[t]) < 0.0:
            out[t] = -out[t]
    return out.astype(np.float32)


def _compute_vertex_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0).astype(np.float32)
    vn = np.zeros_like(verts, dtype=np.float32)
    np.add.at(vn, faces[:, 0], fn)
    np.add.at(vn, faces[:, 1], fn)
    np.add.at(vn, faces[:, 2], fn)
    ln = np.linalg.norm(vn, axis=1, keepdims=True)
    ln[ln < 1e-8] = 1.0
    return (vn / ln).astype(np.float32)


def _compact_lbs_weights(lbs_weights: np.ndarray, max_inf: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Compact (V, J) dense weights -> (V, 4) uint16 joints + (V, 4) float32 normalized weights."""
    w = np.asarray(lbs_weights, dtype=np.float32)
    num_verts = w.shape[0]
    order = np.argsort(-w, axis=1)[:, :max_inf]
    top_w = np.take_along_axis(w, order, axis=1).astype(np.float32)
    sums = top_w.sum(axis=1, keepdims=True)
    zero_mask = sums.squeeze(-1) <= 1e-8
    top_w = np.where(zero_mask[:, None], 0.0, top_w / np.maximum(sums, 1e-8))
    if zero_mask.any():
        top_w[zero_mask, 0] = 1.0
    joints = order.astype(np.uint16)
    if joints.shape[1] < 4:
        pad = 4 - joints.shape[1]
        joints = np.pad(joints, ((0, 0), (0, pad)))
        top_w = np.pad(top_w, ((0, 0), (0, pad)))
    return np.ascontiguousarray(joints), np.ascontiguousarray(top_w)


class _GLBBuilder:
    def __init__(self) -> None:
        self._buf = bytearray()
        self.bufferViews: list[dict[str, Any]] = []
        self.accessors: list[dict[str, Any]] = []

    def _add_view(self, data: bytes, target: int | None = None) -> int:
        offset = len(self._buf)
        self._buf += data
        pad = (4 - (offset + len(data)) % 4) % 4
        if pad:
            self._buf += b"\x00" * pad
        view: dict[str, Any] = {"buffer": 0, "byteOffset": offset, "byteLength": len(data)}
        if target is not None:
            view["target"] = target
        self.bufferViews.append(view)
        return len(self.bufferViews) - 1

    def add_accessor(
        self,
        arr: np.ndarray,
        dtype,
        comp_type: int,
        acc_type: str,
        *,
        target: int | None = None,
        with_minmax: bool = False,
    ) -> int:
        a = np.ascontiguousarray(arr, dtype=dtype)
        view_idx = self._add_view(a.tobytes(), target=target)
        count = int(a.shape[0]) if acc_type != "SCALAR" else int(a.size)
        acc: dict[str, Any] = {
            "bufferView": view_idx,
            "componentType": comp_type,
            "count": count,
            "type": acc_type,
        }
        if with_minmax and count > 0:
            if acc_type == "SCALAR":
                acc["min"] = [float(a.min())]
                acc["max"] = [float(a.max())]
            else:
                acc["min"] = [float(x) for x in a.min(axis=0)]
                acc["max"] = [float(x) for x in a.max(axis=0)]
        self.accessors.append(acc)
        return len(self.accessors) - 1

    def build(self, gltf: dict[str, Any]) -> bytes:
        gltf["buffers"] = [{"byteLength": len(self._buf)}]
        gltf["bufferViews"] = self.bufferViews
        gltf["accessors"] = self.accessors
        json_bytes = _pad4(json.dumps(gltf, separators=(",", ":")).encode("utf-8"), fill=b" ")
        bin_bytes = _pad4(bytes(self._buf), fill=b"\x00")
        total = 12 + 8 + len(json_bytes) + 8 + len(bin_bytes)
        header = struct.pack("<4sII", b"glTF", 2, total)
        json_chunk = struct.pack("<II", len(json_bytes), 0x4E4F534A) + json_bytes
        bin_chunk = struct.pack("<II", len(bin_bytes), 0x004E4942) + bin_bytes
        return header + json_chunk + bin_chunk


def build_smplx_glb(
    smplx_params: dict[str, torch.Tensor],
    smplx_model,
    fps: float = 30.0,
    rig_name: str = "ExMR_SMPLX",
) -> bytes:
    """Build a standard animated, skinned 55-bone SMPL-X .glb from ExMR `smplx_global` params.

    Args:
        smplx_params: dict with `global_orient` (L,3), `body_pose` (L,63),
            `left_hand_pose` (L,45), `right_hand_pose` (L,45), `betas` (L,10), `transl` (L,3)
            in ExMR's Y-up world frame (meters).
        smplx_model: ExMR `SmplxModel` instance (on CPU).
        fps: Animation frame rate.
    """
    params = {k: v.detach().cpu().float() for k, v in smplx_params.items()}
    L = int(params["transl"].shape[0])
    if L < 1:
        raise ValueError("build_smplx_glb: empty motion sequence (0 frames)")

    # 1. Zero-pose rest mesh & rest joints for this subject's shape (`betas[0]`)
    betas0 = params["betas"][:1]
    rest_args = {
        "betas": betas0,
        "global_orient": torch.zeros(1, 3),
        "body_pose": torch.zeros(1, 63),
        "left_hand_pose": torch.zeros(1, 45),
        "right_hand_pose": torch.zeros(1, 45),
        "transl": torch.zeros(1, 3),
    }
    with torch.no_grad():
        rest_verts = smplx_model(**rest_args)[0].cpu().numpy().astype(np.float32)  # (10475, 3)
        rest_joints = smplx_model.joints(**rest_args)[0, :55].cpu().numpy().astype(np.float32)  # (55, 3)

    faces = smplx_model.faces.detach().cpu().numpy().astype(np.uint32)  # (20908, 3)
    normals = _compute_vertex_normals(rest_verts, faces)
    lbs_weights = smplx_model.model.lbs_weights.detach().cpu().numpy().astype(np.float32)  # (10475, 55)
    joints0, weights0 = _compact_lbs_weights(lbs_weights, max_inf=4)

    NJ = 55
    parents = [int(p) for p in smplx_model.model.parents.tolist()[:NJ]]
    joint_names = list(smplx_model.joint_names[:NJ])

    # Local bind translations & exact inverse bind matrices (pure translation T(-J_rest))
    local_bind_t = np.zeros((NJ, 3), dtype=np.float32)
    ibm = np.zeros((NJ, 4, 4), dtype=np.float32)
    for j in range(NJ):
        p = parents[j]
        local_bind_t[j] = rest_joints[j] if p < 0 else (rest_joints[j] - rest_joints[p])
        # glTF MAT4 is column-major: store transpose of row-major T(-J_rest[j])
        m = np.eye(4, dtype=np.float32)
        m[:3, 3] = -rest_joints[j]
        ibm[j] = m.T

    # 2. Pack full 55-joint per-frame axis-angle array (L, 55, 3)
    zeros3 = np.zeros((L, 3), dtype=np.float32)
    aa_all = np.zeros((L, NJ, 3), dtype=np.float32)
    aa_all[:, 0, :] = params["global_orient"].numpy()
    aa_all[:, 1:22, :] = params["body_pose"].numpy().reshape(L, 21, 3)
    aa_all[:, 22, :] = zeros3  # jaw
    aa_all[:, 23, :] = zeros3  # left eye
    aa_all[:, 24, :] = zeros3  # right eye
    aa_all[:, 25:40, :] = params["left_hand_pose"].numpy().reshape(L, 15, 3)
    aa_all[:, 40:55, :] = params["right_hand_pose"].numpy().reshape(L, 15, 3)

    transl_all = params["transl"].numpy().astype(np.float32)  # (L, 3)
    root_t_anim = rest_joints[0:1, :] + transl_all  # (L, 3)

    # 3. Build glTF 2.0 binary
    b = _GLBBuilder()
    pos_acc = b.add_accessor(rest_verts, np.float32, _FLOAT, "VEC3", target=_ARRAY_BUFFER, with_minmax=True)
    nrm_acc = b.add_accessor(normals, np.float32, _FLOAT, "VEC3", target=_ARRAY_BUFFER, with_minmax=True)
    idx_acc = b.add_accessor(faces.reshape(-1), np.uint32, _UINT, "SCALAR", target=_ELEMENT_ARRAY_BUFFER)
    j0_acc = b.add_accessor(joints0, np.uint16, _USHORT, "VEC4", target=_ARRAY_BUFFER)
    w0_acc = b.add_accessor(weights0, np.float32, _FLOAT, "VEC4", target=_ARRAY_BUFFER)
    ibm_acc = b.add_accessor(ibm, np.float32, _FLOAT, "MAT4")

    times = (np.arange(L, dtype=np.float32) / float(max(fps, 1e-3))).astype(np.float32)
    time_acc = b.add_accessor(times, np.float32, _FLOAT, "SCALAR", with_minmax=True)

    # Nodes: [0]=root container, [1..55]=55 SMPL-X bones, [56]=skinned mesh
    nodes: list[dict[str, Any]] = []
    root_idx = 0
    nodes.append({"name": rig_name, "children": []})

    bone_node_indices: list[int] = []
    for j in range(NJ):
        nodes.append(
            {
                "name": joint_names[j],
                "translation": [float(x) for x in local_bind_t[j]],
                "rotation": [0.0, 0.0, 0.0, 1.0],
            }
        )
        bone_node_indices.append(len(nodes) - 1)

    children_map: list[list[int]] = [[] for _ in range(NJ)]
    for j in range(NJ):
        p = parents[j]
        if 0 <= p < NJ and p != j:
            children_map[p].append(bone_node_indices[j])
    for j in range(NJ):
        if children_map[j]:
            nodes[bone_node_indices[j]]["children"] = children_map[j]

    mesh_node_idx = len(nodes)
    nodes.append({"name": f"{rig_name}_Mesh", "mesh": 0, "skin": 0})
    nodes[root_idx]["children"] = [bone_node_indices[0], mesh_node_idx]

    # Animation samplers & channels
    samplers: list[dict[str, Any]] = []
    channels: list[dict[str, Any]] = []

    # Root pelvis translation
    if L > 1 and (np.ptp(root_t_anim, axis=0) >= 1e-6).any():
        t_acc = b.add_accessor(root_t_anim, np.float32, _FLOAT, "VEC3")
        samplers.append({"input": time_acc, "output": t_acc, "interpolation": "LINEAR"})
        channels.append(
            {"sampler": len(samplers) - 1, "target": {"node": bone_node_indices[0], "path": "translation"}}
        )
    else:
        nodes[bone_node_indices[0]]["translation"] = [float(x) for x in root_t_anim[0]]

    # Per-bone rotations
    for j in range(NJ):
        q_j = _sign_fix_quats(_axis_angle_to_quat_xyzw(aa_all[:, j, :]))
        if L > 1 and (np.ptp(q_j, axis=0) >= 1e-6).any():
            q_acc = b.add_accessor(q_j, np.float32, _FLOAT, "VEC4")
            samplers.append({"input": time_acc, "output": q_acc, "interpolation": "LINEAR"})
            channels.append(
                {"sampler": len(samplers) - 1, "target": {"node": bone_node_indices[j], "path": "rotation"}}
            )
        else:
            nodes[bone_node_indices[j]]["rotation"] = [float(x) for x in q_j[0]]

    gltf: dict[str, Any] = {
        "asset": {"version": "2.0", "generator": "ComfyUI-ExMR-CRT"},
        "scene": 0,
        "scenes": [{"nodes": [root_idx]}],
        "nodes": nodes,
        "meshes": [
            {
                "name": f"{rig_name}_MeshData",
                "primitives": [
                    {
                        "attributes": {
                            "POSITION": pos_acc,
                            "NORMAL": nrm_acc,
                            "JOINTS_0": j0_acc,
                            "WEIGHTS_0": w0_acc,
                        },
                        "indices": idx_acc,
                        "mode": 4,
                        "material": 0,
                    }
                ],
            }
        ],
        "materials": [
            {
                "name": "ExMR_DefaultMat",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [0.76, 0.76, 0.78, 1.0],
                    "metallicFactor": 0.0,
                    "roughnessFactor": 0.65,
                },
            }
        ],
        "skins": [
            {
                "name": f"{rig_name}_Skin",
                "joints": bone_node_indices,
                "inverseBindMatrices": ibm_acc,
                "skeleton": bone_node_indices[0],
            }
        ],
    }
    if samplers:
        gltf["animations"] = [{"name": rig_name, "samplers": samplers, "channels": channels}]

    return b.build(gltf)

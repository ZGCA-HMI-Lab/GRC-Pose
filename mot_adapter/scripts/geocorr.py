#!/usr/bin/env python3
"""Refine each proposal with pose-conditioned patch matches and either PnP or 3D alignment."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mot_adapter.scripts.dinov3_utils import _load_dino_model, _prepare_dino_batch  # noqa: E402
from mot_adapter.scripts.multiobject_stageb_utils import read_jsonl, write_json, write_jsonl  # noqa: E402
from mot_adapter.scripts.proposals import _robust_kabsch  # noqa: E402
from mot_adapter.scripts.rendering import (  # noqa: E402
    _bbox,
    _cv_to_gl,
    _expand_square,
    _load_pyrender,
    _masked_crop,
)
from mot_adapter.scripts.geometry import (  # noqa: E402
    _load_pairs,
    _sample_mesh_tokens,
    _score_tokens,
)

_LOCAL_INDEX_CACHE: dict[tuple[int, int, int, str], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _as_T(x: Any) -> np.ndarray:
    return np.asarray(x, dtype=np.float64).reshape(4, 4)


def _dino_feat(
    model: torch.nn.Module,
    images: list[np.ndarray],
    size: int,
    device: torch.device,
    layers: int = 1,
    pool: str = "last",
) -> torch.Tensor:
    if images and all(
        img.ndim == 3 and img.shape[:2] == (int(size), int(size)) and img.shape[2] == 3 for img in images
    ):
        arr = np.stack(images, axis=0).astype(np.float32, copy=False)
        if float(arr.max(initial=0.0)) > 2.0:
            arr = arr / 255.0
        x = torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous().to(device=device, dtype=torch.float32)
        mean = torch.tensor([0.485, 0.456, 0.406], device=device, dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=device, dtype=torch.float32).view(1, 3, 1, 1)
        x = (x - mean) / std
    else:
        x = _prepare_dino_batch(images, int(size), device)
    with torch.no_grad():
        feats = [f.float() for f in model.get_intermediate_layers(x, n=max(1, int(layers)), reshape=True)]
        if str(pool) == "last" or len(feats) == 1:
            feat = feats[-1]
        elif str(pool) == "mean":
            feat = torch.stack([F.normalize(f, dim=1) for f in feats], dim=0).mean(dim=0)
        elif str(pool) == "concat":
            feat = torch.cat([F.normalize(f, dim=1) for f in feats], dim=1)
        else:
            raise ValueError(f"unknown DINO pool mode: {pool}")
        feat = F.normalize(feat, dim=1)
    return feat


def _downsample_mask(mask: np.ndarray, gh: int, gw: int, thr: float = 0.05) -> np.ndarray:
    mm = cv2.resize(mask.astype(np.float32), (int(gw), int(gh)), interpolation=cv2.INTER_AREA)
    return mm > float(thr)


def _patch_centers(size: int, gh: int, gw: int) -> np.ndarray:
    xs = (np.arange(gw, dtype=np.float32) + 0.5) * float(size) / float(gw)
    ys = (np.arange(gh, dtype=np.float32) + 0.5) * float(size) / float(gh)
    xv, yv = np.meshgrid(xs, ys)
    return np.stack([xv, yv], axis=-1).reshape(-1, 2)


def _crop_to_full_xy(centers: np.ndarray, box: tuple[int, int, int, int], crop_size: int) -> np.ndarray:
    x1, y1, x2, y2 = box
    sx = float(x2 - x1 + 1) / float(crop_size)
    sy = float(y2 - y1 + 1) / float(crop_size)
    return np.stack([float(x1) + centers[:, 0] * sx, float(y1) + centers[:, 1] * sy], axis=1).astype(
        np.float32
    )


def _local_index_cache(
    gh: int, gw: int, radius: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    key = (int(gh), int(gw), int(radius), str(device))
    cached = _LOCAL_INDEX_CACHE.get(key)
    if cached is not None:
        return cached
    offsets: list[tuple[int, int]] = []
    for dy in range(-int(radius), int(radius) + 1):
        for dx in range(-int(radius), int(radius) + 1):
            offsets.append((dy, dx))
    ids = np.zeros((int(gh) * int(gw), len(offsets)), dtype=np.int64)
    valid = np.zeros_like(ids, dtype=bool)
    dist = np.zeros_like(ids, dtype=np.float32)
    for y in range(int(gh)):
        for x in range(int(gw)):
            row = y * int(gw) + x
            for oi, (dy, dx) in enumerate(offsets):
                yy = y + dy
                xx = x + dx
                if 0 <= yy < int(gh) and 0 <= xx < int(gw):
                    ids[row, oi] = yy * int(gw) + xx
                    valid[row, oi] = True
                    dist[row, oi] = math.sqrt(float(dx * dx + dy * dy)) / max(float(radius), 1.0)
    out = (
        torch.as_tensor(ids, device=device, dtype=torch.long),
        torch.as_tensor(valid, device=device, dtype=torch.bool),
        torch.as_tensor(dist, device=device, dtype=torch.float32),
    )
    _LOCAL_INDEX_CACHE[key] = out
    return out


def _crop_image_and_mask(
    rgb_bgr: np.ndarray,
    mask: np.ndarray,
    box: tuple[int, int, int, int],
    size: int,
    outside_mode: str,
) -> tuple[np.ndarray, np.ndarray]:
    if outside_mode == "white":
        return _masked_crop(rgb_bgr, mask, box, size)
    x1, y1, x2, y2 = box
    rgb = rgb_bgr[:, :, ::-1].copy()
    m = mask.astype(bool)
    if outside_mode == "dim":
        bg = (rgb.astype(np.float32) * 0.25 + 255.0 * 0.75).astype(np.uint8)
        bg[m] = rgb[m]
        rgb = bg
    elif outside_mode == "blur":
        blur = cv2.GaussianBlur(rgb, (0, 0), 9)
        blur[m] = rgb[m]
        rgb = blur
    elif outside_mode == "raw":
        pass
    else:
        raise ValueError(f"unknown outside_mode: {outside_mode}")
    crop = rgb[y1 : y2 + 1, x1 : x2 + 1]
    mc = m[y1 : y2 + 1, x1 : x2 + 1].astype(np.uint8) * 255
    crop = cv2.resize(crop, (int(size), int(size)), interpolation=cv2.INTER_AREA)
    mc = cv2.resize(mc, (int(size), int(size)), interpolation=cv2.INTER_NEAREST)
    return crop, mc


def _render_proposals(
    mesh: Any,
    proposals: list[dict[str, Any]],
    rgb_shape: tuple[int, int],
    K: np.ndarray,
    renderer: Any,
    pyrender: Any,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    h, w = rgb_shape
    int(max(h, w))
    scene = pyrender.Scene(bg_color=[255, 255, 255, 0], ambient_light=[0.85, 0.85, 0.85])
    pm = pyrender.Mesh.from_trimesh(mesh, smooth=False)
    mesh_node = scene.add(pm, pose=np.eye(4))
    camera = pyrender.IntrinsicsCamera(
        fx=float(K[0, 0]),
        fy=float(K[1, 1]),
        cx=float(K[0, 2]),
        cy=float(K[1, 2]),
        znear=0.01,
        zfar=10.0,
    )
    scene.add(camera, pose=np.eye(4))
    scene.add(pyrender.DirectionalLight(color=np.ones(3), intensity=2.5), pose=np.eye(4))
    out: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for row in proposals:
        T = _as_T(row["T_cam_obj"])
        try:
            scene.set_pose(mesh_node, pose=_cv_to_gl() @ T)
            color, depth = renderer.render(scene)
            img = color[:, :, :3].astype(np.uint8)
            dep = depth.astype(np.float32)
            # _render_template renders square images.  For non-square source
            # images, crop the valid top-left canvas back to the source shape.
            img = img[:h, :w]
            dep = dep[:h, :w]
        except Exception:
            img = np.zeros((h, w, 3), dtype=np.uint8)
            dep = np.zeros((h, w), dtype=np.float32)
        out.append((img, dep, T))
    return out


def _object_point_from_full_depth(
    uv: np.ndarray,
    render_depth: np.ndarray,
    T_cv_obj: np.ndarray,
    K: np.ndarray,
    search_radius: int,
) -> np.ndarray | None:
    u = int(round(float(uv[0])))
    v = int(round(float(uv[1])))
    h, w = render_depth.shape[:2]
    if u < 0 or u >= w or v < 0 or v >= h:
        return None
    z = float(render_depth[v, u])
    if not math.isfinite(z) or z <= 1.0e-6:
        r = int(search_radius)
        patch = render_depth[max(0, v - r) : min(h, v + r + 1), max(0, u - r) : min(w, u + r + 1)]
        vals = patch[patch > 1.0e-6]
        if len(vals) == 0:
            return None
        z = float(np.median(vals))
    x_gl = (float(uv[0]) - float(K[0, 2])) * z / float(K[0, 0])
    y_gl = -(float(uv[1]) - float(K[1, 2])) * z / float(K[1, 1])
    p_gl = np.asarray([x_gl, y_gl, -z, 1.0], dtype=np.float64)
    T_gl_obj = _cv_to_gl() @ T_cv_obj
    p_obj = np.linalg.inv(T_gl_obj) @ p_gl
    if not np.all(np.isfinite(p_obj[:3])):
        return None
    return p_obj[:3].astype(np.float32)


def _scene_point_from_depth(
    uv: np.ndarray,
    depth: np.ndarray,
    K: np.ndarray,
    depth_scale: float,
    search_radius: int,
) -> np.ndarray | None:
    u = int(round(float(uv[0])))
    v = int(round(float(uv[1])))
    h, w = depth.shape[:2]
    if u < 0 or u >= w or v < 0 or v >= h:
        return None
    z = float(depth[v, u]) / float(depth_scale)
    if not math.isfinite(z) or z <= 1.0e-6:
        r = int(search_radius)
        patch = depth[max(0, v - r) : min(h, v + r + 1), max(0, u - r) : min(w, u + r + 1)].astype(
            np.float64
        ) / float(depth_scale)
        vals = patch[patch > 1.0e-6]
        if len(vals) == 0:
            return None
        z = float(np.median(vals))
    x = (float(uv[0]) - float(K[0, 2])) * z / float(K[0, 0])
    y = (float(uv[1]) - float(K[1, 2])) * z / float(K[1, 1])
    return np.asarray([x, y, z], dtype=np.float32)


def _local_patch_matches(
    render_feat: torch.Tensor,
    real_feat: torch.Tensor,
    render_mask: np.ndarray,
    real_mask: np.ndarray,
    args: argparse.Namespace,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Feature tensors are [C, gh, gw], masks are flat [gh*gw].
    c, gh, gw = render_feat.shape
    rf = render_feat.permute(1, 2, 0).reshape(-1, c)
    qf = real_feat.permute(1, 2, 0).reshape(-1, c)
    render_idx = np.nonzero(render_mask.reshape(-1))[0]
    real_m = real_mask.reshape(-1)
    if len(render_idx) == 0 or not np.any(real_m):
        return (
            np.zeros((0,), dtype=np.int64),
            np.zeros((0,), dtype=np.int64),
            np.zeros((0,), dtype=np.float32),
        )
    max_render = int(args.max_render_patches)
    if max_render > 0 and len(render_idx) > max_render:
        stride = max(1, len(render_idx) // max_render)
        render_idx = render_idx[::stride][:max_render]
    render_t = torch.as_tensor(render_idx, device=real_feat.device, dtype=torch.long)
    local_ids_all, local_valid_all, local_dist_all = _local_index_cache(
        gh, gw, int(args.local_radius), real_feat.device
    )
    cand_ids = local_ids_all[render_t]
    cand_valid = local_valid_all[render_t]
    cand_dist = local_dist_all[render_t]
    real_m_t = torch.as_tensor(real_m.astype(bool), device=real_feat.device, dtype=torch.bool)
    cand_valid = cand_valid & real_m_t[cand_ids]
    if not bool(cand_valid.any().detach().cpu()):
        return (
            np.zeros((0,), dtype=np.int64),
            np.zeros((0,), dtype=np.int64),
            np.zeros((0,), dtype=np.float32),
        )
    local_real = qf[cand_ids]
    query = rf[render_t][:, None, :]
    scores = (local_real * query).sum(dim=-1)
    if float(args.spatial_bias_weight) > 0.0:
        scores = scores - float(args.spatial_bias_weight) * cand_dist
    scores = scores.masked_fill(~cand_valid, -1.0e9)
    vals, order = torch.topk(scores, k=min(2, int(scores.shape[1])), dim=1)
    best = vals[:, 0]
    best_order = order[:, 0]
    second = vals[:, 1] if int(vals.shape[1]) > 1 else torch.full_like(best, -1.0)
    keep = (best >= float(args.sim_thr)) & ((best - second) >= float(args.margin_thr))
    if not bool(keep.any().detach().cpu()):
        return (
            np.zeros((0,), dtype=np.int64),
            np.zeros((0,), dtype=np.int64),
            np.zeros((0,), dtype=np.float32),
        )
    kept_rows = torch.nonzero(keep, as_tuple=False).flatten()
    q_ids_np = render_t[kept_rows].detach().cpu().numpy().astype(np.int64)
    t_ids_np = cand_ids[kept_rows, best_order[kept_rows]].detach().cpu().numpy().astype(np.int64)
    sims_np = best[kept_rows].detach().cpu().numpy().astype(np.float32)
    order_np = np.argsort(sims_np)[::-1]
    if bool(int(args.unique_real_patch)):
        used: set[int] = set()
        keep_order: list[int] = []
        for oi in order_np.tolist():
            tid = int(t_ids_np[oi])
            if tid in used:
                continue
            used.add(tid)
            keep_order.append(int(oi))
        order_np = np.asarray(keep_order, dtype=np.int64)
    if int(args.max_matches) > 0:
        order_np = order_np[: int(args.max_matches)]
    return (
        q_ids_np[order_np],
        t_ids_np[order_np],
        sims_np[order_np],
    )


def _solve_refined_pose(
    obj: np.ndarray,
    img: np.ndarray,
    scene: np.ndarray,
    sims: np.ndarray,
    K: np.ndarray,
    proposal_T: np.ndarray,
    args: argparse.Namespace,
) -> dict[str, Any] | None:
    if len(obj) < int(args.min_matches):
        return None
    best: dict[str, Any] | None = None
    scene_valid = (
        np.isfinite(scene).all(axis=1) if len(scene) == len(obj) else np.ones((len(scene),), dtype=bool)
    )
    obj3 = obj[scene_valid] if len(scene_valid) == len(obj) else obj[: len(scene)]
    scene3 = scene[scene_valid]
    sims3 = sims[scene_valid] if len(sims) == len(scene_valid) else sims[: len(scene3)]
    if str(args.solver_mode) in {"kabsch", "both"} and len(scene3) >= int(args.min_inliers):
        w = np.maximum(sims3.astype(np.float64) - float(args.kabsch_sim_offset), 1.0e-3)
        try:
            Rk, tk, inl = _robust_kabsch(
                obj3.astype(np.float64),
                scene3.astype(np.float64),
                w,
                float(args.kabsch_inlier_m),
                int(args.kabsch_iters),
            )
        except Exception:
            Rk, tk, inl = None, None, None
        if Rk is not None and inl is not None and int(np.sum(inl)) >= int(args.min_inliers):
            T = np.eye(4, dtype=np.float64)
            T[:3, :3] = Rk
            T[:3, 3] = tk
            best = {
                "T": T,
                "solver_used": "kabsch3d",
                "inliers": int(np.sum(inl)),
                "inlier_ratio": float(np.sum(inl) / max(len(scene3), 1)),
                "inlier_indices": np.nonzero(inl)[0].astype(int).tolist(),
            }
    if str(args.solver_mode) in {"pnp", "both"}:
        pnp_flag_map = {
            "epnp": cv2.SOLVEPNP_EPNP,
            "sq_pnp": cv2.SOLVEPNP_SQPNP,
            "sqpnp": cv2.SOLVEPNP_SQPNP,
            "ap3p": cv2.SOLVEPNP_AP3P,
            "p3p": cv2.SOLVEPNP_P3P,
        }
        pnp_flag = pnp_flag_map.get(str(args.pnp_flag).lower(), cv2.SOLVEPNP_EPNP)
        try:
            ok, rvec, tvec, inliers = cv2.solvePnPRansac(
                obj.astype(np.float32),
                img.astype(np.float32),
                K.astype(np.float64),
                None,
                iterationsCount=int(args.pnp_iters),
                reprojectionError=float(args.pnp_reproj_px),
                confidence=float(args.pnp_confidence),
                flags=pnp_flag,
            )
        except Exception:
            ok, rvec, tvec, inliers = False, None, None, None
        if ok and inliers is not None and len(inliers) >= int(args.min_inliers):
            inl = inliers.reshape(-1)
            try:
                ok2, rvec, tvec = cv2.solvePnP(
                    obj[inl].astype(np.float32),
                    img[inl].astype(np.float32),
                    K.astype(np.float64),
                    None,
                    rvec,
                    tvec,
                    useExtrinsicGuess=True,
                    flags=cv2.SOLVEPNP_ITERATIVE,
                )
            except Exception:
                ok2 = False
            if ok2:
                if str(args.pnp_refine).lower() == "lm":
                    try:
                        rvec, tvec = cv2.solvePnPRefineLM(
                            obj[inl].astype(np.float32),
                            img[inl].astype(np.float32),
                            K.astype(np.float64),
                            None,
                            rvec,
                            tvec,
                            criteria=(
                                cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT,
                                int(args.pnp_refine_iters),
                                1.0e-7,
                            ),
                        )
                    except Exception:
                        pass
                elif str(args.pnp_refine).lower() == "vvs":
                    try:
                        rvec, tvec = cv2.solvePnPRefineVVS(
                            obj[inl].astype(np.float32),
                            img[inl].astype(np.float32),
                            K.astype(np.float64),
                            None,
                            rvec,
                            tvec,
                            criteria=(
                                cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT,
                                int(args.pnp_refine_iters),
                                1.0e-7,
                            ),
                        )
                    except Exception:
                        pass
                R, _ = cv2.Rodrigues(rvec)
                T = np.eye(4, dtype=np.float64)
                T[:3, :3] = R
                T[:3, 3] = tvec.reshape(3)
                cand = {
                    "T": T,
                    "solver_used": "pnp",
                    "pnp_flag": str(args.pnp_flag),
                    "pnp_refine": str(args.pnp_refine),
                    "inliers": int(len(inl)),
                    "inlier_ratio": float(len(inl) / max(len(obj), 1)),
                    "inlier_indices": inl.astype(int).tolist(),
                }
                if best is None or cand["inliers"] >= best["inliers"]:
                    best = cand
    if best is None:
        if bool(int(args.keep_failed_proposal)):
            return {
                "T": proposal_T,
                "solver_used": "proposal_fallback",
                "inliers": 0,
                "inlier_ratio": 0.0,
                "inlier_indices": [],
            }
        return None
    solver_T = np.asarray(best["T"], dtype=np.float64).reshape(4, 4)
    solver_update_rot = _rot_delta_deg(solver_T[:3, :3], proposal_T[:3, :3])
    solver_update_trans = float(np.linalg.norm(solver_T[:3, 3] - proposal_T[:3, 3]))
    max_update_rot = float(getattr(args, "max_update_rot_accept_deg", 0.0))
    max_update_trans = float(getattr(args, "max_update_trans_accept_m", 0.0))
    reject_reasons: list[str] = []
    if max_update_rot > 0.0 and solver_update_rot > max_update_rot:
        reject_reasons.append("rot")
    if max_update_trans > 0.0 and solver_update_trans > max_update_trans:
        reject_reasons.append("trans")
    best["solver_update_rot_deg"] = float(solver_update_rot)
    best["solver_update_trans_m"] = float(solver_update_trans)
    best["guard_rejected"] = 0
    best["guard_reject_reason"] = ""
    if reject_reasons:
        mode = str(getattr(args, "reject_large_update_mode", "fallback"))
        if mode == "skip":
            return None
        return {
            "T": proposal_T,
            "solver_used": f"{best['solver_used']}_guard_fallback",
            "inliers": int(best.get("inliers", 0)),
            "inlier_ratio": float(best.get("inlier_ratio", 0.0)),
            "inlier_indices": [int(x) for x in best.get("inlier_indices", [])],
            "solver_update_rot_deg": float(solver_update_rot),
            "solver_update_trans_m": float(solver_update_trans),
            "guard_rejected": 1,
            "guard_reject_reason": "+".join(reject_reasons),
        }
    return best


def _rot_delta_deg(Ra: np.ndarray, Rb: np.ndarray) -> float:
    val = np.clip((np.trace(Ra @ Rb.T) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.degrees(np.arccos(val)))


def _load_proposals(
    path: Path, scenes: set[str], proposal_topk: int
) -> dict[str, dict[str, list[dict[str, Any]]]]:
    groups: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for row in read_jsonl(path):
        scene = str(row.get("scene"))
        if scenes and scene not in scenes:
            continue
        if int(row.get("rank", 0)) >= int(proposal_topk):
            continue
        groups[scene][str(row["frame_id"])].append(dict(row))
    for scene in groups:
        for fid in groups[scene]:
            groups[scene][fid].sort(key=lambda r: int(r.get("rank", 0)))
    return groups


def _run_pair(
    pair: dict[str, Any],
    args: argparse.Namespace,
    model: torch.nn.Module,
    device: torch.device,
    proposals: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    scene = str(pair["scene"])
    out_dir = Path(args.out_root) / scene
    out_dir.mkdir(parents=True, exist_ok=True)
    pyrender, trimesh = _load_pyrender()
    mesh = trimesh.load(str(pair["mesh_obj"]), force="mesh", process=False)
    if hasattr(mesh, "geometry"):
        mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))
    xyz_score, rgb_score = _sample_mesh_tokens(
        Path(str(pair["mesh_obj"])), int(args.score_tokens), int(args.seed), bool(args.texture_v_flip)
    )
    diameter = float(np.linalg.norm(xyz_score.max(axis=0) - xyz_score.min(axis=0)))
    K = np.loadtxt(str(pair["cam_K"]), dtype=np.float64).reshape(3, 3)
    frame_map = json.loads(Path(str(pair["frame_map"])).read_text())
    items = sorted(frame_map.items(), key=lambda kv: int(kv[1].get("frame_idx", 0)))
    if int(args.frame_stride) > 1:
        items = items[:: int(args.frame_stride)]
    if int(args.max_frames_per_pair) > 0:
        items = items[: int(args.max_frames_per_pair)]
    if int(args.frame_shard_count) > 1:
        shard_count = int(args.frame_shard_count)
        shard_index = int(args.frame_shard_index)
        if not 0 <= shard_index < shard_count:
            raise ValueError(f"frame_shard_index must be in [0, {shard_count}), got {shard_index}")
        items = [item for pos, item in enumerate(items) if pos % shard_count == shard_index]
    sample_rgb = cv2.imread(str(items[0][1]["rgb_path"]), cv2.IMREAD_COLOR) if items else None
    native_render_size = int(max(sample_rgb.shape[:2])) if sample_rgb is not None else 640
    # Proposal poses, camera intrinsics, and real-image crop boxes all live in
    # the decoded RGB pixel grid.  Rendering into a smaller square canvas then
    # cropping with full-resolution coordinates produces empty crops whenever
    # a target moves outside that smaller canvas.  Keep the renderer at least
    # as large as the native grid; ``max_render_size`` remains a lower bound
    # for callers that already request a larger canvas.
    renderer_size = (
        max(native_render_size, int(args.max_render_size))
        if int(args.max_render_size) > 0
        else native_render_size
    )
    renderer = pyrender.OffscreenRenderer(renderer_size, renderer_size)
    rows: list[dict[str, Any]] = []
    match_rows: list[dict[str, Any]] = []
    skipped = 0
    for fpos, (fid, meta) in enumerate(items):
        prop = proposals.get(str(fid), [])
        if not prop:
            skipped += 1
            continue
        prop = prop[: int(args.proposal_topk)]
        rgb = cv2.imread(str(meta["rgb_path"]), cv2.IMREAD_COLOR)
        depth = cv2.imread(str(meta["depth_path"]), cv2.IMREAD_UNCHANGED)
        mask = cv2.imread(str(meta["mask_path"]), cv2.IMREAD_GRAYSCALE)
        if rgb is None or depth is None or mask is None:
            skipped += 1
            continue
        mask = (mask > 0).astype(np.uint8)
        box0 = _bbox(mask)
        if box0 is None:
            skipped += 1
            continue
        box = _expand_square(box0, mask.shape[:2], float(args.crop_expand))
        real_crop, real_crop_mask = _crop_image_and_mask(
            rgb, mask, box, int(args.image_size), str(args.outside_mode)
        )
        real_feat = _dino_feat(
            model,
            [real_crop],
            int(args.image_size),
            device,
            int(args.dino_layers),
            str(args.dino_pool),
        )[0]
        c, gh, gw = real_feat.shape
        centers = _patch_centers(int(args.image_size), gh, gw)
        full_xy = _crop_to_full_xy(centers, box, int(args.image_size))
        real_pm = _downsample_mask(real_crop_mask, gh, gw, float(args.real_mask_thr)).reshape(-1)
        rendered = _render_proposals(mesh, prop, rgb.shape[:2], K, renderer, pyrender)
        render_crops: list[np.ndarray] = []
        render_masks: list[np.ndarray] = []
        for img_r, dep_r, _T in rendered:
            render_mask = (dep_r > 1.0e-6).astype(np.uint8)
            img_r_bgr = img_r[:, :, ::-1].copy()
            crop_r, crop_rm = _crop_image_and_mask(
                img_r_bgr, render_mask, box, int(args.image_size), "white"
            )
            render_crops.append(crop_r)
            render_masks.append(crop_rm)
        frame_rows: list[dict[str, Any]] = []
        for start in range(0, len(render_crops), int(args.dino_batch)):
            feats = _dino_feat(
                model,
                render_crops[start : start + int(args.dino_batch)],
                int(args.image_size),
                device,
                int(args.dino_layers),
                str(args.dino_pool),
            )
            for bi in range(int(feats.shape[0])):
                cand_i = start + bi
                base_row = prop[cand_i]
                proposal_T = _as_T(base_row["T_cam_obj"])
                img_r, dep_r, _ = rendered[cand_i]
                r_pm = _downsample_mask(render_masks[cand_i], gh, gw, float(args.render_mask_thr)).reshape(
                    -1
                )
                q_idx, t_idx, sims = _local_patch_matches(feats[bi], real_feat, r_pm, real_pm, args)
                if len(q_idx) < int(args.min_matches):
                    if not bool(int(args.keep_failed_proposal)):
                        continue
                obj_pts: list[np.ndarray] = []
                img_pts: list[np.ndarray] = []
                scene_pts: list[np.ndarray] = []
                sim_keep: list[float] = []
                q_keep: list[int] = []
                t_keep: list[int] = []
                for q, t, sim in zip(q_idx.tolist(), t_idx.tolist(), sims.tolist()):
                    p_obj = _object_point_from_full_depth(
                        full_xy[int(q)], dep_r, proposal_T, K, int(args.render_depth_search_radius)
                    )
                    if p_obj is None:
                        continue
                    p_scene = _scene_point_from_depth(
                        full_xy[int(t)], depth, K, float(args.depth_scale), int(args.depth_search_radius)
                    )
                    obj_pts.append(p_obj)
                    img_pts.append(full_xy[int(t)])
                    if p_scene is not None:
                        scene_pts.append(p_scene)
                    else:
                        scene_pts.append(np.full((3,), np.nan, dtype=np.float32))
                    sim_keep.append(float(sim))
                    q_keep.append(int(q))
                    t_keep.append(int(t))
                obj_np = np.asarray(obj_pts, dtype=np.float32)
                img_np = np.asarray(img_pts, dtype=np.float32)
                scene_np0 = np.asarray(scene_pts, dtype=np.float32)
                sim_np = np.asarray(sim_keep, dtype=np.float32)
                good3 = np.isfinite(scene_np0).all(axis=1) if len(scene_np0) else np.zeros((0,), dtype=bool)
                solver_modes = ("pnp", "kabsch") if args.solver_mode == "union" else (args.solver_mode,)
                for solver_mode in solver_modes:
                    solver_args = argparse.Namespace(**vars(args))
                    solver_args.solver_mode = solver_mode
                    solved = _solve_refined_pose(
                        obj_np,
                        img_np,
                        scene_np0,
                        sim_np,
                        K,
                        proposal_T,
                        solver_args,
                    )
                    if solved is None:
                        continue
                    inlier_set = {int(x) for x in solved.get("inlier_indices", [])}
                    if bool(int(args.save_match_pack)) and len(obj_np):
                        q_full = full_xy[np.asarray(q_keep, dtype=np.int64)]
                        t_full = full_xy[np.asarray(t_keep, dtype=np.int64)]
                        max_match_rows = int(args.match_pack_max_matches_per_candidate)
                        match_limit = (
                            len(obj_np) if max_match_rows <= 0 else min(len(obj_np), max_match_rows)
                        )
                        order_match = (
                            np.argsort(sim_np)[::-1][:match_limit]
                            if len(sim_np)
                            else np.arange(match_limit)
                        )
                        for mi in order_match.tolist():
                            scene_xyz = (
                                scene_np0[mi]
                                if mi < len(scene_np0)
                                else np.full((3,), np.nan, dtype=np.float32)
                            )
                            match_rows.append(
                                {
                                    "dataset": pair.get("dataset"),
                                    "scene": scene,
                                    "asset": pair.get("asset"),
                                    "frame_id": fid,
                                    "frame_index": int(meta.get("frame_idx", fpos)),
                                    "candidate_uid": f"{scene}::{fid}::{cand_i}::{solver_mode}",
                                    "candidate_index": int(cand_i),
                                    "proposal_rank": int(base_row.get("rank", cand_i)),
                                    "proposal_score": float(base_row.get("score", 0.0)),
                                    "proposal_posterior_probability": float(
                                        base_row.get("posterior_probability", 0.0)
                                    ),
                                    "template_index": int(base_row.get("template_index", -1)),
                                    "template_name": str(base_row.get("template_name", "")),
                                    "match_index": int(mi),
                                    "obj_xyz": obj_np[mi].astype(float).tolist(),
                                    "img_uv": img_np[mi].astype(float).tolist(),
                                    "render_uv": q_full[mi].astype(float).tolist()
                                    if mi < len(q_full)
                                    else [float("nan"), float("nan")],
                                    "real_uv": t_full[mi].astype(float).tolist()
                                    if mi < len(t_full)
                                    else [float("nan"), float("nan")],
                                    "patch_disp_norm": float(
                                        np.linalg.norm(
                                            (t_full[mi] - q_full[mi]) / max(float(args.image_size), 1.0)
                                        )
                                    )
                                    if mi < len(q_full) and mi < len(t_full)
                                    else float("nan"),
                                    "sim": float(sim_np[mi]) if mi < len(sim_np) else float("nan"),
                                    "scene_xyz": scene_xyz.astype(float).tolist(),
                                    "depth_valid": int(bool(np.isfinite(scene_xyz).all())),
                                    "pnp_inlier": int(int(mi) in inlier_set),
                                    "solver_used": str(solved["solver_used"]),
                                }
                            )
                    solved_T = solved["T"]
                    T = proposal_T if bool(int(args.preserve_proposal_pose)) else solved_T
                    stats = _score_tokens(
                        xyz_score @ T[:3, :3].T + T[:3, 3][None],
                        rgb_score,
                        K,
                        mask,
                        depth,
                        rgb,
                        float(args.depth_scale),
                        diameter,
                        float(args.texture_weight),
                        float(args.depth_weight),
                        float(args.bbox_weight),
                    )
                    d_rot = _rot_delta_deg(solved_T[:3, :3], proposal_T[:3, :3])
                    d_trans = float(np.linalg.norm(solved_T[:3, 3] - proposal_T[:3, 3]))
                    update_penalty = min(1.0, d_rot / max(float(args.update_rot_norm_deg), 1.0e-6)) + min(
                        1.0, d_trans / max(float(args.update_trans_norm_m), 1.0e-6)
                    )
                    if bool(int(args.preserve_proposal_pose)):
                        score = float(base_row.get("score", 0.0))
                    else:
                        score = (
                            float(args.proposal_score_weight) * float(base_row.get("score", 0.0))
                            + float(args.inlier_weight)
                            * min(1.0, solved["inliers"] / max(float(args.inlier_norm), 1.0))
                            + float(args.inlier_ratio_weight) * float(solved["inlier_ratio"])
                            + float(args.sim_weight) * (float(np.mean(sim_np)) if len(sim_np) else 0.0)
                            + float(args.render_score_weight) * float(stats["score"])
                            + float(args.mask_f1_weight) * float(stats["mask_f1"])
                            - float(args.depth_cost_weight)
                            * min(1.0, float(stats["depth_abs_norm_median"]))
                            - float(args.update_penalty_weight) * update_penalty
                        )
                    candidate_row = dict(base_row) if bool(int(args.preserve_proposal_pose)) else {}
                    candidate_row.update(
                        {
                            "dataset": pair.get("dataset"),
                            "scene": scene,
                            "asset": pair.get("asset"),
                            "frame_id": fid,
                            "frame_index": int(meta.get("frame_idx", fpos)),
                            "candidate_uid": f"{scene}::{fid}::{cand_i}::{solver_mode}",
                            "T_cam_obj": T.reshape(-1).astype(float).tolist(),
                            "score": float(score),
                            "rank": -1,
                            "diameter_m": float(diameter),
                            "solver": "pose_conditioned_dinov3_local_corr",
                            "pose_matrix": "se3_matrix",
                            "proposal_rank": int(base_row.get("rank", cand_i)),
                            "proposal_score": float(base_row.get("score", 0.0)),
                            "proposal_posterior_probability": float(
                                base_row.get("posterior_probability", 0.0)
                            ),
                            "proposal_solver": str(base_row.get("solver", "")),
                            "template_index": int(base_row.get("template_index", -1)),
                            "template_name": str(base_row.get("template_name", "")),
                            "matches": int(len(obj_np)),
                            "depth_matches": int(np.sum(good3)),
                            "inliers": int(solved["inliers"]),
                            "inlier_ratio": float(solved["inlier_ratio"]),
                            "sim_mean": float(np.mean(sim_np)) if len(sim_np) else float("nan"),
                            "sim_top": float(np.max(sim_np)) if len(sim_np) else float("nan"),
                            "solver_used": str(solved["solver_used"]),
                            "update_rot_deg": float(d_rot),
                            "update_trans_m": float(d_trans),
                            "solver_update_rot_deg": float(solved.get("solver_update_rot_deg", d_rot)),
                            "solver_update_trans_m": float(solved.get("solver_update_trans_m", d_trans)),
                            "guard_rejected": int(solved.get("guard_rejected", 0)),
                            "guard_reject_reason": str(solved.get("guard_reject_reason", "")),
                            "match_field_preserved_proposal_pose": int(
                                bool(int(args.preserve_proposal_pose))
                            ),
                            **{k: float(v) for k, v in stats.items()},
                        }
                    )
                    frame_rows.append(candidate_row)
        frame_rows.sort(key=lambda r: float(r["score"]), reverse=True)
        for rank, row in enumerate(frame_rows[: int(args.topk)]):
            row["rank"] = int(rank)
            rows.append(row)
        if int(args.progress_every) > 0 and (fpos + 1) % int(args.progress_every) == 0:
            print(
                json.dumps(
                    {
                        "scene": scene,
                        "frames_done": fpos + 1,
                        "rows": len(rows),
                        "last_frame_rows": len(frame_rows),
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
    renderer.delete()
    write_jsonl(out_dir / "pose_conditioned_dino_candidates.jsonl", rows)
    if bool(int(args.save_match_pack)):
        write_jsonl(out_dir / "pose_conditioned_dino_match_pack.jsonl", match_rows)
    return {
        "scene": scene,
        "frames": len({r["frame_id"] for r in rows}),
        "rows": len(rows),
        "match_rows": len(match_rows),
        "skipped": int(skipped),
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    torch.manual_seed(args.seed)
    cv2.setRNGSeed(args.seed)
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    device = torch.device(str(args.device))
    if device.type == "cuda" and not torch.cuda.is_available():
        device = torch.device("cpu")
    model = _load_dino_model(str(args.dino_repo), str(args.dino_model), device, str(args.dino_weights))
    scenes = {x.strip() for x in str(args.scenes).replace(",", " ").split() if x.strip()}
    datasets = {x.strip() for x in str(args.datasets).replace(",", " ").split() if x.strip()}
    pairs = _load_pairs(Path(args.pairs_jsonl), scenes, datasets, int(args.max_pairs), int(args.min_frames))
    pair_scenes = {str(p["scene"]) for p in pairs}
    prop_groups = _load_proposals(
        Path(args.proposal_candidates_jsonl), pair_scenes, int(args.proposal_topk)
    )
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    summaries = [
        _run_pair(pair, args, model, device, prop_groups.get(str(pair["scene"]), {})) for pair in pairs
    ]
    all_rows: list[dict[str, Any]] = []
    for s in summaries:
        all_rows.extend(read_jsonl(out_root / str(s["scene"]) / "pose_conditioned_dino_candidates.jsonl"))
    cand_path = out_root / "pose_conditioned_dino_candidates_all.jsonl"
    write_jsonl(cand_path, all_rows)
    match_path = out_root / "pose_conditioned_dino_match_pack_all.jsonl"
    all_match_rows: list[dict[str, Any]] = []
    if bool(int(args.save_match_pack)):
        for s in summaries:
            mp = out_root / str(s["scene"]) / "pose_conditioned_dino_match_pack.jsonl"
            if mp.exists():
                all_match_rows.extend(read_jsonl(mp))
        write_jsonl(match_path, all_match_rows)
    summary = {
        "method": "geocorr",
        "out_root": str(out_root),
        "candidates_jsonl": str(cand_path),
        "proposal_candidates_jsonl": str(args.proposal_candidates_jsonl),
        "pairs": len(summaries),
        "frames": len({(r["scene"], r["frame_id"]) for r in all_rows}),
        "rows": len(all_rows),
        "match_rows": len(all_match_rows),
        "match_pack_jsonl": str(match_path) if bool(int(args.save_match_pack)) else "",
        "topk": int(args.topk),
        "proposal_topk": int(args.proposal_topk),
        "protocol": "teacher-free pose-conditioned DINOv3 local correspondence + PnP/RGB-D Kabsch; no FP/RGBTrack/GT pose inputs.",
        "pair_summaries": summaries,
    }
    write_json(out_root / "pose_conditioned_dino_summary.json", summary)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return summary


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--pairs_jsonl",
        type=Path,
        required=True,
    )
    p.add_argument(
        "--proposal_candidates_jsonl",
        type=Path,
        required=True,
    )
    p.add_argument("--out_root", type=Path, required=True)
    p.add_argument("--datasets", default="")
    p.add_argument("--scenes", default="")
    p.add_argument("--max_pairs", type=int, default=0)
    p.add_argument("--min_frames", type=int, default=1)
    p.add_argument("--frame_stride", type=int, default=20)
    p.add_argument("--max_frames_per_pair", type=int, default=0)
    p.add_argument("--frame_shard_count", type=int, default=1)
    p.add_argument("--frame_shard_index", type=int, default=0)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--dino_repo", default="third_party/dinov3")
    p.add_argument("--dino_model", default="dinov3_vitb16")
    p.add_argument("--dino_weights", default="checkpoints/dinov3/model.safetensors")
    p.add_argument("--dino_layers", type=int, default=1)
    p.add_argument("--dino_pool", choices=["last", "mean", "concat"], default="last")
    p.add_argument("--dino_batch", type=int, default=12)
    p.add_argument("--image_size", type=int, default=512)
    p.add_argument("--crop_expand", type=float, default=1.35)
    p.add_argument("--outside_mode", choices=["white", "dim", "blur", "raw"], default="dim")
    p.add_argument("--max_render_size", type=int, default=0)
    p.add_argument("--proposal_topk", type=int, default=64)
    p.add_argument("--topk", type=int, default=64)
    p.add_argument("--local_radius", type=int, default=4)
    p.add_argument("--spatial_bias_weight", type=float, default=0.0)
    p.add_argument("--unique_real_patch", type=int, default=0)
    p.add_argument("--max_render_patches", type=int, default=512)
    p.add_argument("--real_mask_thr", type=float, default=0.03)
    p.add_argument("--render_mask_thr", type=float, default=0.03)
    p.add_argument("--min_matches", type=int, default=10)
    p.add_argument("--min_inliers", type=int, default=6)
    p.add_argument("--sim_thr", type=float, default=0.30)
    p.add_argument("--margin_thr", type=float, default=0.0)
    p.add_argument("--max_matches", type=int, default=160)
    p.add_argument("--solver_mode", choices=["pnp", "kabsch", "both", "union"], default="both")
    p.add_argument("--keep_failed_proposal", type=int, default=0)
    p.add_argument("--pnp_iters", type=int, default=256)
    p.add_argument("--pnp_reproj_px", type=float, default=8.0)
    p.add_argument("--pnp_confidence", type=float, default=0.995)
    p.add_argument("--pnp_flag", choices=["epnp", "sqpnp", "sq_pnp", "ap3p", "p3p"], default="epnp")
    p.add_argument("--pnp_refine", choices=["none", "lm", "vvs"], default="none")
    p.add_argument("--pnp_refine_iters", type=int, default=20)
    p.add_argument("--depth_scale", type=float, default=1000.0)
    p.add_argument("--depth_search_radius", type=int, default=2)
    p.add_argument("--render_depth_search_radius", type=int, default=2)
    p.add_argument("--kabsch_inlier_m", type=float, default=0.03)
    p.add_argument("--kabsch_iters", type=int, default=96)
    p.add_argument("--kabsch_sim_offset", type=float, default=0.15)
    p.add_argument("--score_tokens", type=int, default=4096)
    p.add_argument("--texture_v_flip", type=int, default=1)
    p.add_argument("--texture_weight", type=float, default=0.15)
    p.add_argument("--depth_weight", type=float, default=0.18)
    p.add_argument("--bbox_weight", type=float, default=0.08)
    p.add_argument("--proposal_score_weight", type=float, default=0.15)
    p.add_argument("--inlier_weight", type=float, default=1.0)
    p.add_argument("--inlier_norm", type=float, default=40.0)
    p.add_argument("--inlier_ratio_weight", type=float, default=0.75)
    p.add_argument("--sim_weight", type=float, default=0.35)
    p.add_argument("--render_score_weight", type=float, default=0.35)
    p.add_argument("--mask_f1_weight", type=float, default=0.25)
    p.add_argument("--depth_cost_weight", type=float, default=0.10)
    p.add_argument("--update_penalty_weight", type=float, default=0.10)
    p.add_argument("--update_rot_norm_deg", type=float, default=45.0)
    p.add_argument("--update_trans_norm_m", type=float, default=0.05)
    p.add_argument("--max_update_rot_accept_deg", type=float, default=0.0)
    p.add_argument("--max_update_trans_accept_m", type=float, default=0.0)
    p.add_argument("--reject_large_update_mode", choices=["fallback", "skip"], default="fallback")
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--progress_every", type=int, default=20)
    p.add_argument("--save_match_pack", type=int, default=0)
    p.add_argument("--match_pack_max_matches_per_candidate", type=int, default=160)
    p.add_argument(
        "--preserve_proposal_pose",
        type=int,
        default=0,
        help="Extract correspondence/match fields without replacing the input candidate pose or score.",
    )
    return p.parse_args()


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()

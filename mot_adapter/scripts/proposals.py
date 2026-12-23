#!/usr/bin/env python3
"""Generate pose proposals by matching DINOv3 patches in rendered templates and RGB crops, then solving PnP."""

from __future__ import annotations

import argparse
import json
import math
import sys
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
from mot_adapter.scripts.rendering import (  # noqa: E402
    _bbox,
    _cv_to_gl,
    _expand_square,
    _load_pyrender,
    _masked_crop,
    _object_point_from_template_depth,
    _pose_template,
)
from mot_adapter.scripts.geometry import (  # noqa: E402
    _load_pairs,
    _parse_floats,
    _rotation_bank,
    _sample_mesh_tokens,
    _score_tokens,
)


def _dino_feat(
    model: torch.nn.Module,
    images: list[np.ndarray],
    size: int,
    device: torch.device,
    layers: int = 1,
    pool: str = "last",
) -> torch.Tensor:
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


def _downsample_mask(mask: np.ndarray, gh: int, gw: int) -> np.ndarray:
    mm = cv2.resize(mask.astype(np.float32), (int(gw), int(gh)), interpolation=cv2.INTER_AREA)
    return mm > 0.05


def _patch_centers(size: int, gh: int, gw: int) -> np.ndarray:
    xs = (np.arange(gw, dtype=np.float32) + 0.5) * float(size) / float(gw)
    ys = (np.arange(gh, dtype=np.float32) + 0.5) * float(size) / float(gh)
    xv, yv = np.meshgrid(xs, ys)
    return np.stack([xv, yv], axis=-1).reshape(-1, 2)


def _template_memory(
    pair: dict[str, Any], args: argparse.Namespace, model: torch.nn.Module, device: torch.device
) -> list[dict[str, Any]]:
    pyrender, trimesh = _load_pyrender()
    mesh = trimesh.load(str(pair["mesh_obj"]), force="mesh", process=False)
    if hasattr(mesh, "geometry"):
        mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))
    xyz = np.asarray(mesh.vertices, dtype=np.float64)
    R_bank = _rotation_bank(
        _parse_floats(args.yaws), _parse_floats(args.pitches), _parse_floats(args.rolls)
    )
    if int(args.max_templates) > 0:
        R_bank = R_bank[: int(args.max_templates)]
    size = int(args.template_size)
    Kt = np.asarray(
        [
            [float(args.template_fx), 0.0, size * 0.5],
            [0.0, float(args.template_fx), size * 0.5],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    renderer = pyrender.OffscreenRenderer(size, size)
    scene = pyrender.Scene(bg_color=[255, 255, 255, 0], ambient_light=[0.85, 0.85, 0.85])
    pm = pyrender.Mesh.from_trimesh(mesh, smooth=False)
    mesh_node = scene.add(pm, pose=np.eye(4))
    camera = pyrender.IntrinsicsCamera(
        fx=float(args.template_fx),
        fy=float(args.template_fx),
        cx=size * 0.5,
        cy=size * 0.5,
        znear=0.01,
        zfar=10.0,
    )
    scene.add(camera, pose=np.eye(4))
    scene.add(pyrender.DirectionalLight(color=np.ones(3), intensity=2.5), pose=np.eye(4))
    rendered: list[np.ndarray] = []
    depths: list[np.ndarray] = []
    Ts: list[np.ndarray] = []
    names: list[str] = []
    tids: list[int] = []
    for tidx, (R, name) in enumerate(R_bank):
        T = _pose_template(R, xyz, size, float(args.template_fill_frac), float(args.template_fx))
        try:
            scene.set_pose(mesh_node, pose=_cv_to_gl() @ T)
            color, depth = renderer.render(scene)
            img = color[:, :, :3].astype(np.uint8)
            dep = depth.astype(np.float32)
        except Exception:
            continue
        if int(np.count_nonzero(dep > 1.0e-6)) < int(args.min_template_pixels):
            continue
        rendered.append(img)
        depths.append(dep)
        Ts.append(T)
        names.append(name)
        tids.append(tidx)
    renderer.delete()
    memory: list[dict[str, Any]] = []
    for start in range(0, len(rendered), int(args.dino_batch)):
        imgs = rendered[start : start + int(args.dino_batch)]
        feat = _dino_feat(
            model, imgs, int(args.template_size), device, int(args.dino_layers), str(args.dino_pool)
        )
        _, c, gh, gw = feat.shape
        centers = _patch_centers(int(args.template_size), gh, gw)
        for bi, img in enumerate(imgs):
            dep = depths[start + bi]
            T = Ts[start + bi]
            m = _downsample_mask((dep > 1.0e-6).astype(np.uint8), gh, gw).reshape(-1)
            desc = feat[bi].permute(1, 2, 0).reshape(-1, c).detach().cpu().numpy().astype(np.float32)
            obj_pts: list[np.ndarray] = []
            keep_desc: list[np.ndarray] = []
            keep_xy: list[np.ndarray] = []
            for pi, ok in enumerate(m):
                if not ok:
                    continue
                p_obj = _object_point_from_template_depth(
                    (float(centers[pi, 0]), float(centers[pi, 1])), dep, T, Kt
                )
                if p_obj is None:
                    continue
                obj_pts.append(p_obj)
                keep_desc.append(desc[pi])
                keep_xy.append(centers[pi])
            if len(obj_pts) < int(args.min_template_patches):
                continue
            memory.append(
                {
                    "template_index": int(tids[start + bi]),
                    "template_name": names[start + bi],
                    "T_template": T.astype(np.float32),
                    "desc": torch.as_tensor(
                        np.stack(keep_desc, axis=0), device=device, dtype=torch.float32
                    ),
                    "obj_pts": np.stack(obj_pts, axis=0).astype(np.float32),
                    "patch_xy": np.stack(keep_xy, axis=0).astype(np.float32),
                    "patches": int(len(obj_pts)),
                }
            )
        if int(args.progress_every) > 0:
            print(
                json.dumps(
                    {
                        "scene": pair["scene"],
                        "templates_encoded": min(start + len(imgs), len(rendered)),
                        "memory": len(memory),
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
    return memory


def _real_patch_features(
    rgb_bgr: np.ndarray,
    mask: np.ndarray,
    args: argparse.Namespace,
    model: torch.nn.Module,
    device: torch.device,
) -> tuple[torch.Tensor | None, np.ndarray | None, tuple[int, int, int, int], np.ndarray]:
    box0 = _bbox(mask)
    if box0 is None:
        return (
            None,
            None,
            (0, 0, rgb_bgr.shape[1] - 1, rgb_bgr.shape[0] - 1),
            np.zeros((0, 2), dtype=np.float32),
        )
    box = _expand_square(box0, mask.shape[:2], float(args.crop_expand))
    crop, mc = _masked_crop(rgb_bgr, mask, box, int(args.image_size))
    feat = _dino_feat(
        model, [crop], int(args.image_size), device, int(args.dino_layers), str(args.dino_pool)
    )[0]
    c, gh, gw = feat.shape
    pm = _downsample_mask(mc, gh, gw).reshape(-1)
    desc = feat.permute(1, 2, 0).reshape(-1, c)
    centers = _patch_centers(int(args.image_size), gh, gw)
    if not np.any(pm):
        return None, None, box, centers
    idx = np.nonzero(pm)[0]
    desc = desc[idx]
    x1, y1, x2, y2 = box
    sx = float(x2 - x1 + 1) / float(args.image_size)
    sy = float(y2 - y1 + 1) / float(args.image_size)
    full_xy = np.stack([float(x1) + centers[idx, 0] * sx, float(y1) + centers[idx, 1] * sy], axis=1).astype(
        np.float32
    )
    return desc, idx.astype(np.int64), box, full_xy


def _pnp_from_template(
    tmpl: dict[str, Any],
    real_desc: torch.Tensor,
    real_xy: np.ndarray,
    depth: np.ndarray,
    K: np.ndarray,
    args: argparse.Namespace,
) -> dict[str, Any] | None:
    if real_desc is None or int(real_desc.shape[0]) < int(args.min_real_patches):
        return None
    td = tmpl["desc"]
    sim = td @ real_desc.T
    if sim.numel() == 0:
        return None
    topv, topi = torch.topk(sim, k=min(2, int(sim.shape[1])), dim=1)
    if topv.shape[1] == 1:
        margin = topv[:, 0]
    else:
        margin = topv[:, 0] - topv[:, 1]
    keep = (topv[:, 0] >= float(args.sim_thr)) & (margin >= float(args.margin_thr))
    if int(keep.sum().item()) < int(args.min_matches):
        # Fall back to the globally best matches for low-texture views.
        vals, flat = torch.topk(sim.reshape(-1), k=min(int(args.max_matches), int(sim.numel())))
        qi = flat // int(sim.shape[1])
        ti = flat % int(sim.shape[1])
        keep_mask = vals >= float(args.fallback_sim_thr)
        qi = qi[keep_mask]
        ti = ti[keep_mask]
        vals = vals[keep_mask]
    else:
        qi = torch.nonzero(keep, as_tuple=False).flatten()
        ti = topi[qi, 0]
        vals = topv[qi, 0]
    if len(qi) < int(args.min_matches):
        return None
    order = torch.argsort(vals, descending=True)[: int(args.max_matches)]
    qi_np = qi[order].detach().cpu().numpy().astype(np.int64)
    ti_np = ti[order].detach().cpu().numpy().astype(np.int64)
    sims_np = vals[order].detach().cpu().numpy().astype(np.float32)
    # Unique image patch target, greedy by similarity.
    obj_pts: list[np.ndarray] = []
    img_pts: list[np.ndarray] = []
    sim_pts: list[float] = []
    used: set[int] = set()
    for q, t, _s in zip(qi_np, ti_np, sims_np):
        if int(t) in used and bool(int(args.unique_image_patch)):
            continue
        used.add(int(t))
        obj_pts.append(tmpl["obj_pts"][int(q)])
        img_pts.append(real_xy[int(t)])
        sim_pts.append(float(_s))
    if len(obj_pts) < int(args.min_matches):
        return None
    obj = np.asarray(obj_pts, dtype=np.float32)
    img = np.asarray(img_pts, dtype=np.float32)
    if str(args.solver_mode) in {"kabsch", "both"}:
        scene_pts: list[np.ndarray] = []
        obj3: list[np.ndarray] = []
        sims3: list[float] = []
        h, w = depth.shape[:2]
        for p_obj, p_img, sim in zip(obj, img, sim_pts):
            u = int(round(float(p_img[0])))
            v = int(round(float(p_img[1])))
            if u < 0 or u >= w or v < 0 or v >= h:
                continue
            z = float(depth[v, u]) / float(args.depth_scale)
            if not math.isfinite(z) or z <= 1.0e-6:
                r = int(args.depth_search_radius)
                patch = depth[max(0, v - r) : min(h, v + r + 1), max(0, u - r) : min(w, u + r + 1)].astype(
                    np.float64
                ) / float(args.depth_scale)
                vals = patch[patch > 1.0e-6]
                if len(vals) == 0:
                    continue
                z = float(np.median(vals))
            x = (float(p_img[0]) - float(K[0, 2])) * z / float(K[0, 0])
            y = (float(p_img[1]) - float(K[1, 2])) * z / float(K[1, 1])
            scene_pts.append(np.asarray([x, y, z], dtype=np.float32))
            obj3.append(np.asarray(p_obj, dtype=np.float32))
            sims3.append(float(sim))
        if len(scene_pts) >= int(args.min_inliers):
            X = np.asarray(obj3, dtype=np.float64)
            Y = np.asarray(scene_pts, dtype=np.float64)
            W = np.asarray(sims3, dtype=np.float64)
            W = np.maximum(W - float(args.kabsch_sim_offset), 1.0e-3)
            try:
                Rk, tk, inl = _robust_kabsch(X, Y, W, float(args.kabsch_inlier_m), int(args.kabsch_iters))
            except Exception:
                Rk, tk, inl = None, None, None
            if Rk is not None and inl is not None and int(np.sum(inl)) >= int(args.min_inliers):
                T = np.eye(4, dtype=np.float64)
                T[:3, :3] = Rk
                T[:3, 3] = tk
                if str(args.solver_mode) == "kabsch":
                    return {
                        "T": T,
                        "matches": int(len(obj_pts)),
                        "inliers": int(np.sum(inl)),
                        "inlier_ratio": float(np.sum(inl) / max(len(obj_pts), 1)),
                        "sim_mean": float(np.mean(sims_np)) if len(sims_np) else float("nan"),
                        "sim_top": float(np.max(sims_np)) if len(sims_np) else float("nan"),
                        "template_index": int(tmpl["template_index"]),
                        "template_name": str(tmpl["template_name"]),
                        "template_patches": int(tmpl["patches"]),
                        "solver_used": "kabsch3d",
                    }
    try:
        ok, rvec, tvec, inliers = cv2.solvePnPRansac(
            obj,
            img,
            K.astype(np.float64),
            None,
            iterationsCount=int(args.pnp_iters),
            reprojectionError=float(args.pnp_reproj_px),
            confidence=float(args.pnp_confidence),
            flags=cv2.SOLVEPNP_EPNP,
        )
    except Exception:
        return None
    if not ok or inliers is None or len(inliers) < int(args.min_inliers):
        return None
    inl = inliers.reshape(-1)
    try:
        ok2, rvec, tvec = cv2.solvePnP(
            obj[inl],
            img[inl],
            K.astype(np.float64),
            None,
            rvec,
            tvec,
            useExtrinsicGuess=True,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not ok2:
            return None
    except Exception:
        return None
    R, _ = cv2.Rodrigues(rvec)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = tvec.reshape(3)
    return {
        "T": T,
        "matches": int(len(obj_pts)),
        "inliers": int(len(inl)),
        "inlier_ratio": float(len(inl) / max(len(obj_pts), 1)),
        "sim_mean": float(np.mean(sims_np)) if len(sims_np) else float("nan"),
        "sim_top": float(np.max(sims_np)) if len(sims_np) else float("nan"),
        "template_index": int(tmpl["template_index"]),
        "template_name": str(tmpl["template_name"]),
        "template_patches": int(tmpl["patches"]),
        "solver_used": "pnp",
    }


def _weighted_kabsch(X: np.ndarray, Y: np.ndarray, W: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    W = np.asarray(W, dtype=np.float64)
    W = np.maximum(W, 0.0)
    if len(X) < 3 or float(W.sum()) <= 1.0e-12:
        raise RuntimeError("too_few_points")
    W = W / float(W.sum())
    cx = np.sum(X * W[:, None], axis=0)
    cy = np.sum(Y * W[:, None], axis=0)
    Xc = X - cx[None]
    Yc = Y - cy[None]
    H = Xc.T @ (Yc * W[:, None])
    U, _, Vt = np.linalg.svd(H)
    S = np.eye(3, dtype=np.float64)
    if float(np.linalg.det(Vt.T @ U.T)) < 0:
        S[2, 2] = -1.0
    R = Vt.T @ S @ U.T
    t = cy - R @ cx
    return R, t


def _robust_kabsch(
    X: np.ndarray, Y: np.ndarray, W: np.ndarray, thr: float, iters: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(17)
    n = len(X)
    best_inl: np.ndarray | None = None
    best_score = -1
    if n < 3:
        raise RuntimeError("too_few_points")
    for _ in range(max(1, int(iters))):
        if n > 6:
            idx = rng.choice(n, size=6, replace=False)
        else:
            idx = np.arange(n)
        try:
            R, t = _weighted_kabsch(X[idx], Y[idx], W[idx])
        except Exception:
            continue
        err = np.linalg.norm(X @ R.T + t[None] - Y, axis=1)
        inl = err <= float(thr)
        score = int(np.sum(inl))
        if score > best_score:
            best_score = score
            best_inl = inl
    if best_inl is None:
        raise RuntimeError("kabsch_failed")
    if int(np.sum(best_inl)) >= 3:
        R, t = _weighted_kabsch(X[best_inl], Y[best_inl], W[best_inl])
    else:
        R, t = _weighted_kabsch(X, Y, W)
        best_inl = np.ones((n,), dtype=bool)
    err = np.linalg.norm(X @ R.T + t[None] - Y, axis=1)
    best_inl = err <= float(thr)
    if int(np.sum(best_inl)) >= 3:
        R, t = _weighted_kabsch(X[best_inl], Y[best_inl], W[best_inl])
    return R, t, best_inl


def _run_pair(
    pair: dict[str, Any], args: argparse.Namespace, model: torch.nn.Module, device: torch.device
) -> dict[str, Any]:
    scene = str(pair["scene"])
    out_dir = Path(args.out_root) / scene
    out_dir.mkdir(parents=True, exist_ok=True)
    K = np.loadtxt(str(pair["cam_K"]), dtype=np.float64).reshape(3, 3)
    xyz_score, rgb_score = _sample_mesh_tokens(
        Path(str(pair["mesh_obj"])), int(args.score_tokens), int(args.seed), bool(args.texture_v_flip)
    )
    diameter = float(np.linalg.norm(xyz_score.max(axis=0) - xyz_score.min(axis=0)))
    memory = _template_memory(pair, args, model, device)
    frame_map = json.loads(Path(str(pair["frame_map"])).read_text())
    items = sorted(frame_map.items(), key=lambda kv: int(kv[1].get("frame_idx", 0)))
    if int(args.frame_stride) > 1:
        items = items[:: int(args.frame_stride)]
    if int(args.max_frames_per_pair) > 0:
        items = items[: int(args.max_frames_per_pair)]
    rows: list[dict[str, Any]] = []
    skipped = 0
    scene_dir = Path(str(pair["scene_dir"]))
    for fpos, (fid, meta) in enumerate(items):
        rgb = cv2.imread(str(scene_dir / "rgb" / f"{fid}.png"), cv2.IMREAD_COLOR)
        depth = cv2.imread(str(scene_dir / "depth" / f"{fid}.png"), cv2.IMREAD_UNCHANGED)
        mask = cv2.imread(str(scene_dir / "masks" / f"{fid}.png"), cv2.IMREAD_GRAYSCALE)
        if rgb is None or depth is None or mask is None:
            skipped += 1
            continue
        mask = (mask > 0).astype(np.uint8)
        real_desc, _real_idx, _box, real_xy = _real_patch_features(rgb, mask, args, model, device)
        if real_desc is None:
            skipped += 1
            continue
        cands: list[dict[str, Any]] = []
        for tmpl in memory:
            cand = _pnp_from_template(tmpl, real_desc, real_xy, depth, K, args)
            if cand is None:
                continue
            T = cand["T"]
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
            score = (
                float(args.inlier_weight) * min(1.0, cand["inliers"] / max(float(args.inlier_norm), 1.0))
                + float(args.inlier_ratio_weight) * cand["inlier_ratio"]
                + float(args.sim_weight) * cand["sim_mean"]
                + float(args.render_score_weight) * float(stats["score"])
                + float(args.mask_f1_weight) * float(stats["mask_f1"])
                - float(args.depth_cost_weight) * min(1.0, float(stats["depth_abs_norm_median"]))
            )
            cands.append(
                {
                    "dataset": pair.get("dataset"),
                    "scene": scene,
                    "asset": pair.get("asset"),
                    "frame_id": fid,
                    "frame_index": int(meta.get("frame_idx", fpos)),
                    "T_cam_obj": T.reshape(-1).astype(float).tolist(),
                    "score": float(score),
                    "rank": -1,
                    "diameter_m": float(diameter),
                    "solver": "dinov3_patch_pnp",
                    "pose_matrix": "se3_matrix",
                    **{k: v for k, v in cand.items() if k != "T"},
                    **{k: float(v) for k, v in stats.items()},
                }
            )
        cands.sort(key=lambda r: float(r["score"]), reverse=True)
        for rank, row in enumerate(cands[: int(args.topk)]):
            row["rank"] = int(rank)
            rows.append(row)
        if int(args.progress_every) > 0 and (fpos + 1) % int(args.progress_every) == 0:
            print(
                json.dumps(
                    {"scene": scene, "frames_done": fpos + 1, "rows": len(rows), "memory": len(memory)},
                    sort_keys=True,
                ),
                flush=True,
            )
    write_jsonl(out_dir / "dino_correspondence_candidates.jsonl", rows)
    return {
        "scene": scene,
        "frames": len({r["frame_id"] for r in rows}),
        "rows": len(rows),
        "memory": len(memory),
        "skipped": int(skipped),
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    torch.manual_seed(args.seed)
    cv2.setRNGSeed(args.seed)
    device = torch.device(str(args.device))
    if device.type == "cuda" and not torch.cuda.is_available():
        device = torch.device("cpu")
    model = _load_dino_model(str(args.dino_repo), str(args.dino_model), device, str(args.dino_weights))
    scenes = {x.strip() for x in str(args.scenes).replace(",", " ").split() if x.strip()}
    datasets = {x.strip() for x in str(args.datasets).replace(",", " ").split() if x.strip()}
    pairs = _load_pairs(Path(args.pairs_jsonl), scenes, datasets, int(args.max_pairs), int(args.min_frames))
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    summaries = [_run_pair(pair, args, model, device) for pair in pairs]
    all_rows: list[dict[str, Any]] = []
    for s in summaries:
        all_rows.extend(read_jsonl(out_root / str(s["scene"]) / "dino_correspondence_candidates.jsonl"))
    cand_path = out_root / "dino_correspondence_candidates_all.jsonl"
    write_jsonl(cand_path, all_rows)
    summary = {
        "method": "proposals",
        "out_root": str(out_root),
        "candidates_jsonl": str(cand_path),
        "pairs": len(summaries),
        "frames": len({(r["scene"], r["frame_id"]) for r in all_rows}),
        "rows": len(all_rows),
        "topk": int(args.topk),
        "protocol": "teacher-free DINOv3 rendered-object-memory patch correspondences + PnP; no FP/RGBTrack/GT pose inputs.",
        "pair_summaries": summaries,
    }
    write_json(out_root / "dino_correspondence_summary.json", summary)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return summary


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--pairs_jsonl",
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
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--dino_repo", default="third_party/dinov3")
    p.add_argument("--dino_model", default="dinov3_vitb16")
    p.add_argument("--dino_weights", default="checkpoints/dinov3/model.safetensors")
    p.add_argument("--dino_layers", type=int, default=1)
    p.add_argument("--dino_pool", choices=["last", "mean", "concat"], default="last")
    p.add_argument("--dino_batch", type=int, default=24)
    p.add_argument("--template_size", type=int, default=384)
    p.add_argument("--image_size", type=int, default=512)
    p.add_argument("--template_fx", type=float, default=520.0)
    p.add_argument("--template_fill_frac", type=float, default=0.82)
    p.add_argument("--crop_expand", type=float, default=1.35)
    p.add_argument("--yaws", default="0,30,60,90,120,150,180,210,240,270,300,330")
    p.add_argument("--pitches", default="-60,-30,0,30,60")
    p.add_argument("--rolls", default="0,90,180,270")
    p.add_argument("--max_templates", type=int, default=0)
    p.add_argument("--min_template_pixels", type=int, default=256)
    p.add_argument("--min_template_patches", type=int, default=12)
    p.add_argument("--min_real_patches", type=int, default=12)
    p.add_argument("--min_matches", type=int, default=8)
    p.add_argument("--min_inliers", type=int, default=6)
    p.add_argument("--sim_thr", type=float, default=0.35)
    p.add_argument("--fallback_sim_thr", type=float, default=0.25)
    p.add_argument("--margin_thr", type=float, default=0.01)
    p.add_argument("--max_matches", type=int, default=96)
    p.add_argument("--unique_image_patch", type=int, default=1)
    p.add_argument("--pnp_iters", type=int, default=256)
    p.add_argument("--pnp_reproj_px", type=float, default=8.0)
    p.add_argument("--pnp_confidence", type=float, default=0.995)
    p.add_argument("--solver_mode", choices=["pnp", "kabsch", "both"], default="both")
    p.add_argument("--depth_search_radius", type=int, default=2)
    p.add_argument("--kabsch_inlier_m", type=float, default=0.025)
    p.add_argument("--kabsch_iters", type=int, default=96)
    p.add_argument("--kabsch_sim_offset", type=float, default=0.15)
    p.add_argument("--topk", type=int, default=64)
    p.add_argument("--score_tokens", type=int, default=4096)
    p.add_argument("--depth_scale", type=float, default=1000.0)
    p.add_argument("--texture_v_flip", type=int, default=1)
    p.add_argument("--texture_weight", type=float, default=0.15)
    p.add_argument("--depth_weight", type=float, default=0.18)
    p.add_argument("--bbox_weight", type=float, default=0.08)
    p.add_argument("--inlier_weight", type=float, default=1.0)
    p.add_argument("--inlier_norm", type=float, default=40.0)
    p.add_argument("--inlier_ratio_weight", type=float, default=0.75)
    p.add_argument("--sim_weight", type=float, default=0.35)
    p.add_argument("--render_score_weight", type=float, default=0.30)
    p.add_argument("--mask_f1_weight", type=float, default=0.25)
    p.add_argument("--depth_cost_weight", type=float, default=0.10)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--progress_every", type=int, default=20)
    return p.parse_args()


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()

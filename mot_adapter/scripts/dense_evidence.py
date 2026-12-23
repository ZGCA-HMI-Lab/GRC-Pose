"""Measure render-to-observation LoFTR evidence for each fixed pose hypothesis."""

import argparse
import math
from pathlib import Path

import numpy as np
import torch

from mot_adapter.scripts.motion import _load_frame, _sample, _backproject, load_loftr
from mot_adapter.scripts.multiobject_stageb_utils import read_jsonl, write_jsonl
from mot_adapter.scripts.rendering import _load_pyrender, _render_template


def _weighted_se3(
    src: torch.Tensor, dst: torch.Tensor, weight: torch.Tensor, iters: int, huber_m: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    w = weight.clamp_min(1.0e-6)
    R = torch.eye(3, device=src.device, dtype=src.dtype)
    t = torch.zeros(3, device=src.device, dtype=src.dtype)
    for _ in range(max(1, iters)):
        w = w / w.sum().clamp_min(1.0e-6)
        cs = (w[:, None] * src).sum(0)
        cd = (w[:, None] * dst).sum(0)
        H = (w[:, None] * (src - cs)).T @ (dst - cd)
        U, _, Vh = torch.linalg.svd(H)
        R = Vh.T @ U.T
        if torch.det(R) < 0:
            Vh = Vh.clone()
            Vh[-1] *= -1
            R = Vh.T @ U.T
        t = cd - R @ cs
        resid = torch.linalg.norm(src @ R.T + t - dst, dim=-1)
        robust = torch.where(resid <= huber_m, torch.ones_like(resid), huber_m / resid.clamp_min(1.0e-6))
        w = weight * robust
    return R, t, resid


def _rot_deg(A: torch.Tensor, B: torch.Tensor) -> float:
    c = ((torch.trace(A @ B.T) - 1.0) * 0.5).clamp(-1.0, 1.0)
    return math.degrees(float(torch.acos(c)))


@torch.inference_mode()
def measure(row, frame, mesh, renderer, pyrender, matcher, size, device):
    pose = np.asarray(row["T_cam_obj"]).reshape(4, 4)
    K = frame["K"]
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    color, depth = _render_template(mesh, pose, size, fx, fy, cx, cy, renderer, pyrender)
    depth = torch.as_tensor(depth, device=device)
    rendered = torch.as_tensor(color, device=device).float() / 255
    observed = frame["rgb"] * frame["mask"][..., None]
    grey = observed.new_tensor([0.299, 0.587, 0.114])
    match = matcher(
        {"image0": ((rendered @ grey) * (depth > 0))[None, None], "image1": (observed @ grey)[None, None]}
    )
    p, q, c = match["keypoints0"], match["keypoints1"], match["confidence"]
    z0, z1 = _sample(depth, p), _sample(frame["depth"], q)
    keep = (c >= 0.2) & (z0 > 0) & (z1 > 0) & (_sample(frame["mask"], q) > 0.5)
    count = int(keep.sum())
    if count < 12:
        return dict(
            loftr_matches=count, loftr_inlier_ratio=0.0, loftr_residual_median=1.0, loftr_score=-1000.0
        )
    # Fit in camera coordinates. The resulting transform maps the rendered view
    # to the observation, so the consensus residual is independent of object gauge.
    src = _backproject(p[keep], z0[keep], K)
    dst = _backproject(q[keep], z1[keep], K)
    rotation, offset, residual = _weighted_se3(src, dst, c[keep], 4, 0.01)
    inliers = residual <= 0.015
    ratio, median = float(inliers.float().mean()), float(residual.median())
    angle = _rot_deg(rotation, torch.eye(3, device=device))
    translation = torch.as_tensor(pose[:3, 3], dtype=offset.dtype, device=device)
    delta = torch.linalg.norm(rotation @ translation + offset - translation)
    likelihood = (
        math.log1p(int(inliers.sum()))
        + 2 * ratio
        - median / 0.015
        - 0.25 * angle / 15
        + 0.05 * row["score"]
    )
    return dict(
        loftr_matches=count,
        loftr_inliers=int(inliers.sum()),
        loftr_inlier_ratio=ratio,
        loftr_residual_median=median,
        loftr_update_rot_deg=angle,
        loftr_update_trans_m=float(delta),
        loftr_score=likelihood,
    )


def run(scene, candidates, output, device, size=480):
    pyrender, trimesh = _load_pyrender()
    mesh = trimesh.load(scene / "mesh.ply", force="mesh", process=False)
    K = np.loadtxt(scene / "cam_K.txt")
    matcher = load_loftr(device)
    renderer = pyrender.OffscreenRenderer(size, size)
    rows = list(read_jsonl(candidates))
    fid = None
    try:
        for row in rows:
            if row["frame_id"] != fid:
                fid = row["frame_id"]
                crop = _load_frame(scene, fid, K, size, 1.5, 1000.0)
                if crop is None:
                    raise ValueError(f"Missing observations at frame {fid}")
                frame = {key: torch.as_tensor(arr, device=device) for key, arr in crop.items()}
            row.update(measure(row, frame, mesh, renderer, pyrender, matcher, size, device))
    finally:
        renderer.delete()
    write_jsonl(output, rows)
    print(f"{sum(row['loftr_matches'] >= 12 for row in rows)}/{len(rows)} candidates with dense consensus")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    run(args.scene, args.candidates, args.output, torch.device(args.device))

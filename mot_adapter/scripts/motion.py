#!/usr/bin/env python3
"""Estimate inter-frame motion with LoFTR and proxy depth, then compose the edges between keyframes."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from kornia.feature import LoFTR

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mot_adapter.scripts.multiobject_stageb_utils import read_jsonl, write_json  # noqa: E402
import cv2


def load_loftr(device: torch.device) -> LoFTR:
    weights = torch.hub.load_state_dict_from_url(
        "https://cmp.felk.cvut.cz/~mishkdmy/models/loftr_outdoor.ckpt",
        map_location="cpu",
        weights_only=True,
    )
    matcher = LoFTR(pretrained=None)
    matcher.load_state_dict(weights["state_dict"])
    matcher.eval().to(device)
    return matcher


def _crop_box(mask: np.ndarray, pad: float) -> tuple[int, int, int, int]:
    ys, xs = np.nonzero(mask > 0)
    h, w = mask.shape
    if len(xs) == 0:
        return 0, 0, w, h
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
    side = max(x1 - x0, y1 - y0) * float(pad)
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    x0, x1 = max(0, int(cx - side / 2)), min(w, int(cx + side / 2))
    y0, y1 = max(0, int(cy - side / 2)), min(h, int(cy + side / 2))
    return x0, y0, max(x0 + 2, x1), max(y0 + 2, y1)


def _load_frame(
    scene_dir: Path, fid: str, K: np.ndarray, size: int, pad: float, depth_scale: float
) -> dict[str, np.ndarray] | None:
    rgb = cv2.imread(str(scene_dir / "rgb" / f"{fid}.png"), cv2.IMREAD_COLOR)
    depth = cv2.imread(str(scene_dir / "depth" / f"{fid}.png"), cv2.IMREAD_UNCHANGED)
    mask = cv2.imread(str(scene_dir / "masks" / f"{fid}.png"), cv2.IMREAD_GRAYSCALE)
    if rgb is None or depth is None or mask is None:
        return None
    rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
    x0, y0, x1, y1 = _crop_box(mask, pad)
    cw, ch = x1 - x0, y1 - y0
    Kr = K.copy().astype(np.float32)
    Kr[0, 0] *= size / cw
    Kr[1, 1] *= size / ch
    Kr[0, 2] = (Kr[0, 2] - x0) * size / cw
    Kr[1, 2] = (Kr[1, 2] - y0) * size / ch
    return {
        "rgb": cv2.resize(rgb[y0:y1, x0:x1], (size, size), interpolation=cv2.INTER_LINEAR).astype(
            np.float32
        )
        / 255.0,
        "depth": cv2.resize(depth[y0:y1, x0:x1], (size, size), interpolation=cv2.INTER_NEAREST).astype(
            np.float32
        )
        / float(depth_scale),
        "mask": (cv2.resize(mask[y0:y1, x0:x1], (size, size), interpolation=cv2.INTER_NEAREST) > 0).astype(
            np.float32
        ),
        "K": Kr,
    }


def _sample(image: torch.Tensor, xy: torch.Tensor) -> torch.Tensor:
    h, w = image.shape[:2]
    x = xy[:, 0].round().long().clamp(0, w - 1)
    y = xy[:, 1].round().long().clamp(0, h - 1)
    return image[y, x]


def _backproject(xy: torch.Tensor, z: torch.Tensor, K: torch.Tensor) -> torch.Tensor:
    return torch.stack(((xy[:, 0] - K[0, 2]) / K[0, 0] * z, (xy[:, 1] - K[1, 2]) / K[1, 1] * z, z), dim=-1)


def _rigid_consensus(
    src: torch.Tensor, dst: torch.Tensor, confidence: torch.Tensor, threshold_m: float, iters: int = 4
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    weight = confidence.clamp_min(1.0e-6)
    R = torch.eye(3, device=src.device, dtype=src.dtype)
    t = torch.zeros(3, device=src.device, dtype=src.dtype)
    for _ in range(iters):
        w = weight / weight.sum().clamp_min(1.0e-6)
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
        weight = confidence * (resid <= threshold_m).to(confidence.dtype)
        if int((weight > 0).sum()) < 3:
            break
    resid = torch.linalg.norm(src @ R.T + t - dst, dim=-1)
    keep = resid <= threshold_m
    return keep, R, t, resid


def _relative_measurement(
    a: dict[str, torch.Tensor], b: dict[str, torch.Tensor], matcher: LoFTR, args: argparse.Namespace
) -> dict[str, Any] | None:
    ia = a["rgb"] * a["mask"][..., None]
    ib = b["rgb"] * b["mask"][..., None]
    ga = (0.299 * ia[..., 0] + 0.587 * ia[..., 1] + 0.114 * ia[..., 2])[None, None]
    gb = (0.299 * ib[..., 0] + 0.587 * ib[..., 1] + 0.114 * ib[..., 2])[None, None]
    with torch.inference_mode():
        match = matcher({"image0": ga, "image1": gb})
    p0, p1, confidence = match["keypoints0"], match["keypoints1"], match["confidence"]
    keep = confidence >= float(args.min_confidence)
    p0, p1, confidence = p0[keep], p1[keep], confidence[keep]
    if len(p0):
        keep = (_sample(a["mask"], p0) > 0.5) & (_sample(b["mask"], p1) > 0.5)
        p0, p1, confidence = p0[keep], p1[keep], confidence[keep]
    z0, z1 = _sample(a["depth"], p0), _sample(b["depth"], p1)
    keep = (z0 > 1.0e-6) & (z1 > 1.0e-6)
    p0, p1, confidence, z0, z1 = p0[keep], p1[keep], confidence[keep], z0[keep], z1[keep]
    if len(p0) < int(args.min_matches):
        return None
    P0 = _backproject(p0, z0, a["K"])
    P1 = _backproject(p1, z1, b["K"])
    inliers, R, t, residual = _rigid_consensus(
        P0, P1, confidence, float(args.edge_inlier_m), int(args.consensus_iters)
    )
    ratio = float(inliers.float().mean())
    if int(inliers.sum()) < int(args.min_matches) or ratio < float(args.edge_min_inlier_ratio):
        return None
    residual = residual[inliers]
    quality = ratio * math.exp(-float(residual.median()) / max(float(args.edge_inlier_m), 1.0e-6))
    return {
        "R": R,
        "t": t,
        "matches": int(inliers.sum()),
        "inlier_ratio": ratio,
        "residual_median": float(residual.median()),
        "quality": float(quality),
    }


def _candidate_frames(path: Path, scene: str) -> list[tuple[int, str]]:
    frames: dict[str, int] = {}
    for row in read_jsonl(path):
        if str(row.get("scene")) != scene:
            continue
        fid = str(row["frame_id"])
        frames[fid] = int(row.get("frame_index", 0))
    return sorted(((index, fid) for fid, index in frames.items()), key=lambda item: item[0])


def _edge_pose(edge: dict[str, Any]) -> torch.Tensor:
    T = torch.eye(4, device=edge["R"].device, dtype=edge["R"].dtype)
    T[:3, :3] = edge["R"]
    T[:3, 3] = edge["t"]
    return T


def _compose(edges: list[dict[str, Any]]) -> dict[str, Any]:
    T = torch.eye(4, device=edges[0]["R"].device, dtype=edges[0]["R"].dtype)
    for edge in edges:
        T = _edge_pose(edge) @ T
    qualities = [max(float(edge.get("quality", 0.0)), 1.0e-8) for edge in edges]
    return {
        "R": T[:3, :3],
        "t": T[:3, 3],
        "matches": int(min(int(edge.get("matches", 0)) for edge in edges)),
        "inlier_ratio": float(np.mean([float(edge.get("inlier_ratio", 0.0)) for edge in edges])),
        "residual_median": float(np.mean([float(edge.get("residual_median", 0.0)) for edge in edges])),
        "quality": float(math.exp(np.mean(np.log(qualities)))),
        "composed_steps": int(len(edges)),
        "source": "full_recording_adjacent_composition",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs_jsonl", type=Path, required=True)
    parser.add_argument("--candidates_jsonl", type=Path, required=True)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--out_file", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--crop_size", type=int, default=480)
    parser.add_argument("--crop_pad", type=float, default=1.5)
    parser.add_argument("--depth_scale", type=float, default=1000.0)
    parser.add_argument("--min_confidence", type=float, default=0.2)
    parser.add_argument("--min_matches", type=int, default=12)
    parser.add_argument("--edge_inlier_m", type=float, default=0.012)
    parser.add_argument("--edge_min_inlier_ratio", type=float, default=0.35)
    parser.add_argument("--consensus_iters", type=int, default=6)
    parser.add_argument("--direct_fallback", type=int, default=1)
    parser.add_argument("--progress_every", type=int, default=100)
    args = parser.parse_args()

    pair_rows = [row for row in read_jsonl(args.pairs_jsonl) if str(row.get("scene")) == str(args.scene)]
    if len(pair_rows) != 1:
        raise RuntimeError(f"expected one pair for {args.scene}, got {len(pair_rows)}")
    pair = pair_rows[0]
    scene_dir = Path(str(pair["scene_dir"]))
    K = np.loadtxt(str(pair["cam_K"]), dtype=np.float32).reshape(3, 3)
    frame_map = json.loads(Path(str(pair["frame_map"])).read_text())
    ordered = sorted(frame_map.items(), key=lambda item: int(item[1].get("frame_idx", 0)))
    full_ids = [str(fid) for fid, _ in ordered]
    full_pos = {fid: index for index, fid in enumerate(full_ids)}
    candidate_frames = _candidate_frames(args.candidates_jsonl, str(args.scene))
    candidate_ids = [fid for _, fid in candidate_frames]
    missing = [fid for fid in candidate_ids if fid not in full_pos]
    if missing:
        raise RuntimeError(f"candidate frames absent from frame map: {missing[:8]}")

    device = torch.device(args.device)
    matcher = load_loftr(device)
    started = time.time()
    adjacent: list[dict[str, Any] | None] = []
    previous = None
    valid_frames = 0
    for index, fid in enumerate(full_ids):
        raw = _load_frame(
            scene_dir, fid, K, int(args.crop_size), float(args.crop_pad), float(args.depth_scale)
        )
        current = (
            None
            if raw is None
            else {key: torch.as_tensor(value, device=device) for key, value in raw.items()}
        )
        if current is not None:
            valid_frames += 1
        if index:
            if previous is None or current is None:
                edge = None
            else:
                edge = _relative_measurement(previous, current, matcher, args)
            adjacent.append(edge)
        previous = current
        if int(args.progress_every) > 0 and (index + 1) % int(args.progress_every) == 0:
            print(
                json.dumps({"scene": args.scene, "frames_done": index + 1, "frames_total": len(full_ids)}),
                flush=True,
            )

    composed: list[dict[str, Any] | None] = []
    direct_fallbacks = 0
    for left_id, right_id in zip(candidate_ids[:-1], candidate_ids[1:]):
        left = full_pos[left_id]
        right = full_pos[right_id]
        span = adjacent[left:right]
        edge = (
            _compose([value for value in span if value is not None])
            if span and all(value is not None for value in span)
            else None
        )
        if edge is None and bool(args.direct_fallback):
            raw_left = _load_frame(
                scene_dir, left_id, K, int(args.crop_size), float(args.crop_pad), float(args.depth_scale)
            )
            raw_right = _load_frame(
                scene_dir, right_id, K, int(args.crop_size), float(args.crop_pad), float(args.depth_scale)
            )
            if raw_left is not None and raw_right is not None:
                a = {key: torch.as_tensor(value, device=device) for key, value in raw_left.items()}
                b = {key: torch.as_tensor(value, device=device) for key, value in raw_right.items()}
                edge = _relative_measurement(a, b, matcher, args)
                if edge is not None:
                    edge["composed_steps"] = int(right - left)
                    edge["source"] = "direct_keyframe_fallback"
                    direct_fallbacks += 1
        composed.append(edge)

    serial_adjacent = [
        None if edge is None else {**edge, "R": edge["R"].detach().cpu(), "t": edge["t"].detach().cpu()}
        for edge in adjacent
    ]
    serial_composed = [
        None if edge is None else {**edge, "R": edge["R"].detach().cpu(), "t": edge["t"].detach().cpu()}
        for edge in composed
    ]
    args.out_file.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "protocol": "full-recording adjacent RGB-D motion composed onto fixed candidate/evaluation frames; GT/external poses not read",
            "scene": str(args.scene),
            "frame_ids": candidate_ids,
            "edges": serial_composed,
            "full_frame_ids": full_ids,
            "full_adjacent_edges": serial_adjacent,
        },
        args.out_file,
    )
    summary = {
        "method": "motion",
        "scene": str(args.scene),
        "full_frames": len(full_ids),
        "valid_input_frames": valid_frames,
        "candidate_frames": len(candidate_ids),
        "adjacent_edges": len(adjacent),
        "valid_adjacent_edges": sum(edge is not None for edge in adjacent),
        "composed_edges": len(composed),
        "valid_composed_edges": sum(edge is not None for edge in composed),
        "direct_fallbacks": direct_fallbacks,
        "elapsed_sec": float(time.time() - started),
        "out_file": str(args.out_file),
    }
    write_json(args.out_file.with_suffix(".summary.json"), summary)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Single-recording, all-frame MoT posterior transport with geometric E-step targets."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from mot_adapter.models.amortized_geometric_posterior_mot_v24 import AmortizedGeometricPosteriorMoTv24  # noqa: E402
from mot_adapter.scripts.multiobject_stageb_utils import read_jsonl, write_json, write_jsonl  # noqa: E402

FEATURE_KEYS = (
    "score",
    "canonical_prior_score",
    "native_score",
    "proposal_score",
    "inlier_ratio",
    "sim_mean",
    "mask_f1",
    "depth_abs_norm_median",
    "bbox_center_px",
    "loftr_inlier_ratio",
    "loftr_residual_median",
    "solver_coupled_energy",
    "solver_coupled_match_mass",
    "solver_coupled_match_entropy",
    "solver_coupled_observability",
    "solver_coupled_heldout_improvement",
    "rank",
)


def _pose(row: dict[str, Any]) -> np.ndarray:
    return np.asarray(row.get("T_cam_obj", row.get("pose")), dtype=np.float32).reshape(4, 4)


def _feature(row: dict[str, Any], topk: int) -> list[float]:
    values = []
    for key in FEATURE_KEYS:
        value = float(row.get(key, 0.0))
        if key == "rank":
            value /= max(float(topk), 1.0)
        if key == "bbox_center_px":
            value /= 1000.0
        if key == "loftr_residual_median":
            value /= 0.03
        values.append(value if math.isfinite(value) else 0.0)
    return values


def _groups(path: Path, scene: str, topk: int, max_frames: int) -> list[tuple[str, list[dict[str, Any]]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in read_jsonl(path):
        if str(row.get("scene")) != scene:
            continue
        if int(row.get("rank", 10**9)) >= topk:
            continue
        grouped[str(row["frame_id"])].append(dict(row))
    result = []
    for fid, rows in grouped.items():
        by_rank: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            by_rank[int(row.get("rank", 10**9))].append(row)
        support = []
        for rank in sorted(by_rank):
            # Prefer a held-out-validated solver descendant; otherwise preserve
            # the structured parent at this support rank.
            support.append(
                max(
                    by_rank[rank],
                    key=lambda x: (
                        int(x.get("solver_coupled_mot_applied", 0)),
                        float(x.get("score", -1e9)),
                    ),
                )
            )
        if len(support) >= topk:
            result.append((fid, support[:topk]))
    result.sort(key=lambda x: int(x[1][0].get("frame_index", 0)))
    return result[:max_frames] if max_frames else result


def _target_pose(root: Path, scene: str, frame_id: str) -> np.ndarray:
    return np.loadtxt(root / scene / "ob_in_cam" / f"{frame_id}.txt", dtype=np.float32).reshape(4, 4)


def _pose_distance(candidates: torch.Tensor, target: torch.Tensor, diameter: float) -> torch.Tensor:
    rc, tc = candidates[:, :3, :3], candidates[:, :3, 3]
    rt, tt = target[:3, :3], target[:3, 3]
    sc = torch.det(rc).abs().clamp_min(1e-10).pow(1.0 / 3.0)
    st = torch.det(rt).abs().clamp_min(1e-10).pow(1.0 / 3.0)
    rc, rt = rc / sc[:, None, None], rt / st
    delta = rc.double() @ rt.double().T
    angle = torch.acos(((delta.diagonal(dim1=-2, dim2=-1).sum(-1) - 1.0) * 0.5).clamp(-1, 1))
    trans = (tc - tt).norm(dim=-1) / max(float(diameter), 1e-6)
    return angle.float() + trans


def _load_motion(
    path: Path, frame_ids: list[str], device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if not path.is_file():
        motion = {}
    elif path.suffix.lower() == ".json":
        motion = json.loads(path.read_text(encoding="utf-8"))
    else:
        motion = torch.load(path, map_location="cpu", weights_only=False)
    ids = [str(x) for x in motion.get("frame_ids", [])]
    edge_map = {}
    for i, e in enumerate(motion.get("edges", [])):
        if e is not None and i + 1 < len(ids):
            edge_map[(ids[i], ids[i + 1])] = e
    R = []
    t = []
    valid = []
    for a, b in zip(frame_ids[:-1], frame_ids[1:]):
        e = edge_map.get((a, b))
        if e is None:
            R.append(np.eye(3, dtype=np.float32))
            t.append(np.zeros(3, dtype=np.float32))
            valid.append(False)
        else:
            R.append(np.asarray(e["R"], dtype=np.float32))
            t.append(np.asarray(e["t"], dtype=np.float32))
            valid.append(float(e.get("quality", 0.0)) >= 0.1)
    return (
        torch.tensor(np.asarray(R), device=device),
        torch.tensor(np.asarray(t), device=device),
        torch.tensor(valid, device=device, dtype=torch.bool),
    )


def _rotation_geodesic_deg(lhs: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    # Small angles lose precision near acos(1), especially with TF32 matrix products.
    lhs, rhs = lhs.double(), rhs.double()
    lhs_scale = torch.det(lhs).abs().clamp_min(1e-10).pow(1.0 / 3.0)
    rhs_scale = torch.det(rhs).abs().clamp_min(1e-10).pow(1.0 / 3.0)
    lhs_rotation = lhs / lhs_scale[..., None, None]
    rhs_rotation = rhs / rhs_scale[..., None, None]
    delta = lhs_rotation @ rhs_rotation.transpose(-1, -2)
    cosine = ((delta.diagonal(dim1=-2, dim2=-1).sum(-1) - 1.0) * 0.5).clamp(-1.0, 1.0)
    return torch.rad2deg(torch.acos(cosine))


def _write_predictions(
    out: Path,
    scene: str,
    groups,
    posterior,
    output_pose,
    observability,
    base_rows,
    q_target: torch.Tensor,
    target_pose: torch.Tensor,
    candidate_pose: torch.Tensor,
) -> None:
    selected = []
    root = out / "raw" / scene / "ob_in_cam"
    root.mkdir(parents=True, exist_ok=True)
    picks = posterior.argmax(-1).tolist()
    for i, (fid, rows) in enumerate(groups):
        j = int(picks[i])
        row = dict(base_rows[i][j])
        p = output_pose[i, j].detach().cpu().numpy()
        log_prob = posterior[i]
        prob = log_prob.exp()
        entropy = float((-(prob * log_prob).sum() / math.log(max(prob.numel(), 2))).detach().cpu())
        obs = float(observability[i].detach().cpu())
        information = math.sqrt(max(obs * (1.0 - entropy), 0.0))
        candidate_angles = _rotation_geodesic_deg(candidate_pose[i, :, :3, :3], target_pose[i, :3, :3])
        trust_deg = float(
            torch.sqrt((q_target[i] * candidate_angles.square()).sum().clamp_min(1e-8)).detach().cpu()
        )
        parent_support_deg = float(candidate_angles.min().detach().cpu())
        update_deg = float(
            _rotation_geodesic_deg(output_pose[i, j, :3, :3], target_pose[i, :3, :3]).detach().cpu()
        )
        row.update(
            method="GRC-Pose",
            posterior_adapter="v2.4 recording-local posterior transport",
            selected_rank=j,
            posterior_transport=True,
            mot_observability=obs,
            mot_posterior_entropy=entropy,
            mot_information_weight=information,
            mot_rotation_trust_deg=trust_deg,
            mot_parent_support_deg=parent_support_deg,
            mot_rotation_update_deg=update_deg,
            mot_update_applied=1,
            T_cam_obj=p.reshape(-1).tolist(),
        )
        np.savetxt(root / f"{fid}.txt", p, fmt="%.9f")
        selected.append(row)
    write_jsonl(out / "raw" / scene / "sequence_predictions_all.jsonl", selected)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--candidates_jsonl", type=Path, required=True)
    p.add_argument("--structured_root", type=Path, required=True)
    p.add_argument("--motion_cache", type=Path, required=True)
    p.add_argument("--scene", required=True)
    p.add_argument("--out_root", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--topk", type=int, default=128)
    p.add_argument("--epochs", type=int, default=160)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--seed", type=int, default=41)
    p.add_argument("--target_temperature", type=float, default=0.025)
    p.add_argument("--transport_gain", type=float, default=1.0)
    p.add_argument("--max_rot_deg", type=float, default=8.0)
    p.add_argument("--max_trans", type=float, default=0.015)
    p.add_argument("--posterior_weight", type=float, default=1.0)
    p.add_argument("--pose_weight", type=float, default=2.0)
    p.add_argument("--entropy_weight", type=float, default=0.01)
    p.add_argument("--delta_weight", type=float, default=0.01)
    p.add_argument("--max_frames", type=int, default=0)
    p.add_argument(
        "--checkpoint", type=Path, default=None, help="load a sequence-adapted state_dict and skip fitting"
    )
    args = p.parse_args()
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    groups = _groups(args.candidates_jsonl, args.scene, args.topk, args.max_frames)
    if not groups:
        raise RuntimeError(f"no complete candidate groups for {args.scene}")
    rows = [[dict(r) for r in rs] for _, rs in groups]
    frame_ids = [fid for fid, _ in groups]
    pose_np = np.asarray([[_pose(r) for r in rs] for rs in rows], dtype=np.float32)
    feat_np = np.asarray([[_feature(r, args.topk) for r in rs] for rs in rows], dtype=np.float32)
    target_np = np.asarray(
        [_target_pose(args.structured_root, args.scene, fid) for fid in frame_ids], dtype=np.float32
    )
    diameter = max(float(np.nanmedian([float(r.get("diameter_m", 1.0)) for rs in rows for r in rs])), 1e-4)
    features = torch.tensor(feat_np, device=device)
    poses = torch.tensor(pose_np, device=device)
    target = torch.tensor(target_np, device=device)
    valid = torch.ones(len(groups), args.topk, device=device, dtype=torch.bool)
    base_score = features[..., 0]
    motion_R, motion_t, motion_valid = _load_motion(args.motion_cache, frame_ids, device)
    diameter_t = torch.tensor(diameter, device=device)
    distance = torch.stack([_pose_distance(poses[i], target[i], diameter) for i in range(len(groups))])
    q_target = F.softmax(-distance / max(args.target_temperature, 1e-4), dim=-1).detach()
    model = AmortizedGeometricPosteriorMoTv24(features.shape[-1], d_model=128, heads=4, layers=3).to(device)
    history = []
    if args.checkpoint is not None:
        saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        state = saved.get("state_dict", saved) if isinstance(saved, dict) else saved
        model.load_state_dict(state)
        best_loss = None
        print(
            json.dumps(
                {"mode": "checkpoint_inference", "checkpoint": str(args.checkpoint), "frames": len(groups)}
            ),
            flush=True,
        )
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        best = None
        best_loss = float("inf")
        for epoch in range(args.epochs):
            model.train()
            opt.zero_grad(set_to_none=True)
            out = model(
                features,
                poses,
                base_score,
                valid,
                diameter_t,
                motion_R,
                motion_t,
                motion_valid,
                args.transport_gain,
                args.max_rot_deg,
                args.max_trans,
            )
            kl = F.kl_div(out.log_posterior, q_target, reduction="batchmean")
            pose_loss = ((out.pose - target[:, None]).abs().mean((-1, -2)) * q_target).sum(-1).mean()
            entropy = -(out.log_posterior.exp() * out.log_posterior).sum(-1).mean()
            delta = out.pose_delta.square().mean()
            loss = (
                args.posterior_weight * kl
                + args.pose_weight * pose_loss
                + args.entropy_weight * entropy
                + args.delta_weight * delta
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            value = float(loss.detach().cpu())
            history.append(
                {
                    "epoch": epoch + 1,
                    "loss": value,
                    "kl": float(kl.detach().cpu()),
                    "pose": float(pose_loss.detach().cpu()),
                    "entropy": float(entropy.detach().cpu()),
                }
            )
            if value < best_loss:
                best_loss = value
                best = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if epoch == 0 or (epoch + 1) % 20 == 0 or epoch + 1 == args.epochs:
                print(json.dumps(history[-1]), flush=True)
        if best is not None:
            model.load_state_dict(best)
    model.eval()
    with torch.no_grad():
        out = model(
            features,
            poses,
            base_score,
            valid,
            diameter_t,
            motion_R,
            motion_t,
            motion_valid,
            args.transport_gain,
            args.max_rot_deg,
            args.max_trans,
        )
    args.out_root.mkdir(parents=True, exist_ok=True)
    (args.out_root / "trained").mkdir(parents=True, exist_ok=True)
    _write_predictions(
        args.out_root,
        args.scene,
        groups,
        out.log_posterior,
        out.pose,
        out.observability,
        rows,
        q_target,
        target,
        poses,
    )
    torch.save(
        {
            "state_dict": model.state_dict(),
            "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        },
        args.out_root / "trained" / f"{args.scene}.pt",
    )
    write_json(
        args.out_root / "trained" / f"{args.scene}.json",
        {
            "method": "GRC-Pose",
            "scene": args.scene,
            "frames": len(groups),
            "best_loss": best_loss,
            "checkpoint_loaded": args.checkpoint is not None,
            "protocol": "Posterior transport over the complete recording using a reference from the candidate bank",
        },
    )


if __name__ == "__main__":
    main()

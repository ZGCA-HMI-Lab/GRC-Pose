#!/usr/bin/env python3
"""Train a recording-local solver-coupled correspondence MoT.

Training uses only object/scene descriptors, metric scene points, masks encoded
in the candidate measurements, and the existing structured reconstruction
score. Ground-truth poses and external tracker predictions are not accepted.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import cv2
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mot_adapter.models.solver_coupled_correspondence_mot_v2 import (  # noqa: E402
    SolverCoupledCorrespondenceMoT,
)
from mot_adapter.scripts.multiobject_stageb_utils import read_jsonl, write_json, write_jsonl  # noqa: E402


CANDIDATE_FEATURES = (
    "raster_overlap",
    "raster_silhouette",
    "raster_depth",
    "raster_plane",
    "raster_rgb",
    "canonical_prior_score",
    "canonical_prior_similarity",
    "canonical_prior_coverage",
    "canonical_prior_geometry",
    "canonical_global_view_similarity",
    "mask_f1",
    "depth_abs_norm_median",
    "bbox_center_px",
    "inlier_ratio",
    "sim_mean",
    "sim_top",
    "proposal_score",
    "solver_update_rot_deg",
    "solver_update_trans_m",
    "texture_l1_median",
    "proj_valid_frac",
)


def _robust_z(array: np.ndarray) -> np.ndarray:
    array = np.asarray(array, dtype=np.float64)
    result = np.zeros_like(array, dtype=np.float64)
    for column in range(array.shape[1]):
        values = array[:, column]
        finite = np.isfinite(values)
        if not finite.any():
            continue
        median = float(np.median(values[finite]))
        mad = float(np.median(np.abs(values[finite] - median)))
        scale = max(1.4826 * mad, 1.0e-5)
        clean = np.where(finite, values, median)
        result[:, column] = np.clip((clean - median) / scale, -8.0, 8.0)
    return result.astype(np.float32)


def _pnp_descendant(
    object_xyz,
    scene_uv,
    assignment,
    confidence,
    valid,
    camera,
    parent,
    max_rotation_deg,
    max_translation_m,
    reprojection_px=6.0,
):
    """Solve image correspondences without forcing them to match proxy depth."""
    selected = np.flatnonzero(valid & np.isfinite(object_xyz).all(-1) & np.isfinite(confidence))
    selected = selected[np.argsort(-confidence[selected], kind="stable")]
    if len(selected) < 6:
        return None
    # One strongest object token per observed image token avoids duplicate votes.
    _, first = np.unique(assignment[selected], return_index=True)
    selected = selected[np.sort(first)]
    uv = np.asarray(scene_uv[assignment[selected]], dtype=np.float64)
    finite = np.isfinite(uv).all(-1)
    selected, uv = selected[finite], uv[finite]
    if len(selected) < 6:
        return None
    scale = float(np.cbrt(np.linalg.det(parent[:3, :3])))
    if not np.isfinite(scale) or scale <= 0:
        return None
    xyz = np.ascontiguousarray(object_xyz[selected] * scale, dtype=np.float64)
    uv = np.ascontiguousarray(uv)
    camera = np.ascontiguousarray(camera, dtype=np.float64)
    try:
        ok, rvec, tvec, inliers = cv2.solvePnPRansac(
            xyz,
            uv,
            camera,
            None,
            iterationsCount=100,
            reprojectionError=float(reprojection_px),
            confidence=0.99,
            flags=cv2.SOLVEPNP_EPNP,
        )
        if not ok or inliers is None or len(inliers) < 6:
            return None
        inliers = inliers.reshape(-1)
        rvec, tvec = cv2.solvePnPRefineLM(xyz[inliers], uv[inliers], camera, None, rvec, tvec)
        rotation = cv2.Rodrigues(rvec)[0]
    except cv2.error:
        return None
    translation = tvec.reshape(3)
    parent_rotation = parent[:3, :3] / scale
    angle = float(
        np.degrees(np.arccos(np.clip((np.trace(rotation @ parent_rotation.T) - 1) * 0.5, -1.0, 1.0)))
    )
    displacement = float(np.linalg.norm(translation - parent[:3, 3]))
    if not np.isfinite(rotation).all() or not np.isfinite(translation).all():
        return None
    if angle > max_rotation_deg or displacement > max_translation_m:
        return None
    before_xyz = xyz @ parent_rotation.T + parent[:3, 3]
    after_xyz = xyz @ rotation.T + translation
    if np.mean(after_xyz[:, 2] > 0) < 0.95:
        return None

    def residual(points):
        pixels = points @ camera.T
        return np.linalg.norm(pixels[:, :2] / np.maximum(pixels[:, 2:], 1.0e-8) - uv, axis=-1)

    before, after = float(np.median(residual(before_xyz))), float(np.median(residual(after_xyz)))
    if after > before:
        return None
    pose = np.eye(4, dtype=np.float64)
    pose[:3, :3], pose[:3, 3] = scale * rotation, translation
    return dict(
        pose=pose,
        rotation_deg=angle,
        translation_m=displacement,
        inliers=len(inliers),
        correspondences=len(selected),
        reprojection_before_px=before,
        reprojection_after_px=after,
    )


def _load_candidate_groups(
    path: Path, scene: str, support_topk: int
) -> list[tuple[str, list[dict[str, Any]]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in read_jsonl(path):
        if str(row.get("scene")) != str(scene) or int(row.get("rank", 999999)) >= int(support_topk):
            continue
        grouped[str(row["frame_id"])].append(dict(row))
    result = []
    for frame_id, rows in grouped.items():
        rows.sort(key=lambda row: int(row.get("rank", 999999)))
        result.append((frame_id, rows))
    result.sort(key=lambda item: int(item[1][0].get("frame_index", 0)))
    return result


def _frame_tensor(
    store: dict[str, Any],
    frame: dict[str, Any],
    rows: list[dict[str, Any]],
    model_topk: int,
    device: torch.device,
    object_token_topk: int = 0,
    scene_token_topk: int = 0,
    use_pose_conditioned_template: bool = True,
) -> dict[str, Any]:
    selected = rows[: int(model_topk)]
    template_index = torch.as_tensor(
        [int(row.get("template_index", 0)) for row in selected], dtype=torch.long
    ).clamp(0, int(store["template_descriptor"].shape[0]) - 1)
    if not use_pose_conditioned_template:
        template_index[:] = template_index[0]
    object_descriptor = store["template_descriptor"][template_index].to(device=device, dtype=torch.float32)
    object_xyz = store["template_object_xyz"][template_index].to(device=device, dtype=torch.float32)
    object_valid = store["template_valid"][template_index].to(device=device, dtype=torch.bool)
    object_capacity = int(object_descriptor.shape[1])
    if int(object_token_topk) > 0:
        keep = min(int(object_token_topk), object_capacity)
        object_index = torch.linspace(0, object_capacity - 1, keep, device=device).round().long()
        object_descriptor = object_descriptor[:, object_index]
        object_xyz = object_xyz[:, object_index]
        object_valid = object_valid[:, object_index]
    scene_descriptor = frame["descriptor"].to(device=device, dtype=torch.float32)
    scene_xyz = frame["scene_xyz"].to(device=device, dtype=torch.float32)
    scene_uv = frame["uv"].to(device=device, dtype=torch.float32)
    scene_valid = frame["valid_depth"].to(device=device, dtype=torch.bool)
    scene_capacity = int(scene_descriptor.shape[0])
    if int(scene_token_topk) > 0:
        keep = min(int(scene_token_topk), scene_capacity)
        scene_index = torch.linspace(0, scene_capacity - 1, keep, device=device).round().long()
        scene_descriptor = scene_descriptor[scene_index]
        scene_xyz = scene_xyz[scene_index]
        scene_uv = scene_uv[scene_index]
        scene_valid = scene_valid[scene_index]
    scene_valid = scene_valid & torch.isfinite(scene_xyz).all(-1)
    pose = torch.as_tensor(
        np.stack([np.asarray(row["T_cam_obj"], dtype=np.float32).reshape(4, 4) for row in selected]),
        device=device,
        dtype=torch.float32,
    )
    candidate_valid = torch.isfinite(pose).all(dim=(-2, -1))
    pose = torch.nan_to_num(pose)
    raw_feature = np.asarray(
        [[float(row.get(key, 0.0)) for key in CANDIDATE_FEATURES] for row in selected], dtype=np.float32
    )
    candidate_feature = torch.from_numpy(_robust_z(raw_feature)).to(device)
    base_raw = np.asarray([float(row.get("score", 0.0)) for row in selected], dtype=np.float32)[:, None]
    base_score = torch.from_numpy(_robust_z(base_raw)[:, 0]).to(device)
    diameter = torch.tensor(float(selected[0].get("diameter_m", 1.0)), device=device, dtype=torch.float32)
    camera_matrix = store["cam_K"].to(device=device, dtype=torch.float32)
    return {
        "object_descriptor": object_descriptor[None],
        "object_xyz": object_xyz[None],
        "object_valid": object_valid[None],
        "scene_descriptor": scene_descriptor[None],
        "scene_xyz": scene_xyz[None],
        "scene_uv": scene_uv[None],
        "scene_valid": scene_valid[None],
        "camera_matrix": camera_matrix[None],
        "candidate_pose": pose[None],
        "candidate_feature": candidate_feature[None],
        "base_score": base_score[None],
        "diameter": diameter[None],
        "candidate_valid": candidate_valid[None],
        "rows": selected,
    }


def _correspondence_reprojection_residual(
    correspondence: torch.Tensor, batch: dict[str, Any]
) -> torch.Tensor:
    pose = batch["candidate_pose"]
    transformed = torch.einsum("bkij,bknj->bkni", pose[..., :3, :3], batch["object_xyz"])
    transformed = transformed + pose[..., :3, 3][..., None, :]
    projected = torch.einsum("bij,bknj->bkni", batch["camera_matrix"], transformed)
    projected_uv = projected[..., :2] / projected[..., 2:].clamp_min(1.0e-5)
    valid = batch["object_valid"][..., None] & batch["scene_valid"][:, None, None, :]
    valid = valid & batch["candidate_valid"][:, :, None, None]
    valid = valid & transformed[..., 2, None].gt(1.0e-5)
    valid = valid & torch.isfinite(projected_uv).all(-1)[..., None]
    valid = valid & torch.isfinite(batch["scene_uv"]).all(-1)[:, None, None, :]
    delta = torch.nan_to_num(projected_uv[..., None, :] - batch["scene_uv"][:, None, None, :, :])
    # Integrate the robust pairwise cost, not the error of the assignment
    # barycenter: two distant matches must not cancel in image space.
    absolute = delta.abs()
    cost = torch.where(absolute < 8.0, 0.5 * delta.square() / 8.0, absolute - 4.0).sum(-1) / 64.0
    weight = correspondence * valid.to(correspondence.dtype)
    mass = weight.sum(-1, keepdim=True)
    assignment = weight / mass.clamp_min(1.0e-8)
    supported = valid.any(-1) & mass.detach().squeeze(-1).gt(1.0e-8)
    expected = (assignment * cost).sum(-1)
    # Uniform supported-object weights prevent a confidence head from hiding
    # difficult correspondences merely by decreasing their matchability.
    return (expected * supported).sum(-1) / supported.sum(-1).clamp_min(1)


def _correspondence_reprojection_loss(
    correspondence: torch.Tensor, batch: dict[str, Any], probability: torch.Tensor
) -> torch.Tensor:
    residual = _correspondence_reprojection_residual(correspondence, batch)
    return (probability.detach() * residual).sum(-1).mean()


def _correspondence_descriptor_loss(correspondence, batch, probability):
    with torch.no_grad():
        obj = F.normalize(batch["object_descriptor"].float(), dim=-1)
        scene = F.normalize(batch["scene_descriptor"].float(), dim=-1)
        distance = 1.0 - torch.einsum("bknd,bmd->bknm", obj, scene).clamp(-1.0, 1.0)
    valid = batch["object_valid"][..., None] & batch["scene_valid"][:, None, None, :]
    valid = valid & batch["candidate_valid"][:, :, None, None]
    weight = correspondence * valid.to(correspondence.dtype)
    mass = weight.sum(-1, keepdim=True)
    assignment = weight / mass.clamp_min(1.0e-8)
    supported = valid.any(-1) & mass.detach().squeeze(-1).gt(1.0e-8)
    expected = (assignment * distance).sum(-1)
    residual = (expected * supported).sum(-1) / supported.sum(-1).clamp_min(1)
    return (probability.detach() * residual).sum(-1).mean()


def _chart_assignment_loss(matched, permuted, probability, valid, margin):
    weight = probability.detach() * valid.to(matched.dtype)
    penalty = F.relu(float(margin) + matched - permuted)
    return (penalty * weight).sum() / weight.sum().clamp_min(1.0e-6)


def _loss(
    output: Any,
    batch: dict[str, Any],
    args: argparse.Namespace,
    model: SolverCoupledCorrespondenceMoT | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    temperature = max(float(args.posterior_temperature), 1.0e-4)
    candidate_valid = batch["candidate_valid"]
    base_score = batch["base_score"].masked_fill(~candidate_valid, -1.0e4)
    base_log = torch.log_softmax(base_score / temperature, dim=-1)
    base_probability = base_log.exp().detach()
    solver = output.solver_energy.detach()
    solver_median = solver.median(dim=-1, keepdim=True).values
    solver_scale = (solver - solver_median).abs().median(dim=-1, keepdim=True).values.clamp_min(1.0e-4)
    solver_z = ((solver - solver_median) / (1.4826 * solver_scale)).clamp(-8.0, 8.0)
    target_logit = base_score - float(args.target_solver_weight) * solver_z
    target_probability = torch.softmax(target_logit / temperature, dim=-1).detach()
    target_probability = (1.0 - float(args.target_solver_mix)) * base_probability + float(
        args.target_solver_mix
    ) * target_probability
    log_probability = torch.log_softmax(output.emission / temperature, dim=-1)
    measurement_kl = F.kl_div(log_probability, target_probability, reduction="batchmean")
    anchor_kl = F.kl_div(log_probability, base_probability, reduction="batchmean")
    probability = log_probability.exp()
    reconstruction = (probability * output.solver_energy.detach()).sum(-1).mean()
    correspondence_reconstruction = (base_probability * output.soft_correspondence_residual).sum(-1).mean()
    correspondence_reprojection = output.emission.new_zeros(())
    if float(getattr(args, "correspondence_reprojection_weight", 0.0)) > 0.0:
        correspondence_reprojection = _correspondence_reprojection_loss(
            output.correspondence, batch, base_probability
        )
    correspondence_descriptor = output.emission.new_zeros(())
    if float(getattr(args, "correspondence_descriptor_weight", 0.0)) > 0.0:
        correspondence_descriptor = _correspondence_descriptor_loss(
            output.correspondence, batch, base_probability
        )
    invalid = (probability * (~output.candidate_valid).to(probability.dtype)).sum(-1).mean()
    delta = output.bounded_delta.square().mean()
    chart_assignment = output.emission.new_zeros(())
    if (
        model is not None
        and float(getattr(args, "chart_assignment_weight", 0.0)) > 0.0
        and model.use_pose_chart_tokens
    ):
        # A chart is useful only if it selects evidence for its own candidate
        # more reliably than a chart attached to another candidate.  This
        # within-frame negative requires neither a pose label nor a teacher:
        # geometry is held fixed and only chart-to-query assignment is broken.
        permuted = model(
            object_descriptor=batch["object_descriptor"],
            object_xyz=batch["object_xyz"],
            object_valid=batch["object_valid"],
            scene_descriptor=batch["scene_descriptor"],
            scene_xyz=batch["scene_xyz"],
            scene_uv=batch["scene_uv"],
            scene_valid=batch["scene_valid"],
            camera_matrix=batch["camera_matrix"],
            candidate_pose=batch["candidate_pose"],
            candidate_feature=batch["candidate_feature"],
            base_score=batch["base_score"],
            diameter=batch["diameter"],
            candidate_valid=batch["candidate_valid"],
            pose_chart_override=output.pose_chart.detach().roll(shifts=1, dims=1),
        )
        # The chart contrast is only meaningful for hypotheses with current
        # observational support.  Uniformly contrasting every low-score
        # hypothesis makes mutually inconsistent charts compete equally and
        # can move the matcher away from the high-probability modes.  The
        # detached base posterior supplies a teacher-free confidence weight.
        margin = float(getattr(args, "chart_assignment_margin", 0.0))
        matched_residual = output.soft_correspondence_residual
        permuted_residual = permuted.soft_correspondence_residual
        if getattr(args, "chart_assignment_metric", "reconstruction") == "reprojection":
            matched_residual = _correspondence_reprojection_residual(output.correspondence, batch)
            permuted_residual = _correspondence_reprojection_residual(permuted.correspondence, batch)
        chart_assignment = _chart_assignment_loss(
            matched_residual, permuted_residual, base_probability, batch["candidate_valid"], margin
        )
    total = measurement_kl
    total = total + float(args.anchor_weight) * anchor_kl
    total = total + float(args.reconstruction_weight) * reconstruction
    total = (
        total
        + float(getattr(args, "correspondence_reconstruction_weight", 0.0)) * correspondence_reconstruction
    )
    total = (
        total
        + float(getattr(args, "correspondence_reprojection_weight", 0.0)) * correspondence_reprojection
    )
    total = (
        total + float(getattr(args, "correspondence_descriptor_weight", 0.0)) * correspondence_descriptor
    )
    total = total + float(args.invalid_weight) * invalid
    total = total + float(args.delta_weight) * delta
    total = total + float(getattr(args, "chart_assignment_weight", 0.0)) * chart_assignment
    parts = {
        "loss": float(total.detach().cpu()),
        "measurement_kl": float(measurement_kl.detach().cpu()),
        "anchor_kl": float(anchor_kl.detach().cpu()),
        "reconstruction": float(reconstruction.detach().cpu()),
        "correspondence_reconstruction": float(correspondence_reconstruction.detach().cpu()),
        "correspondence_reprojection": float(correspondence_reprojection.detach().cpu()),
        "correspondence_descriptor": float(correspondence_descriptor.detach().cpu()),
        "invalid": float(invalid.detach().cpu()),
        "delta_rms": float(output.bounded_delta.square().mean().sqrt().detach().cpu()),
        "chart_assignment": float(chart_assignment.detach().cpu()),
    }
    return total, parts


def _run_model(model: SolverCoupledCorrespondenceMoT, batch: dict[str, Any]) -> Any:
    return model(
        object_descriptor=batch["object_descriptor"],
        object_xyz=batch["object_xyz"],
        object_valid=batch["object_valid"],
        scene_descriptor=batch["scene_descriptor"],
        scene_xyz=batch["scene_xyz"],
        scene_uv=batch["scene_uv"],
        scene_valid=batch["scene_valid"],
        camera_matrix=batch["camera_matrix"],
        candidate_pose=batch["candidate_pose"],
        candidate_feature=batch["candidate_feature"],
        base_score=batch["base_score"],
        diameter=batch["diameter"],
        candidate_valid=batch["candidate_valid"],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--candidates_jsonl", type=Path, required=True)
    parser.add_argument("--out_root", type=Path, required=True)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--support_topk", type=int, default=512)
    parser.add_argument("--model_topk", type=int, default=64)
    parser.add_argument(
        "--object_token_topk",
        type=int,
        default=0,
        help="Deterministic effective object-token subsample; 0 keeps the store capacity.",
    )
    parser.add_argument(
        "--scene_token_topk",
        type=int,
        default=0,
        help="Deterministic effective scene-token subsample; 0 keeps every stored scene token.",
    )
    parser.add_argument("--max_frames", type=int, default=0)
    parser.add_argument("--d_model", type=int, default=128)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--hypothesis_layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--correction_amplitude", type=float, default=0.10)
    parser.add_argument("--solve_scale", type=int, default=0)
    parser.add_argument("--scale_min", type=float, default=0.75)
    parser.add_argument("--scale_max", type=float, default=1.25)
    parser.add_argument("--solver_iterations", type=int, default=4)
    parser.add_argument("--descriptor_logit_scale", type=float, default=1.0)
    parser.add_argument("--correspondence_topk", type=int, default=0)
    parser.add_argument("--solver_match_mode", choices=("soft", "hard"), default="soft")
    parser.add_argument("--solver_robust_sigma_d", type=float, default=0.0)
    parser.add_argument("--solver_trim_fraction", type=float, default=1.0)
    parser.add_argument("--solver_max_rotation_step_deg", type=float, default=4.0)
    parser.add_argument("--solver_max_translation_step_m", type=float, default=0.01)
    parser.add_argument("--local_scene_topk", type=int, default=0)
    parser.add_argument("--geometry_uv_sigma", type=float, default=0.0)
    parser.add_argument("--geometry_xyz_sigma", type=float, default=0.0)
    parser.add_argument("--solver_observability_threshold", type=float, default=0.0)
    parser.add_argument("--solver_observability_log_scale", type=float, default=0.75)
    parser.add_argument("--solver_strength_floor", type=float, default=0.0)
    parser.add_argument("--use_pose_chart", type=int, default=1)
    parser.add_argument(
        "--pose_query_max_norm",
        type=float,
        default=0.0,
        help="Smooth norm bound on pose-query modulation; 0 preserves the original model.",
    )
    parser.add_argument("--normalize_descriptor_projection", type=int, choices=(0, 1), default=0)
    parser.add_argument("--position_embedding_max_norm", type=float, default=0.0)
    parser.add_argument(
        "--use_pose_chart_tokens",
        type=int,
        default=-1,
        help="Explicit pose-chart token pathway; -1 follows --use_pose_chart.",
    )
    parser.add_argument("--use_pose_conditioned_template", type=int, default=1)
    parser.add_argument("--use_appearance", type=int, default=1)
    parser.add_argument("--use_geometry", type=int, default=1)
    parser.add_argument("--use_dual_softmax", type=int, default=1)
    parser.add_argument("--use_matchability", type=int, default=1)
    parser.add_argument("--use_assignment_mass", type=int, default=1)
    parser.add_argument("--use_uncertainty_weighting", type=int, default=1)
    parser.add_argument("--use_solver_feedback", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--initial_checkpoint", type=Path)
    parser.add_argument("--lr", type=float, default=1.0e-4)
    parser.add_argument("--weight_decay", type=float, default=1.0e-4)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--posterior_temperature", type=float, default=0.30)
    parser.add_argument("--target_solver_weight", type=float, default=0.15)
    parser.add_argument("--target_solver_mix", type=float, default=0.35)
    parser.add_argument("--anchor_weight", type=float, default=0.75)
    parser.add_argument("--reconstruction_weight", type=float, default=0.20)
    parser.add_argument("--correspondence_reconstruction_weight", type=float, default=0.0)
    parser.add_argument("--correspondence_reprojection_weight", type=float, default=0.0)
    parser.add_argument("--correspondence_descriptor_weight", type=float, default=0.0)
    parser.add_argument("--invalid_weight", type=float, default=0.50)
    parser.add_argument("--delta_weight", type=float, default=0.10)
    parser.add_argument(
        "--chart_assignment_weight",
        type=float,
        default=0.0,
        help="Self-supervised margin weight for matched versus permuted pose-chart correspondence.",
    )
    parser.add_argument(
        "--chart_assignment_margin",
        type=float,
        default=0.01,
        help="Required normalized soft-residual advantage of a matched pose chart.",
    )
    parser.add_argument(
        "--chart_assignment_metric", choices=["reconstruction", "reprojection"], default="reconstruction"
    )
    parser.add_argument("--export_gain", type=float, default=0.25)
    parser.add_argument("--export_solver_descendants", type=int, default=1)
    parser.add_argument("--export_projective_descendants", type=int, default=0)
    parser.add_argument("--solver_descendant_min_information", type=float, default=0.0)
    parser.add_argument("--solver_descendant_max_rot_deg", type=float, default=180.0)
    parser.add_argument("--solver_descendant_max_trans_m", type=float, default=1.0)
    parser.add_argument("--solver_descendant_min_residual_improvement", type=float, default=-1.0e9)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--log_every", type=int, default=5)
    args = parser.parse_args()

    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    cv2.setRNGSeed(int(args.seed))
    device = torch.device(str(args.device))
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats()
    store = torch.load(args.store, map_location="cpu", weights_only=False)
    if str(store.get("scene")) != str(args.scene):
        raise ValueError(f"store scene {store.get('scene')} != {args.scene}")
    frames = {str(frame["frame_id"]): frame for frame in store["frames"]}
    groups = _load_candidate_groups(args.candidates_jsonl, str(args.scene), int(args.support_topk))
    groups = [
        (frame_id, rows)
        for frame_id, rows in groups
        if frame_id in frames and len(rows) >= int(args.model_topk)
    ]
    if int(args.max_frames) > 0:
        groups = groups[: int(args.max_frames)]
    if not groups:
        raise RuntimeError(f"no complete support groups for {args.scene}")

    model = SolverCoupledCorrespondenceMoT(
        descriptor_dim=int(store["template_descriptor"].shape[-1]),
        candidate_feature_dim=len(CANDIDATE_FEATURES),
        d_model=int(args.d_model),
        heads=int(args.heads),
        hypothesis_layers=int(args.hypothesis_layers),
        dropout=float(args.dropout),
        correction_amplitude=float(args.correction_amplitude),
        solve_scale=bool(int(args.solve_scale)),
        scale_min=float(args.scale_min),
        scale_max=float(args.scale_max),
        solver_iterations=int(args.solver_iterations),
        descriptor_logit_scale=float(args.descriptor_logit_scale),
        correspondence_topk=int(args.correspondence_topk),
        solver_match_mode=str(args.solver_match_mode),
        solver_robust_sigma_d=float(args.solver_robust_sigma_d),
        solver_trim_fraction=float(args.solver_trim_fraction),
        solver_max_rotation_step_deg=float(args.solver_max_rotation_step_deg),
        solver_max_translation_step_m=float(args.solver_max_translation_step_m),
        local_scene_topk=int(args.local_scene_topk),
        geometry_uv_sigma=float(args.geometry_uv_sigma),
        geometry_xyz_sigma=float(args.geometry_xyz_sigma),
        solver_observability_threshold=float(args.solver_observability_threshold),
        solver_observability_log_scale=float(args.solver_observability_log_scale),
        solver_strength_floor=float(args.solver_strength_floor),
        use_pose_chart=bool(int(args.use_pose_chart)),
        use_pose_chart_tokens=(
            None if int(args.use_pose_chart_tokens) < 0 else bool(int(args.use_pose_chart_tokens))
        ),
        use_appearance=bool(int(args.use_appearance)),
        use_geometry=bool(int(args.use_geometry)),
        use_dual_softmax=bool(int(args.use_dual_softmax)),
        use_matchability=bool(int(args.use_matchability)),
        use_assignment_mass=bool(int(args.use_assignment_mass)),
        use_uncertainty_weighting=bool(int(args.use_uncertainty_weighting)),
        use_solver_feedback=bool(int(args.use_solver_feedback)),
        pose_query_max_norm=float(args.pose_query_max_norm),
        normalize_descriptor_projection=bool(args.normalize_descriptor_projection),
        position_embedding_max_norm=float(args.position_embedding_max_norm),
    ).to(device)
    if args.initial_checkpoint is not None:
        initial = torch.load(args.initial_checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(initial["state_dict"])
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay)
    )
    started = time.perf_counter()
    best_state = None
    best_objective = float("inf")
    history: list[dict[str, float]] = []
    for epoch in range(int(args.epochs)):
        model.train()
        order = np.random.default_rng(int(args.seed) + epoch).permutation(len(groups))
        values: list[dict[str, float]] = []
        for group_index in order:
            frame_id, rows = groups[int(group_index)]
            batch = _frame_tensor(
                store,
                frames[frame_id],
                rows,
                int(args.model_topk),
                device,
                int(args.object_token_topk),
                int(args.scene_token_topk),
                bool(int(args.use_pose_conditioned_template)),
            )
            optimizer.zero_grad(set_to_none=True)
            output = _run_model(model, batch)
            loss, parts = _loss(output, batch, args, model)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(args.grad_clip))
            optimizer.step()
            values.append(parts)
        row = {key: float(np.mean([value[key] for value in values])) for key in values[0]}
        row["epoch"] = epoch + 1
        history.append(row)
        if row["loss"] < best_objective:
            best_objective = row["loss"]
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        if epoch == 0 or (epoch + 1) % int(args.log_every) == 0 or epoch + 1 == int(args.epochs):
            print(json.dumps({**row, "best_objective": best_objective}, sort_keys=True), flush=True)
    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    output_rows: list[dict[str, Any]] = []
    descendant_rows: list[dict[str, Any]] = []
    diagnostic_rows: list[dict[str, Any]] = []
    with torch.no_grad():
        for frame_id, rows in groups:
            batch = _frame_tensor(
                store,
                frames[frame_id],
                rows,
                int(args.model_topk),
                device,
                int(args.object_token_topk),
                int(args.scene_token_topk),
                bool(int(args.use_pose_conditioned_template)),
            )
            output = _run_model(model, batch)
            emission = output.emission[0].cpu().numpy()
            delta = output.bounded_delta[0].cpu().numpy()
            energy = output.solver_energy[0].cpu().numpy()
            mass = output.match_mass[0].cpu().numpy()
            entropy = output.match_entropy[0].cpu().numpy()
            observability = output.solver_observability[0].cpu().numpy()
            heldout = output.solver_heldout_improvement[0].cpu().numpy()
            solved_rotation = output.solver.rotation.reshape(1, int(args.model_topk), 3, 3)[0].cpu().numpy()
            solved_translation = (
                output.solver.translation.reshape(1, int(args.model_topk), 3)[0].cpu().numpy()
            )
            solved_scale = output.solver.scale.reshape(1, int(args.model_topk))[0].cpu().numpy()
            solved_valid = (
                output.solver.valid.reshape(1, int(args.model_topk))[0].cpu().numpy().astype(bool)
            )
            base_pose_np = batch["candidate_pose"][0].cpu().numpy()
            base_block_np = base_pose_np[:, :3, :3]
            base_scale_np = np.cbrt(np.maximum(np.abs(np.linalg.det(base_block_np)), 1.0e-10))
            base_rotation_np = base_block_np / base_scale_np[:, None, None]
            relative_rotation_np = solved_rotation @ np.swapaxes(base_rotation_np, -1, -2)
            rotation_trace_np = np.trace(relative_rotation_np, axis1=-2, axis2=-1)
            descendant_update_rot_deg = np.degrees(
                np.arccos(np.clip((rotation_trace_np - 1.0) * 0.5, -1.0, 1.0))
            )
            descendant_update_trans_m = np.linalg.norm(solved_translation - base_pose_np[:, :3, 3], axis=-1)
            correspondence = output.correspondence[0]
            correspondence_mass = correspondence.sum(-1)
            normalized_correspondence = correspondence / correspondence_mass[..., None].clamp_min(1.0e-8)
            matched_scene = torch.einsum("knm,md->knd", normalized_correspondence, batch["scene_xyz"][0])
            candidate_pose = batch["candidate_pose"][0]
            candidate_block = candidate_pose[:, :3, :3]
            transformed_object = torch.einsum("kij,knj->kni", candidate_block, batch["object_xyz"][0])
            transformed_object = transformed_object + candidate_pose[:, None, :3, 3]
            object_valid = batch["object_valid"][0]
            assignment_valid = object_valid & correspondence_mass.gt(1.0e-8)
            correspondence_error = torch.linalg.norm(matched_scene - transformed_object, dim=-1)
            inlier_threshold = 0.05 * batch["diameter"][0].clamp_min(1.0e-4)
            inlier_ratio_per_hypothesis = (
                (correspondence_error < inlier_threshold).to(correspondence_error.dtype) * assignment_valid
            ).sum(-1) / assignment_valid.sum(-1).clamp_min(1)
            assignment_index_tensor = correspondence.argmax(-1)
            hard_matched_scene = batch["scene_xyz"][0][assignment_index_tensor]
            hard_correspondence_error = torch.linalg.norm(hard_matched_scene - transformed_object, dim=-1)
            hard_inlier_ratio_005 = (
                (hard_correspondence_error < inlier_threshold).to(hard_correspondence_error.dtype)
                * assignment_valid
            ).sum(-1) / assignment_valid.sum(-1).clamp_min(1)
            hard_inlier_ratio_010 = (
                (hard_correspondence_error < 2.0 * inlier_threshold).to(hard_correspondence_error.dtype)
                * assignment_valid
            ).sum(-1) / assignment_valid.sum(-1).clamp_min(1)
            assignment_index = assignment_index_tensor.cpu().numpy()
            assignment_valid_np = assignment_valid.cpu().numpy()
            many_to_one = []
            for hypothesis_index in range(assignment_index.shape[0]):
                selected = assignment_index[hypothesis_index][assignment_valid_np[hypothesis_index]]
                many_to_one.append(
                    0.0 if len(selected) == 0 else 1.0 - len(np.unique(selected)) / len(selected)
                )
            correspondence_peak = normalized_correspondence.max(-1).values
            projective = {}
            if int(args.export_projective_descendants):
                object_points_np = batch["object_xyz"][0].cpu().numpy()
                scene_pixels_np = batch["scene_uv"][0].cpu().numpy()
                camera_np = batch["camera_matrix"][0].cpu().numpy()
                confidence_np = (correspondence_peak * correspondence_mass).cpu().numpy()
                for hypothesis_index in range(len(base_pose_np)):
                    result = _pnp_descendant(
                        object_points_np[hypothesis_index],
                        scene_pixels_np,
                        assignment_index[hypothesis_index],
                        confidence_np[hypothesis_index],
                        assignment_valid_np[hypothesis_index],
                        camera_np,
                        base_pose_np[hypothesis_index],
                        float(args.solver_descendant_max_rot_deg),
                        float(args.solver_descendant_max_trans_m),
                    )
                    if result is not None:
                        projective[hypothesis_index] = result
            raw_score = np.asarray([float(row.get("score", 0.0)) for row in rows], dtype=np.float32)
            selected_raw = raw_score[: int(args.model_topk)]
            selected_median = float(np.median(selected_raw))
            selected_scale = max(1.4826 * float(np.median(np.abs(selected_raw - selected_median))), 1.0e-5)
            base_z = batch["base_score"][0].cpu().numpy()
            correction_raw = float(args.export_gain) * (emission - base_z) * selected_scale
            support_score = raw_score.copy()
            support_score[: int(args.model_topk)] = selected_raw + correction_raw
            descendant_information = mass * (1.0 - entropy).clip(0.0, 1.0)
            descendant_residual_improvement = output.solver_residual_improvement[0].cpu().numpy()
            descendant_accepted = (
                solved_valid
                & (descendant_information >= float(args.solver_descendant_min_information))
                & (descendant_update_rot_deg <= float(args.solver_descendant_max_rot_deg))
                & (descendant_update_trans_m <= float(args.solver_descendant_max_trans_m))
                & (
                    descendant_residual_improvement
                    >= float(args.solver_descendant_min_residual_improvement)
                )
            )
            for index, row in enumerate(rows):
                copied = dict(row)
                copied["structured_score_original"] = float(row.get("score", 0.0))
                copied["score"] = float(support_score[index])
                copied["solver_coupled_mot_applied"] = int(index < int(args.model_topk))
                if index < int(args.model_topk):
                    copied["solver_coupled_mot_delta"] = float(delta[index])
                    copied["solver_coupled_energy"] = float(energy[index])
                    copied["solver_coupled_match_mass"] = float(mass[index])
                    copied["solver_coupled_match_entropy"] = float(entropy[index])
                    copied["solver_coupled_observability"] = float(observability[index])
                    copied["solver_coupled_heldout_improvement"] = float(heldout[index])
                output_rows.append(copied)
                if (
                    int(args.export_solver_descendants)
                    and index < int(args.model_topk)
                    and descendant_accepted[index]
                ):
                    solved_pose = np.eye(4, dtype=np.float32)
                    solved_pose[:3, :3] = float(solved_scale[index]) * solved_rotation[index]
                    solved_pose[:3, 3] = solved_translation[index]
                    child = dict(copied)
                    child.update(
                        T_cam_obj=solved_pose.reshape(-1).astype(float).tolist(),
                        score=float(selected_raw[index] + correction_raw[index]),
                        solver_candidate_kind="pose_conditioned_solver_descendant",
                        solver_parent_rank=int(row.get("rank", index)),
                        solver_used="mot_weighted_gauss_newton",
                        solver_descendant_update_rot_deg=float(descendant_update_rot_deg[index]),
                        solver_descendant_update_trans_m=float(descendant_update_trans_m[index]),
                    )
                    descendant_rows.append(child)
                if index in projective:
                    solved = projective[index]
                    child = dict(copied)
                    child.update(
                        T_cam_obj=solved["pose"].reshape(-1).astype(float).tolist(),
                        solver_candidate_kind="pose_conditioned_projective_descendant",
                        solver_parent_rank=int(row.get("rank", index)),
                        solver_used="mot_correspondence_ransac_pnp",
                        solver_descendant_update_rot_deg=solved["rotation_deg"],
                        solver_descendant_update_trans_m=solved["translation_m"],
                        solver_pnp_inliers=solved["inliers"],
                        solver_pnp_correspondences=solved["correspondences"],
                        solver_pnp_reprojection_before_px=solved["reprojection_before_px"],
                        solver_pnp_reprojection_after_px=solved["reprojection_after_px"],
                    )
                    descendant_rows.append(child)
            diagnostic_rows.append(
                {
                    "scene": str(args.scene),
                    "frame_id": frame_id,
                    "frame_index": int(rows[0].get("frame_index", 0)),
                    "delta_abs_mean": float(np.mean(np.abs(delta))),
                    "solver_energy_mean": float(np.mean(energy)),
                    "match_mass_mean": float(np.mean(mass)),
                    "match_entropy_mean": float(np.mean(entropy)),
                    "solver_observability_mean": float(np.mean(observability)),
                    "solver_valid_rate": float(np.mean(solved_valid)),
                    "correspondence_inlier_ratio_mean": float(inlier_ratio_per_hypothesis.mean().cpu()),
                    "correspondence_hard_inlier_ratio_005d_mean": float(hard_inlier_ratio_005.mean().cpu()),
                    "correspondence_hard_inlier_ratio_010d_mean": float(hard_inlier_ratio_010.mean().cpu()),
                    "correspondence_soft_error_over_diameter_mean": float(
                        (correspondence_error / batch["diameter"][0].clamp_min(1.0e-4) * assignment_valid)
                        .sum()
                        .cpu()
                        / assignment_valid.sum().clamp_min(1).cpu()
                    ),
                    "correspondence_many_to_one_rate_mean": float(np.mean(many_to_one)),
                    "correspondence_peak_probability_mean": float(
                        (correspondence_peak * assignment_valid).sum().cpu()
                        / assignment_valid.sum().clamp_min(1).cpu()
                    ),
                    "solver_descendant_update_rot_deg_mean": float(
                        np.mean(descendant_update_rot_deg[solved_valid])
                    )
                    if np.any(solved_valid)
                    else 0.0,
                    "solver_descendant_update_trans_m_mean": float(
                        np.mean(descendant_update_trans_m[solved_valid])
                    )
                    if np.any(solved_valid)
                    else 0.0,
                    "solver_descendant_accept_rate": float(np.mean(descendant_accepted)),
                    "projective_descendants": len(projective),
                    "solver_initial_residual_mean": float(output.solver_initial_residual[0].mean().cpu()),
                    "solver_residual_improvement_mean": float(
                        output.solver_residual_improvement[0].mean().cpu()
                    ),
                }
            )

    args.out_root.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out_root / "solver_coupled_candidates.jsonl", output_rows)
    write_jsonl(args.out_root / "solver_descendant_candidates.jsonl", descendant_rows)
    write_jsonl(args.out_root / "solver_coupled_diagnostics.jsonl", diagnostic_rows)
    checkpoint = {
        "state_dict": model.state_dict(),
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "candidate_features": CANDIDATE_FEATURES,
    }
    torch.save(checkpoint, args.out_root / "solver_coupled_correspondence_mot_v2.pt")
    summary = {
        "method": "SolverCoupledCorrespondenceMoT_v2",
        "protocol": "single-recording all-frame self-supervised adaptation; GT poses and external pose teachers are not read",
        "scene": str(args.scene),
        "frames": len(groups),
        "support_topk": int(args.support_topk),
        "model_topk": int(args.model_topk),
        "object_token_topk": int(args.object_token_topk),
        "scene_token_topk": int(args.scene_token_topk),
        "descriptor_logit_scale": float(args.descriptor_logit_scale),
        "correspondence_topk": int(args.correspondence_topk),
        "solver_match_mode": str(args.solver_match_mode),
        "solver_robust_sigma_d": float(args.solver_robust_sigma_d),
        "solver_trim_fraction": float(args.solver_trim_fraction),
        "solver_max_rotation_step_deg": float(args.solver_max_rotation_step_deg),
        "solver_max_translation_step_m": float(args.solver_max_translation_step_m),
        "local_scene_topk": int(args.local_scene_topk),
        "geometry_uv_sigma": float(args.geometry_uv_sigma),
        "geometry_xyz_sigma": float(args.geometry_xyz_sigma),
        "solver_observability_threshold": float(args.solver_observability_threshold),
        "solver_observability_log_scale": float(args.solver_observability_log_scale),
        "solver_strength_floor": float(args.solver_strength_floor),
        "solver_descendant_min_information": float(args.solver_descendant_min_information),
        "solver_descendant_max_rot_deg": float(args.solver_descendant_max_rot_deg),
        "solver_descendant_max_trans_m": float(args.solver_descendant_max_trans_m),
        "solver_descendant_min_residual_improvement": float(
            args.solver_descendant_min_residual_improvement
        ),
        "use_pose_chart": bool(int(args.use_pose_chart)),
        "use_pose_chart_tokens": (
            bool(int(args.use_pose_chart))
            if int(args.use_pose_chart_tokens) < 0
            else bool(int(args.use_pose_chart_tokens))
        ),
        "use_appearance": bool(int(args.use_appearance)),
        "use_geometry": bool(int(args.use_geometry)),
        "use_dual_softmax": bool(int(args.use_dual_softmax)),
        "use_matchability": bool(int(args.use_matchability)),
        "use_assignment_mass": bool(int(args.use_assignment_mass)),
        "use_uncertainty_weighting": bool(int(args.use_uncertainty_weighting)),
        "use_solver_feedback": bool(int(args.use_solver_feedback)),
        "rows": len(output_rows),
        "solver_descendants": len(descendant_rows),
        "best_self_supervised_objective": best_objective if history else None,
        "elapsed_sec": time.perf_counter() - started,
        "peak_cuda_memory_mb": float(torch.cuda.max_memory_allocated() / (1024.0**2))
        if device.type == "cuda"
        else 0.0,
        "history": history,
    }
    write_json(args.out_root / "solver_coupled_summary.json", summary)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

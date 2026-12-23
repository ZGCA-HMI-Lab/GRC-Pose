#!/usr/bin/env python3
"""Fit recurrent surface memory to one video.

The model is supervised only by geometric correspondence consensus. Ground
truth poses and external tracker predictions are neither loaded nor accepted as
arguments. Frames remain in temporal order and memory is unrolled over
contiguous windows.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import cv2
import trimesh
from scipy.spatial import cKDTree

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mot_adapter.models.persistent_correspondence_belief_mot import SequenceCorrespondenceBeliefMoT  # noqa: E402
from mot_adapter.scripts.multiobject_stageb_utils import read_jsonl, write_json, write_jsonl  # noqa: E402


def _as_T(value: Any) -> np.ndarray:
    return np.asarray(value, dtype=np.float32).reshape(4, 4)


def _fps(points: np.ndarray, count: int) -> np.ndarray:
    if len(points) == 0:
        return np.zeros((count, 3), dtype=np.float32)
    unique = np.unique(points.astype(np.float32), axis=0)
    selected = np.zeros((count,), dtype=np.int64)
    selected[0] = int(np.argmax(np.linalg.norm(unique - unique.mean(0, keepdims=True), axis=1)))
    distance = np.full(len(unique), np.inf, dtype=np.float64)
    for index in range(1, count):
        distance = np.minimum(distance, np.square(unique - unique[selected[index - 1]]).sum(1))
        selected[index] = int(np.argmax(distance))
    return unique[selected % len(unique)]


def _match_feature(
    match: dict[str, Any],
    candidate: dict[str, Any],
    diameter: float,
    object_rgb: np.ndarray,
    scene_rgb: np.ndarray,
    image_shape: tuple[int, int],
) -> np.ndarray:
    object_xyz = np.asarray(match["obj_xyz"], dtype=np.float32)
    scene_xyz = np.asarray(match["scene_xyz"], dtype=np.float32)
    pose = _as_T(candidate["T_cam_obj"])
    prediction = object_xyz @ pose[:3, :3].T + pose[:3, 3]
    render_uv = np.asarray(match.get("render_uv", [0.0, 0.0]), dtype=np.float32)
    real_uv = np.asarray(match.get("real_uv", [0.0, 0.0]), dtype=np.float32)
    height, width = image_shape
    return np.concatenate(
        [
            object_xyz / diameter,
            (scene_xyz - pose[:3, 3]) / diameter,
            (scene_xyz - prediction) / diameter,
            (real_uv - render_uv) / 512.0,
            np.asarray(
                [
                    real_uv[0] / max(float(width - 1), 1.0) * 2.0 - 1.0,
                    real_uv[1] / max(float(height - 1), 1.0) * 2.0 - 1.0,
                    render_uv[0] / max(float(width - 1), 1.0) * 2.0 - 1.0,
                    render_uv[1] / max(float(height - 1), 1.0) * 2.0 - 1.0,
                ],
                dtype=np.float32,
            ),
            object_rgb,
            scene_rgb,
            np.abs(object_rgb - scene_rgb),
            np.asarray(
                [
                    float(candidate.get("loftr_inlier_ratio", 0.0)),
                    min(2.0, float(candidate.get("loftr_residual_median", 0.06)) / 0.03),
                    min(2.0, float(candidate.get("loftr_matches", 0.0)) / 128.0),
                    min(2.0, float(candidate.get("loftr_update_rot_deg", 0.0)) / 15.0),
                    min(2.0, float(candidate.get("loftr_update_trans_m", 0.0)) / 0.05),
                    float(np.tanh(float(candidate.get("loftr_score", 0.0)) / 5.0)),
                ],
                dtype=np.float32,
            ),
            np.asarray(
                [
                    float(match.get("sim", 0.0)),
                    float(match.get("patch_disp_norm", 0.0)),
                    float(candidate.get("inlier_ratio", 0.0)),
                    float(candidate.get("sim_mean", 0.0)),
                    float(candidate.get("mask_f1", 0.0)),
                    float(candidate.get("depth_abs_norm_median", 0.0)),
                    float(candidate.get("proposal_rank", 0.0)) / 240.0,
                ],
                dtype=np.float32,
            ),
        ]
    ).astype(np.float32)


def _load_sequence(args: argparse.Namespace) -> dict[str, Any]:
    pair_map = {str(row["scene"]): dict(row) for row in read_jsonl(Path(args.pairs_jsonl))}
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in read_jsonl(Path(args.candidates_jsonl)):
        if args.scene and str(row["scene"]) != str(args.scene):
            continue
        grouped[(str(row["scene"]), str(row["frame_id"]))].append(dict(row))
    if not grouped:
        raise RuntimeError("no candidates matched the requested scene")
    ordered_keys = sorted(
        grouped,
        key=lambda key: int(
            min(grouped[key], key=lambda r: int(r.get("frame_index", 0))).get("frame_index", 0)
        ),
    )
    selected: dict[str, dict[str, Any]] = {}
    frames: list[tuple[str, str, list[dict[str, Any]]]] = []
    for scene, frame_id in ordered_keys:
        rows = sorted(grouped[(scene, frame_id)], key=lambda row: int(row.get("rank", 0)))[
            : int(args.hypotheses)
        ]
        if len(rows) < int(args.hypotheses):
            continue
        frames.append((scene, frame_id, rows))
        for row in rows:
            selected[str(row["candidate_uid"])] = row
    matches: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in read_jsonl(Path(args.match_pack_jsonl)):
        uid = str(row.get("candidate_uid", ""))
        if uid in selected and int(row.get("depth_valid", 0)):
            matches[uid].append(dict(row))
    frames = [item for item in frames if all(str(row["candidate_uid"]) in matches for row in item[2])]
    if not frames:
        raise RuntimeError("no complete candidate/match frames remain")

    object_cloud = np.concatenate(
        [
            np.asarray(match["obj_xyz"], dtype=np.float32)[None]
            for uid in selected
            for match in matches.get(uid, [])[: int(args.max_matches)]
        ],
        axis=0,
    )
    diameter = max(float(np.linalg.norm(object_cloud.max(0) - object_cloud.min(0))), 1.0e-4)
    anchors = _fps(object_cloud / diameter, int(args.memory_anchors))
    scene_name = str(frames[0][0])
    if scene_name not in pair_map:
        raise KeyError(f"scene {scene_name!r} missing from {args.pairs_jsonl}")
    pair = pair_map[scene_name]
    mesh = trimesh.load(str(pair["mesh_obj"]), force="mesh", process=False)
    if hasattr(mesh, "geometry"):
        mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))
    mesh_vertices = np.asarray(mesh.vertices, dtype=np.float32)
    try:
        mesh_colors = np.asarray(mesh.visual.to_color().vertex_colors[:, :3], dtype=np.float32) / 255.0
    except Exception:
        mesh_colors = np.full((len(mesh_vertices), 3), 0.5, dtype=np.float32)
    color_tree = cKDTree(mesh_vertices)
    scene_dir = Path(str(pair["scene_dir"]))
    frame_count = len(frames)
    hypotheses = int(args.hypotheses)
    max_matches = int(args.max_matches)
    feature = np.zeros((frame_count, hypotheses, max_matches, 37), dtype=np.float32)
    object_xyz = np.zeros((frame_count, hypotheses, max_matches, 3), dtype=np.float32)
    scene_xyz = np.zeros_like(object_xyz)
    valid = np.zeros((frame_count, hypotheses, max_matches), dtype=bool)
    label = np.zeros((frame_count, hypotheses, max_matches), dtype=np.float32)
    anchor_index = np.zeros((frame_count, hypotheses, max_matches), dtype=np.int64)
    candidate_pose = np.zeros((frame_count, hypotheses, 4, 4), dtype=np.float32)
    quality = np.zeros((frame_count, hypotheses), dtype=np.float32)
    meta: list[list[dict[str, Any]]] = []
    for frame_index, (_scene, _frame_id, candidates) in enumerate(frames):
        meta.append(candidates)
        image_bgr = cv2.imread(str(scene_dir / "rgb" / f"{_frame_id}.png"), cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise FileNotFoundError(scene_dir / "rgb" / f"{_frame_id}.png")
        image_rgb = image_bgr[:, :, ::-1].astype(np.float32) / 255.0
        for hypothesis, candidate in enumerate(candidates):
            candidate_pose[frame_index, hypothesis] = _as_T(candidate["T_cam_obj"])
            candidate_matches = sorted(
                matches[str(candidate["candidate_uid"])],
                key=lambda row: float(row.get("sim", 0.0)),
                reverse=True,
            )[:max_matches]
            for match_index, match in enumerate(candidate_matches):
                ox = np.asarray(match["obj_xyz"], dtype=np.float32)
                sx = np.asarray(match["scene_xyz"], dtype=np.float32)
                if not np.isfinite(ox).all() or not np.isfinite(sx).all():
                    continue
                object_color = mesh_colors[int(color_tree.query(ox, k=1)[1])]
                real_uv = np.asarray(match.get("real_uv", [0.0, 0.0]), dtype=np.float32)
                pixel_x = int(np.clip(round(float(real_uv[0])), 0, image_rgb.shape[1] - 1))
                pixel_y = int(np.clip(round(float(real_uv[1])), 0, image_rgb.shape[0] - 1))
                scene_color = image_rgb[pixel_y, pixel_x]
                feature[frame_index, hypothesis, match_index] = _match_feature(
                    match,
                    candidate,
                    diameter,
                    object_color,
                    scene_color,
                    image_rgb.shape[:2],
                )
                object_xyz[frame_index, hypothesis, match_index] = ox
                scene_xyz[frame_index, hypothesis, match_index] = sx
                valid[frame_index, hypothesis, match_index] = True
                dino_agreement = float(np.clip((float(match.get("sim", 0.0)) - 0.30) / 0.70, 0.0, 1.0))
                color_agreement = float(math.exp(-4.0 * float(np.abs(object_color - scene_color).mean())))
                label[frame_index, hypothesis, match_index] = (
                    float(match.get("pnp_inlier", 0))
                    * (0.25 + 0.75 * dino_agreement)
                    * (0.25 + 0.75 * color_agreement)
                )
                normalized = ox / diameter
                anchor_index[frame_index, hypothesis, match_index] = int(
                    np.square(anchors - normalized).sum(1).argmin()
                )
            mask = valid[frame_index, hypothesis]
            quality[frame_index, hypothesis] = (
                float(label[frame_index, hypothesis][mask].mean()) if np.any(mask) else 0.0
            )
            if "loftr_inlier_ratio" in candidate:
                loftr_quality = float(candidate.get("loftr_inlier_ratio", 0.0))
                loftr_quality *= math.exp(-float(candidate.get("loftr_residual_median", 0.06)) / 0.03)
                quality[frame_index, hypothesis] *= 0.5 + 0.5 * loftr_quality
    return {
        "frames": frames,
        "meta": meta,
        "feature": feature,
        "object_xyz": object_xyz,
        "scene_xyz": scene_xyz,
        "valid": valid,
        "label": label,
        "quality": quality,
        "anchor_index": anchor_index,
        "candidate_pose": candidate_pose,
        "anchors": anchors,
        "diameter": diameter,
    }


def _windows(start: int, end: int, length: int, stride: int) -> list[np.ndarray]:
    if end - start < length:
        return [np.arange(start, end)] if end > start else []
    result = [np.arange(index, index + length) for index in range(start, end - length + 1, max(stride, 1))]
    if result and result[-1][-1] != end - 1:
        result.append(np.arange(end - length, end))
    return result


def _batch(data: dict[str, Any], indices: np.ndarray, device: torch.device) -> dict[str, torch.Tensor]:
    return {
        key: torch.from_numpy(data[key][indices][None]).to(device)
        for key in (
            "feature",
            "object_xyz",
            "scene_xyz",
            "valid",
            "label",
            "quality",
            "anchor_index",
            "candidate_pose",
        )
    }


def _loss(
    model_output: Any, batch: dict[str, torch.Tensor], args: argparse.Namespace
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    def probability_bce(probability: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        probability = probability.float().clamp(1.0e-5, 1.0 - 1.0e-5)
        target = target.float()
        return -(target * probability.log() + (1.0 - target) * torch.log1p(-probability)).mean()

    valid = batch["valid"]
    match = F.binary_cross_entropy_with_logits(model_output.match_logits[valid], batch["label"][valid])
    target = torch.softmax(batch["quality"] / max(float(args.pseudo_temperature), 1.0e-4), dim=-1)
    if str(args.posterior_target_mode) == "pseudo":
        posterior = (
            F.kl_div(model_output.posterior_log_weight, target, reduction="batchmean")
            / batch["quality"].shape[1]
        )
        residual_weight = target * model_output.valid.to(dtype=target.dtype)
    else:
        posterior = model_output.posterior_log_weight.new_zeros(())
        residual_weight = model_output.posterior_log_weight.exp() * model_output.valid.to(
            dtype=target.dtype
        )
        residual_weight = residual_weight / residual_weight.sum(-1, keepdim=True).clamp_min(1.0e-6)
    residual = (
        residual_weight
        * F.smooth_l1_loss(model_output.residual, torch.zeros_like(model_output.residual), reduction="none")
    ).sum()
    residual = residual / residual_weight.sum().clamp_min(1.0)
    sorted_quality = torch.sort(batch["quality"], dim=-1, descending=True).values
    margin = sorted_quality[..., 0] - sorted_quality[..., min(1, sorted_quality.shape[-1] - 1)]
    obs_target = (sorted_quality[..., 0] * (0.5 + 0.5 * margin.clamp(0.0, 1.0))).detach()
    observability = probability_bce(model_output.observability, obs_target)
    if str(args.write_target_mode) == "quality":
        # Writing canonical evidence asks whether the observation itself is
        # trustworthy. It must not require a unique pose mode: posterior
        # weighting already handles multi-modal phase uncertainty.
        write_target = sorted_quality[..., 0].detach().clamp(0.0, 1.0)
    else:
        write_target = (obs_target > float(args.write_target_threshold)).to(dtype=obs_target.dtype)
    write = probability_bce(model_output.memory_write, write_target)
    reset_target = (sorted_quality[..., 0] < float(args.reset_target_threshold)).to(dtype=obs_target.dtype)
    reset = probability_bce(model_output.reset_probability, reset_target)
    probability = model_output.posterior_log_weight.exp()
    expected_translation = torch.einsum("bth,bthd->btd", probability, model_output.translation)
    if expected_translation.shape[1] >= 3:
        velocity = expected_translation[:, 1:] - expected_translation[:, :-1]
        acceleration = velocity[:, 1:] - velocity[:, :-1]
        temporal_path = F.smooth_l1_loss(acceleration, torch.zeros_like(acceleration))
    else:
        temporal_path = posterior.new_zeros(())
    posterior_entropy = -(probability * model_output.posterior_log_weight).sum(-1).mean()
    total = match
    total = total + float(args.posterior_weight) * posterior
    total = total + float(args.residual_weight) * residual
    total = total + float(args.observability_weight) * observability
    total = total + float(args.memory_write_weight) * write
    total = total + float(args.reset_weight) * reset
    total = total + float(args.temporal_path_weight) * temporal_path
    total = total - float(args.posterior_entropy_weight) * posterior_entropy
    return total, {
        "match": match,
        "posterior": posterior,
        "residual": residual,
        "observability": observability,
        "memory_write": write,
        "reset": reset,
        "temporal_path": temporal_path,
        "posterior_entropy": posterior_entropy,
    }


def train(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    data = _load_sequence(args)
    frame_count = len(data["frames"])
    if str(args.adaptation_protocol) == "all_frames":
        split = frame_count
        train_start, train_end = 0, frame_count
        val_start, val_end = frame_count, frame_count
        checkpoint_selection = "final_epoch"
    else:
        split = max(1, min(frame_count - 1, int(round(frame_count * float(args.train_fraction)))))
        train_start, train_end = 0, split
        val_start, val_end = split, frame_count
        checkpoint_selection = "best_self_supervised_validation"
    train_flat = data["feature"][train_start:train_end][data["valid"][train_start:train_end]]
    mean = train_flat.mean(0)
    std = np.maximum(train_flat.std(0), 1.0e-5)
    data["feature"] = ((data["feature"] - mean) / std).astype(np.float32)
    train_windows = _windows(train_start, train_end, int(args.window), int(args.window_stride))
    val_length = min(int(args.window), val_end - val_start)
    val_windows = (
        _windows(val_start, val_end, val_length, int(args.window_stride)) if val_length > 0 else []
    )
    device = torch.device(str(args.device))
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats()
    model = SequenceCorrespondenceBeliefMoT(
        match_dim=data["feature"].shape[-1],
        d_model=int(args.d_model),
        heads=int(args.heads),
        layers=int(args.layers),
        dropout=float(args.dropout),
        solve_scale=bool(int(args.solve_scale)),
        scale_min=float(args.scale_min),
        scale_max=float(args.scale_max),
        memory_momentum=float(args.memory_momentum),
        keyframe_slots=int(args.keyframe_slots),
        use_keyframe_memory=bool(int(args.use_keyframe_memory)),
        hypothesis_conditioned_memory=bool(int(args.hypothesis_conditioned_memory)),
        use_canonical_memory=bool(int(args.use_canonical_memory)),
        use_posterior_weighted_memory=bool(int(args.use_posterior_weighted_memory)),
        use_memory_write_gate=bool(int(args.use_memory_write_gate)),
        use_temporal_transport=bool(int(args.use_temporal_transport)),
        use_reset=bool(int(args.use_reset)),
        use_observability_temperature=bool(int(args.use_observability_temperature)),
        use_anchor_transition=bool(int(args.use_anchor_transition)),
        use_learned_transition_noise=bool(int(args.use_learned_transition_noise)),
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay)
    )
    scaler = torch.cuda.amp.GradScaler(enabled=bool(int(args.amp)))
    best_state = None
    best_val = float("inf")
    history: list[dict[str, float]] = []
    for epoch in range(int(args.epochs)):
        model.train()
        rng = np.random.default_rng(int(args.seed) + epoch)
        order = rng.permutation(len(train_windows))
        train_values = []
        for window_index in order:
            batch = _batch(data, train_windows[int(window_index)], device)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=bool(int(args.amp))):
                output = model(
                    batch["feature"],
                    batch["object_xyz"],
                    batch["scene_xyz"],
                    batch["valid"],
                    batch["anchor_index"],
                    batch["candidate_pose"],
                )
                loss, _parts = _loss(output, batch, args)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(args.grad_clip))
            scaler.step(optimizer)
            scaler.update()
            train_values.append(float(loss.detach().cpu()))
        model.eval()
        val_values = []
        with torch.no_grad():
            for indices in val_windows:
                batch = _batch(data, indices, device)
                with torch.cuda.amp.autocast(enabled=bool(int(args.amp))):
                    output = model(
                        batch["feature"],
                        batch["object_xyz"],
                        batch["scene_xyz"],
                        batch["valid"],
                        batch["anchor_index"],
                        batch["candidate_pose"],
                    )
                    val_loss, _ = _loss(output, batch, args)
                val_values.append(float(val_loss.cpu()))
        val_mean = float(np.mean(val_values)) if val_values else float("nan")
        row = {
            "epoch": epoch + 1,
            "train_loss": float(np.mean(train_values)),
            "val_loss": val_mean if val_values else None,
        }
        history.append(row)
        if checkpoint_selection == "final_epoch":
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        elif math.isfinite(val_mean) and val_mean < best_val:
            best_val = val_mean
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        if epoch == 0 or (epoch + 1) % int(args.log_every) == 0 or epoch + 1 == int(args.epochs):
            reported_best = best_val if math.isfinite(best_val) else None
            print(json.dumps({**row, "best_val_loss": reported_best}, sort_keys=True), flush=True)
    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        full = _batch(data, np.arange(frame_count), device)
        output = model(
            full["feature"],
            full["object_xyz"],
            full["scene_xyz"],
            full["valid"],
            full["anchor_index"],
            full["candidate_pose"],
        )
    posterior = output.posterior_log_weight[0].exp().cpu().numpy()
    choice = posterior.argmax(-1)
    rotations = output.rotation[0].cpu().numpy()
    translations = output.translation[0].cpu().numpy()
    scales = output.scale[0].cpu().numpy()
    rows: list[dict[str, Any]] = []
    out_root = Path(args.out_dir)
    for frame_index, (scene, frame_id, _candidates) in enumerate(data["frames"]):
        hypothesis = int(choice[frame_index])
        base = dict(data["meta"][frame_index][hypothesis])
        candidate_base = data["candidate_pose"][frame_index, hypothesis].astype(np.float64)
        pose = np.eye(4, dtype=np.float32)
        pose[:3, :3] = scales[frame_index, hypothesis] * rotations[frame_index, hypothesis]
        pose[:3, 3] = translations[frame_index, hypothesis]
        base_scale = max(float(abs(np.linalg.det(candidate_base[:3, :3]))) ** (1.0 / 3.0), 1.0e-8)
        pred_scale = max(float(abs(np.linalg.det(pose[:3, :3]))) ** (1.0 / 3.0), 1.0e-8)
        rotation_delta = pose[:3, :3] / pred_scale @ (candidate_base[:3, :3] / base_scale).T
        rotation_cosine = float(np.clip((np.trace(rotation_delta) - 1.0) * 0.5, -1.0, 1.0))
        base.update(
            {
                "T_cam_obj": pose.reshape(-1).astype(float).tolist(),
                "T_candidate_base": candidate_base.reshape(-1).astype(float).tolist(),
                "sequence_belief_update_trans_m": float(
                    np.linalg.norm(pose[:3, 3] - candidate_base[:3, 3])
                ),
                "sequence_belief_update_rot_deg": float(math.degrees(math.acos(rotation_cosine))),
                "sequence_belief_choice": hypothesis,
                "sequence_belief_probability": float(posterior[frame_index, hypothesis]),
                "sequence_belief_observability": float(output.observability[0, frame_index].cpu()),
                "sequence_belief_reset_probability": float(output.reset_probability[0, frame_index].cpu()),
                "sequence_belief_memory_write": float(output.memory_write[0, frame_index].cpu()),
                "sequence_belief_keyframe_similarity": float(
                    output.keyframe_similarity[0, frame_index, hypothesis].cpu()
                ),
                "sequence_belief_residual": float(output.residual[0, frame_index, hypothesis].cpu()),
                "split": "adapt"
                if str(args.adaptation_protocol) == "all_frames"
                else ("train" if frame_index < split else "val"),
                "variant": str(args.variant),
            }
        )
        rows.append(base)
        pose_dir = out_root / scene / "ob_in_cam"
        pose_dir.mkdir(parents=True, exist_ok=True)
        np.savetxt(pose_dir / f"{frame_id}.txt", pose, fmt="%.9f")
        # The posterior adapts on the fixed bank. Select the corresponding
        # bank member before the recurrent model's own continuous pose update.
        selected = out_root / "selected" / scene / "ob_in_cam"
        selected.mkdir(parents=True, exist_ok=True)
        np.savetxt(selected / f"{frame_id}.txt", candidate_base, fmt="%.9f")
    out_root.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_root / "sequence_correspondence_belief_predictions.jsonl", rows)
    write_jsonl(
        out_root / "sequence_split.jsonl",
        [
            {
                "scene": scene,
                "frame_id": frame_id,
                "frame_index": index,
                "split": "adapt"
                if str(args.adaptation_protocol) == "all_frames"
                else ("train" if index < split else "val"),
            }
            for index, (scene, frame_id, _rows) in enumerate(data["frames"])
        ],
    )
    checkpoint = {
        "state_dict": model.state_dict(),
        "feature_mean": torch.from_numpy(mean),
        "feature_std": torch.from_numpy(std),
        "anchors": torch.from_numpy(data["anchors"]),
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
    }
    torch.save(checkpoint, out_root / "sequence_correspondence_belief_mot.pt")
    summary = {
        "method": "surface_memory",
        "protocol": "single-recording contiguous-window training; correspondence consensus only; no GT pose or external teacher",
        "adaptation_protocol": str(args.adaptation_protocol),
        "checkpoint_selection": checkpoint_selection,
        "variant": str(args.variant),
        "scene": str(data["frames"][0][0]),
        "frames": frame_count,
        "train_frames": split,
        "val_frames": frame_count - split,
        "window": int(args.window),
        "hypotheses": int(args.hypotheses),
        "matches_per_hypothesis": int(args.max_matches),
        "memory_anchors": int(args.memory_anchors),
        "keyframe_slots": int(args.keyframe_slots),
        "use_keyframe_memory": bool(int(args.use_keyframe_memory)),
        "hypothesis_conditioned_memory": bool(int(args.hypothesis_conditioned_memory)),
        "use_canonical_memory": bool(int(args.use_canonical_memory)),
        "use_posterior_weighted_memory": bool(int(args.use_posterior_weighted_memory)),
        "use_memory_write_gate": bool(int(args.use_memory_write_gate)),
        "use_temporal_transport": bool(int(args.use_temporal_transport)),
        "use_reset": bool(int(args.use_reset)),
        "use_observability_temperature": bool(int(args.use_observability_temperature)),
        "use_anchor_transition": bool(int(args.use_anchor_transition)),
        "use_learned_transition_noise": bool(int(args.use_learned_transition_noise)),
        "best_val_loss": best_val if math.isfinite(best_val) else None,
        "elapsed_sec": float(time.perf_counter() - started),
        "peak_cuda_memory_mb": float(torch.cuda.max_memory_allocated() / (1024.0**2))
        if device.type == "cuda"
        else 0.0,
        "history": history,
        "prediction_root": str(out_root),
    }
    write_json(out_root / "sequence_correspondence_belief_summary.json", summary)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates_jsonl", type=Path, required=True)
    parser.add_argument("--match_pack_jsonl", type=Path, required=True)
    parser.add_argument(
        "--pairs_jsonl",
        type=Path,
        required=True,
    )
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--scene", default="")
    parser.add_argument("--variant", default="SequenceCorrespondenceBeliefMoT_v1")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--hypotheses", type=int, default=16)
    parser.add_argument("--max_matches", type=int, default=64)
    parser.add_argument("--memory_anchors", type=int, default=64)
    parser.add_argument("--window", type=int, default=8)
    parser.add_argument("--window_stride", type=int, default=4)
    parser.add_argument(
        "--adaptation_protocol", choices=["temporal_holdout", "all_frames"], default="temporal_holdout"
    )
    parser.add_argument("--train_fraction", type=float, default=0.7)
    parser.add_argument("--d_model", type=int, default=128)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--memory_momentum", type=float, default=0.95)
    parser.add_argument("--keyframe_slots", type=int, default=4)
    parser.add_argument("--use_keyframe_memory", type=int, default=0)
    parser.add_argument("--hypothesis_conditioned_memory", type=int, default=0)
    parser.add_argument("--use_canonical_memory", type=int, default=1)
    parser.add_argument("--use_posterior_weighted_memory", type=int, default=1)
    parser.add_argument("--use_memory_write_gate", type=int, default=1)
    parser.add_argument("--use_temporal_transport", type=int, default=1)
    parser.add_argument("--use_reset", type=int, default=1)
    parser.add_argument("--use_observability_temperature", type=int, default=1)
    parser.add_argument("--use_anchor_transition", type=int, default=1)
    parser.add_argument("--use_learned_transition_noise", type=int, default=1)
    parser.add_argument("--solve_scale", type=int, default=0)
    parser.add_argument("--scale_min", type=float, default=0.75)
    parser.add_argument("--scale_max", type=float, default=1.25)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--lr", type=float, default=2.0e-4)
    parser.add_argument("--weight_decay", type=float, default=1.0e-4)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--amp", type=int, default=1)
    parser.add_argument("--pseudo_temperature", type=float, default=0.08)
    parser.add_argument("--posterior_target_mode", choices=["pseudo", "selfsup"], default="pseudo")
    parser.add_argument("--posterior_weight", type=float, default=1.0)
    parser.add_argument("--residual_weight", type=float, default=2.0)
    parser.add_argument("--observability_weight", type=float, default=0.2)
    parser.add_argument("--memory_write_weight", type=float, default=0.1)
    parser.add_argument("--reset_weight", type=float, default=0.05)
    parser.add_argument("--temporal_path_weight", type=float, default=0.2)
    parser.add_argument("--posterior_entropy_weight", type=float, default=0.01)
    parser.add_argument("--write_target_threshold", type=float, default=0.55)
    parser.add_argument("--write_target_mode", choices=["threshold", "quality"], default="quality")
    parser.add_argument("--reset_target_threshold", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=29)
    parser.add_argument("--log_every", type=int, default=5)
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())

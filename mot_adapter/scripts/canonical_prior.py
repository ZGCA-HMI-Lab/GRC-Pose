#!/usr/bin/env python3
"""Score pose hypotheses against a canonical object-prior descriptor atlas.

Real RGB-D tokens are transformed into the object frame under each pose. Their
descriptors are compared with view-conditioned descriptors attached to nearby
canonical surface anchors. Unlike self-written video memory, this measurement
is tied to the object-prior coordinate frame and can therefore break canonical
orientation gauge modes. GT and external tracker poses are never read.
"""

from __future__ import annotations

import argparse
import json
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

from mot_adapter.scripts.multiobject_stageb_utils import read_jsonl, write_json, write_jsonl  # noqa: E402


def _groups(path: Path, scene: str, topk: int) -> list[tuple[str, list[dict[str, Any]]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in read_jsonl(path):
        if str(row.get("scene")) == scene and int(row.get("rank", 0)) < int(topk):
            grouped[str(row["frame_id"])].append(dict(row))
    out = []
    for frame_id, rows in grouped.items():
        rows.sort(key=lambda row: int(row.get("rank", 0)))
        out.append((frame_id, rows))
    out.sort(key=lambda item: int(item[1][0].get("frame_index", 0)))
    return out


def run(args: argparse.Namespace) -> dict[str, Any]:
    store = torch.load(args.store, map_location="cpu", weights_only=False)
    if str(store["scene"]) != str(args.scene):
        raise ValueError(f"store scene {store['scene']} != {args.scene}")
    device = torch.device(str(args.device))
    anchors = store["anchor_xyz"].to(device).float()
    anchor_normal = F.normalize(store["anchor_normal"].to(device).float(), dim=-1)
    atlas = F.normalize(store["atlas_descriptor"].to(device).float(), dim=-1)
    atlas_view = F.normalize(store["atlas_view_direction"].to(device).float(), dim=-1)
    atlas_valid = store["atlas_valid"].to(device).bool()
    template_rotation = store["template_rotation"].to(device).float()
    template_global = F.normalize(store["template_global_descriptor"].to(device).float(), dim=-1)
    if atlas.shape[1] == 0:
        raise RuntimeError("canonical prior scorer requires a rendered atlas store, not --scene_only_store")
    frames = {str(frame["frame_id"]): frame for frame in store["frames"]}
    groups = _groups(Path(args.candidates_jsonl), str(args.scene), int(args.topk))
    all_rows: list[dict[str, Any]] = []
    for frame_id, rows in groups:
        frame = frames.get(frame_id)
        if frame is None:
            raise ValueError(f"No atlas observations for frame {frame_id}")
        descriptor = F.normalize(frame["descriptor"].to(device).float(), dim=-1)
        points = frame["scene_xyz"].to(device).float()
        valid = frame["valid_depth"].to(device).bool() & torch.isfinite(points).all(-1)
        descriptor, points = descriptor[valid], points[valid]
        if not len(points):
            raise ValueError(f"No foreground depth at frame {frame_id}")
        frame_global = F.normalize(descriptor.mean(dim=0), dim=-1)
        if descriptor.shape[-1] != atlas.shape[-1]:
            raise ValueError(
                f"descriptor dim mismatch: scene={descriptor.shape[-1]} atlas={atlas.shape[-1]}"
            )
        poses = torch.as_tensor(
            np.stack([np.asarray(row["T_cam_obj"], dtype=np.float32).reshape(4, 4) for row in rows]),
            device=device,
            dtype=torch.float32,
        )
        diameter = float(
            rows[0].get("diameter_m", torch.linalg.norm(anchors.max(0).values - anchors.min(0).values))
        )
        radius = float(args.anchor_radius_frac) * diameter
        scored: list[dict[str, Any]] = []
        for start in range(0, len(rows), int(args.candidate_chunk)):
            stop = min(start + int(args.candidate_chunk), len(rows))
            T = poses[start:stop]
            rotation_delta = torch.einsum("kij,tij->kt", T[:, :3, :3], template_rotation)
            view_count = min(int(args.global_view_topk), int(template_rotation.shape[0]))
            nearest_views = torch.topk(rotation_delta, k=view_count, dim=-1).indices
            global_similarity = (
                torch.einsum("d,ktd->kt", frame_global, template_global[nearest_views]).max(dim=-1).values
            )
            object_points = torch.einsum(
                "kmi,kij->kmj",
                points[None, :, :] - T[:, None, :3, 3],
                T[:, :3, :3],
            )
            distance = torch.cdist(object_points.reshape(-1, 3), anchors).reshape(
                len(T), len(points), len(anchors)
            )
            nearest_distance, nearest_index = distance.min(dim=-1)
            anchor_desc = atlas[nearest_index]
            anchor_slot_valid = atlas_valid[nearest_index]
            camera_center = -torch.einsum("kji,kj->ki", T[:, :3, :3], T[:, :3, 3])
            current_view = F.normalize(camera_center[:, None, :] - anchors[nearest_index], dim=-1)
            slot_view = atlas_view[nearest_index]
            view_cosine = torch.einsum("kmd,kmvd->kmv", current_view, slot_view)
            anchor_front = torch.einsum("kmd,kmd->km", anchor_normal[nearest_index], current_view)
            similarity = torch.einsum("md,kmvd->kmv", descriptor, anchor_desc)
            slot_compatible = anchor_slot_valid & (view_cosine >= float(args.min_view_cosine))
            similarity = similarity + float(args.view_weight) * view_cosine
            similarity = similarity.masked_fill(~slot_compatible, -1.0e4)
            similarity = similarity.max(dim=-1).values
            keep = (
                (nearest_distance <= radius)
                & slot_compatible.any(dim=-1)
                & (anchor_front >= float(args.min_front_cosine))
            )
            for local in range(len(T)):
                values = similarity[local][keep[local]]
                distances = nearest_distance[local][keep[local]]
                if len(values):
                    k = max(1, int(round(float(args.top_fraction) * len(values))))
                    prior_similarity = float(torch.topk(values, k).values.mean())
                    coverage = float(len(values) / max(len(points), 1))
                    geometry = float(distances.mean() / max(radius, 1.0e-6))
                else:
                    prior_similarity, coverage, geometry = -1.0, 0.0, 1.0
                row = dict(rows[start + local])
                native = float(row.get("score", 0.0))
                score = (
                    float(args.prior_weight) * prior_similarity
                    + float(args.global_view_weight) * float(global_similarity[local])
                    + float(args.coverage_weight) * coverage
                    - float(args.geometry_weight) * geometry
                    + float(args.native_weight) * native
                )
                row.update(
                    {
                        "canonical_prior_similarity": prior_similarity,
                        "canonical_prior_coverage": coverage,
                        "canonical_prior_geometry": geometry,
                        "canonical_global_view_similarity": float(global_similarity[local]),
                        "native_score": native,
                        "canonical_prior_score": score,
                        "score": score,
                    }
                )
                scored.append(row)
        if bool(int(args.robust_rank_fusion)) and scored:

            def robust_z(key: str, default: float) -> np.ndarray:
                values = np.asarray([float(row.get(key, default)) for row in scored], dtype=np.float64)
                finite = np.isfinite(values)
                if not np.any(finite):
                    return np.zeros_like(values)
                median = float(np.median(values[finite]))
                mad = float(np.median(np.abs(values[finite] - median)))
                scale = max(1.4826 * mad, float(np.std(values[finite])), 1.0e-6)
                values = np.where(finite, values, median)
                return (values - median) / scale

            prior_z = robust_z("canonical_prior_score", -1.0)
            texture_z = robust_z("texture_l1_median", 1.0)
            depth_z = robust_z("depth_abs_norm_median", 1.0)
            similarity_z = robust_z("sim_mean", 0.0)
            inlier_z = robust_z("inlier_ratio", 0.0)
            mask_z = robust_z("mask_f1", 0.0)
            fused = (
                float(args.fusion_prior_weight) * prior_z
                - float(args.fusion_texture_weight) * texture_z
                - float(args.fusion_depth_weight) * depth_z
                + float(args.fusion_similarity_weight) * similarity_z
                + float(args.fusion_inlier_weight) * inlier_z
                + float(args.fusion_mask_weight) * mask_z
            )
            for row, value in zip(scored, fused.tolist()):
                row["canonical_prior_score_raw"] = float(row["canonical_prior_score"])
                row["robust_measurement_score"] = float(value)
                row["score"] = float(value)
        scored.sort(key=lambda row: float(row["score"]), reverse=True)
        for rank, row in enumerate(scored):
            row["rank"] = rank
        all_rows.extend(scored)
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_root / "canonical_prior_candidates_all.jsonl", all_rows)
    summary = {
        "method": "canonical_prior",
        "protocol": "teacher-free canonical object-prior descriptor likelihood; no GT/external poses read",
        "scene": str(args.scene),
        "frames": len({str(row["frame_id"]) for row in all_rows}),
        "rows": len(all_rows),
        "atlas_anchors": int(atlas.shape[0]),
        "atlas_slots": int(atlas.shape[1]),
        "descriptor_dim": int(atlas.shape[2]),
    }
    write_json(out_root / "canonical_prior_summary.json", summary)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--candidates_jsonl", type=Path, required=True)
    parser.add_argument("--out_root", type=Path, required=True)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--topk", type=int, default=2000)
    parser.add_argument("--candidate_chunk", type=int, default=4)
    parser.add_argument("--anchor_radius_frac", type=float, default=0.15)
    parser.add_argument("--top_fraction", type=float, default=0.5)
    parser.add_argument("--prior_weight", type=float, default=1.0)
    parser.add_argument("--coverage_weight", type=float, default=0.2)
    parser.add_argument("--geometry_weight", type=float, default=0.1)
    parser.add_argument("--native_weight", type=float, default=0.02)
    parser.add_argument("--view_weight", type=float, default=0.15)
    parser.add_argument("--min_view_cosine", type=float, default=-0.25)
    parser.add_argument("--min_front_cosine", type=float, default=-0.10)
    parser.add_argument("--global_view_weight", type=float, default=0.5)
    parser.add_argument("--global_view_topk", type=int, default=4)
    parser.add_argument("--robust_rank_fusion", type=int, default=0)
    parser.add_argument("--fusion_prior_weight", type=float, default=0.25)
    parser.add_argument("--fusion_texture_weight", type=float, default=0.75)
    parser.add_argument("--fusion_depth_weight", type=float, default=0.35)
    parser.add_argument("--fusion_similarity_weight", type=float, default=0.20)
    parser.add_argument("--fusion_inlier_weight", type=float, default=0.20)
    parser.add_argument("--fusion_mask_weight", type=float, default=0.10)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())

#!/usr/bin/env python3
"""Fuse learned and geometric pose subspaces without reading ground truth."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _components(pose: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    block = pose[:3, :3]
    scale = float(max(abs(np.linalg.det(block)), 1e-12) ** (1.0 / 3.0))
    rotation = block / scale
    u, _, vh = np.linalg.svd(rotation)
    rotation = u @ vh
    if np.linalg.det(rotation) < 0:
        u[:, -1] *= -1
        rotation = u @ vh
    return scale, rotation, pose[:3, 3].copy()


def _project_rotation(matrix: np.ndarray) -> np.ndarray:
    u, _, vh = np.linalg.svd(matrix)
    rotation = u @ vh
    if np.linalg.det(rotation) < 0:
        u[:, -1] *= -1
        rotation = u @ vh
    return rotation


def _rotation_angle_deg(lhs: np.ndarray, rhs: np.ndarray) -> float:
    delta = lhs @ rhs.T
    cosine = float(np.clip((np.trace(delta) - 1.0) * 0.5, -1.0, 1.0))
    return float(np.degrees(np.arccos(cosine)))


def _support_contained_weight(
    weight: float, parent_support_angle: float, maximum_parent_support_deg: float
) -> float:
    if float(maximum_parent_support_deg) >= 0.0 and float(parent_support_angle) > float(
        maximum_parent_support_deg
    ):
        return 0.0
    return float(weight)


def _metadata(root: Path | None, scenes: list[str]) -> dict[tuple[str, str], dict]:
    if root is None:
        return {}
    rows = {}
    for scene in scenes:
        path = root / scene / "sequence_predictions_all.jsonl"
        if not path.is_file():
            continue
        for line in path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                rows[(scene, str(row["frame_id"]))] = row
    return rows


def _rotation_weight(mode: str, row: dict | None) -> float:
    if mode == "full":
        return 1.0
    if row is None:
        return 0.0
    applied = float(row.get("solver_coupled_mot_applied", 0.0))
    if mode == "solver_child":
        return applied
    observability = float(row.get("solver_coupled_observability", 0.0))
    if mode == "observability":
        return applied * float(np.clip(observability, 0.0, 1.0))
    entropy = float(row.get("solver_coupled_match_entropy", 1.0))
    if mode == "sqrt_information":
        return applied * float(np.sqrt(np.clip(observability * (1.0 - entropy), 0.0, 1.0)))
    if mode == "mot_information":
        return float(np.clip(row.get("mot_information_weight", 0.0), 0.0, 1.0))
    if mode == "mot_observability":
        return float(np.clip(row.get("mot_observability", 0.0), 0.0, 1.0))
    if mode == "mot_entropy":
        return float(np.clip(1.0 - row.get("mot_posterior_entropy", 1.0), 0.0, 1.0))
    raise ValueError(mode)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent_root", type=Path, required=True)
    parser.add_argument("--update_root", type=Path, required=True)
    parser.add_argument("--out_root", type=Path, required=True)
    parser.add_argument("--scenes", nargs="+", required=True)
    parser.add_argument("--rotation_source", choices=("parent", "update"), default="update")
    parser.add_argument("--translation_source", choices=("parent", "update"), default="parent")
    parser.add_argument("--scale_source", choices=("parent", "update"), default="parent")
    parser.add_argument("--metadata_root", type=Path)
    parser.add_argument(
        "--rotation_weight_mode",
        choices=(
            "full",
            "solver_child",
            "observability",
            "sqrt_information",
            "mot_information",
            "mot_observability",
            "mot_entropy",
            "mot_trust_region",
        ),
        default="full",
    )
    parser.add_argument("--minimum_rotation_trust_deg", type=float, default=0.0)
    parser.add_argument("--maximum_parent_support_deg", type=float, default=-1.0)
    parser.add_argument("--missing_update_mode", choices=("parent", "skip"), default="parent")
    args = parser.parse_args()

    rows = []
    metadata = _metadata(args.metadata_root, args.scenes)
    for scene in args.scenes:
        parent_dir = args.parent_root / scene / "ob_in_cam"
        update_dir = args.update_root / scene / "ob_in_cam"
        out_dir = args.out_root / scene / "ob_in_cam"
        out_dir.mkdir(parents=True, exist_ok=True)
        for parent_path in sorted(parent_dir.glob("*.txt")):
            update_path = update_dir / parent_path.name
            if not update_path.is_file():
                if args.missing_update_mode == "skip":
                    continue
                parent = np.loadtxt(parent_path, dtype=np.float64).reshape(4, 4)
                np.savetxt(out_dir / parent_path.name, parent, fmt="%.9f")
                rows.append(
                    {
                        "scene": scene,
                        "frame_id": parent_path.stem,
                        "rotation_weight": 0.0,
                        "missing_update": True,
                    }
                )
                continue
            parent = np.loadtxt(parent_path, dtype=np.float64).reshape(4, 4)
            update = np.loadtxt(update_path, dtype=np.float64).reshape(4, 4)
            ps, pr, pt = _components(parent)
            us, ur, ut = _components(update)
            scale = us if args.scale_source == "update" else ps
            if args.rotation_source == "update":
                row = metadata.get((scene, parent_path.stem))
                update_angle = _rotation_angle_deg(ur, pr)
                if args.rotation_weight_mode == "mot_trust_region":
                    information = _rotation_weight("mot_information", row)
                    trust_angle = max(float((row or {}).get("mot_rotation_trust_deg", 0.0)), 0.0)
                    parent_support_angle = max(float((row or {}).get("mot_parent_support_deg", 0.0)), 0.0)
                    support_outside = float(
                        args.maximum_parent_support_deg
                    ) >= 0.0 and parent_support_angle > float(args.maximum_parent_support_deg)
                    if trust_angle < float(args.minimum_rotation_trust_deg) or support_outside:
                        trust_fraction = 0.0
                        weight = 0.0
                    else:
                        trust_fraction = min(1.0, trust_angle / max(update_angle, 1e-8))
                        weight = information * trust_fraction
                else:
                    row = metadata.get((scene, parent_path.stem))
                    parent_support_angle = max(float((row or {}).get("mot_parent_support_deg", 0.0)), 0.0)
                    trust_angle = 0.0
                    trust_fraction = 1.0
                    weight = _rotation_weight(args.rotation_weight_mode, row)
                    contained_weight = _support_contained_weight(
                        weight, parent_support_angle, float(args.maximum_parent_support_deg)
                    )
                    if contained_weight == 0.0 and weight != 0.0:
                        trust_fraction = 0.0
                    weight = contained_weight
                rotation = _project_rotation((1.0 - weight) * pr + weight * ur)
            else:
                weight = 0.0
                update_angle = 0.0
                trust_angle = 0.0
                parent_support_angle = 0.0
                trust_fraction = 0.0
                rotation = pr
            translation = ut if args.translation_source == "update" else pt
            fused = np.eye(4, dtype=np.float64)
            fused[:3, :3] = scale * rotation
            fused[:3, 3] = translation
            np.savetxt(out_dir / parent_path.name, fused, fmt="%.9f")
            rows.append(
                {
                    "scene": scene,
                    "frame_id": parent_path.stem,
                    "rotation_weight": weight,
                    "rotation_update_deg": update_angle,
                    "rotation_trust_deg": trust_angle,
                    "parent_support_deg": parent_support_angle,
                    "trust_fraction": trust_fraction,
                }
            )
    args.out_root.mkdir(parents=True, exist_ok=True)
    summary = {
        "method": "fuse_standard_video_pose_subspaces",
        "protocol": "GT-free block-selective pose fusion; parent and learned update only",
        "parent_root": str(args.parent_root),
        "update_root": str(args.update_root),
        "rotation_source": args.rotation_source,
        "translation_source": args.translation_source,
        "scale_source": args.scale_source,
        "rotation_weight_mode": args.rotation_weight_mode,
        "minimum_rotation_trust_deg": float(args.minimum_rotation_trust_deg),
        "maximum_parent_support_deg": float(args.maximum_parent_support_deg),
        "missing_update_mode": args.missing_update_mode,
        "missing_update_rows": sum(bool(row.get("missing_update")) for row in rows),
        "rotation_weight_mean": float(np.mean([row["rotation_weight"] for row in rows])) if rows else 0.0,
        "rotation_update_deg_mean": float(np.mean([row.get("rotation_update_deg", 0.0) for row in rows]))
        if rows
        else 0.0,
        "rotation_trust_deg_mean": float(np.mean([row.get("rotation_trust_deg", 0.0) for row in rows]))
        if rows
        else 0.0,
        "parent_support_deg_mean": float(np.mean([row.get("parent_support_deg", 0.0) for row in rows]))
        if rows
        else 0.0,
        "trust_fraction_mean": float(np.mean([row.get("trust_fraction", 0.0) for row in rows]))
        if rows
        else 0.0,
        "rows": len(rows),
    }
    (args.out_root / "subspace_fusion_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Build one canonical object-atlas and scene-token store for a video.

The store is candidate independent. Rendered object patches are lifted to
canonical surface anchors, while real-image patches are lifted to camera-frame
scene points. No pose hypotheses, tracker predictions, or ground-truth poses
are consumed. DINO is executed once; subsequent MoT training stays on GPU.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import trimesh
from scipy.spatial import cKDTree

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mot_adapter.scripts.dinov3_utils import _load_dino_model  # noqa: E402
from mot_adapter.scripts.multiobject_stageb_utils import read_jsonl, write_json  # noqa: E402
from mot_adapter.scripts.rendering import (  # noqa: E402
    _bbox,
    _cv_to_gl,
    _expand_square,
    _load_pyrender,
    _masked_crop,
    _object_point_from_template_depth,
    _pose_template,
)
from mot_adapter.scripts.geocorr import (  # noqa: E402
    _crop_to_full_xy,
    _dino_feat,
    _downsample_mask,
    _patch_centers,
)
from mot_adapter.scripts.geometry import (  # noqa: E402
    _load_pairs,
    _parse_floats,
    _rotation_bank,
)


def _load_mesh(path: Path) -> trimesh.Trimesh:
    mesh = trimesh.load(str(path), force="mesh", process=False)
    if hasattr(mesh, "geometry"):
        mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))
    return mesh


def _sample_anchors(
    mesh: trimesh.Trimesh, count: int, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xyz, face = trimesh.sample.sample_surface(mesh, int(count) * 4, seed=int(seed))
    xyz = np.asarray(xyz, dtype=np.float32)
    # Farthest-point sampling avoids spending most atlas capacity on large flat faces.
    selected = np.zeros(int(count), dtype=np.int64)
    selected[0] = int(np.argmax(np.linalg.norm(xyz - xyz.mean(0, keepdims=True), axis=1)))
    distance = np.full(len(xyz), np.inf, dtype=np.float64)
    for index in range(1, int(count)):
        distance = np.minimum(distance, np.square(xyz - xyz[selected[index - 1]]).sum(1))
        selected[index] = int(np.argmax(distance))
    xyz = xyz[selected]
    face = np.asarray(face, dtype=np.int64)[selected]
    normal = np.asarray(mesh.face_normals, dtype=np.float32)[face]
    vertices = np.asarray(mesh.vertices, dtype=np.float32)
    try:
        colors = np.asarray(mesh.visual.to_color().vertex_colors[:, :3], dtype=np.float32) / 255.0
        color = colors[cKDTree(vertices).query(xyz, k=1)[1]]
    except Exception:
        color = np.full((len(xyz), 3), 0.5, dtype=np.float32)
    return xyz, normal, color


def _render_atlas_observations(
    pair: dict[str, Any],
    mesh: trimesh.Trimesh,
    anchors: np.ndarray,
    model: torch.nn.Module,
    device: torch.device,
    args: argparse.Namespace,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    pyrender, _ = _load_pyrender()
    rotations = _rotation_bank(
        _parse_floats(args.yaws), _parse_floats(args.pitches), _parse_floats(args.rolls)
    )
    size = int(args.render_size)
    K = np.asarray(
        [
            [float(args.render_fx), 0.0, size * 0.5],
            [0.0, float(args.render_fx), size * 0.5],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    renderer = pyrender.OffscreenRenderer(size, size)
    scene = pyrender.Scene(bg_color=[255, 255, 255, 0], ambient_light=[0.85, 0.85, 0.85])
    mesh_node = scene.add(pyrender.Mesh.from_trimesh(mesh, smooth=False), pose=np.eye(4))
    scene.add(
        pyrender.IntrinsicsCamera(
            fx=float(args.render_fx),
            fy=float(args.render_fx),
            cx=size * 0.5,
            cy=size * 0.5,
            znear=0.01,
            zfar=10.0,
        ),
        pose=np.eye(4),
    )
    scene.add(pyrender.DirectionalLight(color=np.ones(3), intensity=2.5), pose=np.eye(4))
    mesh_xyz = np.asarray(mesh.vertices, dtype=np.float64)
    rendered: list[np.ndarray] = []
    depths: list[np.ndarray] = []
    poses: list[np.ndarray] = []
    for rotation, _name in rotations:
        pose = _pose_template(rotation, mesh_xyz, size, float(args.render_fill_frac), float(args.render_fx))
        scene.set_pose(mesh_node, pose=_cv_to_gl() @ pose)
        color, depth = renderer.render(scene)
        rendered.append(color[:, :, :3].astype(np.uint8))
        depths.append(depth.astype(np.float32))
        poses.append(pose)
    renderer.delete()

    observations: dict[int, list[tuple[np.ndarray, np.ndarray, float]]] = defaultdict(list)
    template_rows: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    anchor_tree = cKDTree(anchors)
    for start in range(0, len(rendered), int(args.dino_batch)):
        images = rendered[start : start + int(args.dino_batch)]
        feature = _dino_feat(
            model,
            images,
            size,
            device,
            layers=int(args.dino_layers),
            pool=str(args.dino_pool),
        )
        _, channels, gh, gw = feature.shape
        centers = _patch_centers(size, gh, gw)
        for local_index in range(len(images)):
            depth = depths[start + local_index]
            pose = poses[start + local_index]
            mask = _downsample_mask((depth > 1.0e-6).astype(np.uint8), gh, gw).reshape(-1)
            descriptor = feature[local_index].permute(1, 2, 0).reshape(-1, channels).float().cpu().numpy()
            camera_center = -pose[:3, :3].T @ pose[:3, 3]
            template_points: list[np.ndarray] = []
            template_descriptors: list[np.ndarray] = []
            for patch_index in np.nonzero(mask)[0]:
                point = _object_point_from_template_depth(tuple(centers[patch_index]), depth, pose, K)
                if point is None:
                    continue
                distance, anchor_index = anchor_tree.query(point, k=1)
                view = camera_center - anchors[int(anchor_index)]
                view /= max(float(np.linalg.norm(view)), 1.0e-8)
                observations[int(anchor_index)].append(
                    (descriptor[patch_index], view.astype(np.float32), float(distance))
                )
                template_points.append(point.astype(np.float32))
                template_descriptors.append(descriptor[patch_index].astype(np.float32))
            if template_points:
                points = np.stack(template_points)
                descriptors = np.stack(template_descriptors)
                token_count = min(int(args.template_tokens), len(points))
                selected = np.zeros(token_count, dtype=np.int64)
                selected[0] = int(np.argmax(np.linalg.norm(points - points.mean(0, keepdims=True), axis=1)))
                distance = np.full(len(points), np.inf, dtype=np.float64)
                for token_index in range(1, token_count):
                    distance = np.minimum(
                        distance, np.square(points - points[selected[token_index - 1]]).sum(1)
                    )
                    selected[token_index] = int(np.argmax(distance))
                template_rows.append(
                    (points[selected], descriptors[selected], pose[:3, :3].astype(np.float32))
                )

    observed_ids = np.asarray(sorted(observations), dtype=np.int64)
    if len(observed_ids) == 0:
        raise RuntimeError(f"no rendered atlas observations for {pair['scene']}")
    descriptor_dim = int(next(iter(observations.values()))[0][0].shape[0])
    slots = int(args.descriptor_slots)
    descriptor = np.zeros((len(anchors), slots, descriptor_dim), dtype=np.float32)
    view_direction = np.zeros((len(anchors), slots, 3), dtype=np.float32)
    valid = np.zeros((len(anchors), slots), dtype=bool)
    observed_tree = cKDTree(anchors[observed_ids])
    for anchor_index in range(len(anchors)):
        source_index = anchor_index
        if source_index not in observations:
            source_index = int(observed_ids[int(observed_tree.query(anchors[anchor_index], k=1)[1])])
        candidates = sorted(observations[source_index], key=lambda item: item[2])
        chosen: list[int] = []
        if candidates:
            chosen.append(0)
        while len(chosen) < min(slots, len(candidates)):
            remaining = [index for index in range(len(candidates)) if index not in chosen]
            next_index = max(
                remaining,
                key=lambda index: min(
                    1.0 - float(np.dot(candidates[index][1], candidates[j][1])) for j in chosen
                ),
            )
            chosen.append(next_index)
        for slot, candidate_index in enumerate(chosen):
            descriptor[anchor_index, slot] = candidates[candidate_index][0]
            view_direction[anchor_index, slot] = candidates[candidate_index][1]
            valid[anchor_index, slot] = True
    template_count = len(template_rows)
    template_tokens = int(args.template_tokens)
    template_descriptor = np.zeros((template_count, template_tokens, descriptor_dim), dtype=np.float32)
    template_object_xyz = np.zeros((template_count, template_tokens, 3), dtype=np.float32)
    template_valid = np.zeros((template_count, template_tokens), dtype=bool)
    template_rotation = np.zeros((template_count, 3, 3), dtype=np.float32)
    template_global_descriptor = np.zeros((template_count, descriptor_dim), dtype=np.float32)
    for template_index, (points, descriptors, rotation) in enumerate(template_rows):
        n = min(template_tokens, len(points))
        template_descriptor[template_index, :n] = descriptors[:n]
        template_object_xyz[template_index, :n] = points[:n]
        template_valid[template_index, :n] = True
        template_rotation[template_index] = rotation
        global_descriptor = descriptors[:n].mean(0)
        template_global_descriptor[template_index] = global_descriptor / max(
            float(np.linalg.norm(global_descriptor)), 1.0e-8
        )
    template_memory = {
        "descriptor": template_descriptor,
        "object_xyz": template_object_xyz,
        "valid": template_valid,
        "rotation": template_rotation,
        "global_descriptor": template_global_descriptor,
    }
    return descriptor, view_direction, valid, template_memory


def _scene_frame_tokens(
    scene_dir: Path,
    frame_id: str,
    K: np.ndarray,
    model: torch.nn.Module,
    device: torch.device,
    args: argparse.Namespace,
) -> dict[str, Any] | None:
    rgb_bgr = cv2.imread(str(scene_dir / "rgb" / f"{frame_id}.png"), cv2.IMREAD_COLOR)
    mask = cv2.imread(str(scene_dir / "masks" / f"{frame_id}.png"), cv2.IMREAD_GRAYSCALE)
    depth = cv2.imread(str(scene_dir / "depth" / f"{frame_id}.png"), cv2.IMREAD_UNCHANGED)
    if rgb_bgr is None or mask is None or depth is None:
        return None
    mask = mask > 0
    box = _bbox(mask.astype(np.uint8))
    if box is None:
        return None
    box = _expand_square(box, mask.shape, float(args.crop_expand))
    crop, crop_mask = _masked_crop(rgb_bgr, mask.astype(np.uint8), box, int(args.image_size))
    feature = _dino_feat(
        model,
        [crop],
        int(args.image_size),
        device,
        layers=int(args.dino_layers),
        pool=str(args.dino_pool),
    )[0]
    channels, gh, gw = feature.shape
    patch_mask = _downsample_mask(crop_mask, gh, gw).reshape(-1)
    descriptor = feature.permute(1, 2, 0).reshape(-1, channels).float().cpu().numpy()
    uv = _crop_to_full_xy(_patch_centers(int(args.image_size), gh, gw), box, int(args.image_size))
    keep = np.nonzero(patch_mask)[0]
    descriptor = descriptor[keep]
    uv = uv[keep]
    scene_xyz = np.full((len(keep), 3), np.nan, dtype=np.float32)
    depth_float = depth.astype(np.float32) / float(args.depth_scale)
    for index, (u, v) in enumerate(uv):
        x = int(np.clip(round(float(u)), 0, depth.shape[1] - 1))
        y = int(np.clip(round(float(v)), 0, depth.shape[0] - 1))
        z = float(depth_float[y, x])
        if math.isfinite(z) and z > 1.0e-6:
            scene_xyz[index] = np.asarray(
                [(float(u) - K[0, 2]) * z / K[0, 0], (float(v) - K[1, 2]) * z / K[1, 1], z],
                dtype=np.float32,
            )
    valid_depth = np.isfinite(scene_xyz).all(1)
    return {
        "frame_id": str(frame_id),
        "descriptor": torch.from_numpy(descriptor),
        "uv": torch.from_numpy(uv.astype(np.float32)),
        "scene_xyz": torch.from_numpy(scene_xyz),
        "valid_depth": torch.from_numpy(valid_depth),
        "image_size": tuple(int(value) for value in mask.shape),
    }


def build(args: argparse.Namespace) -> dict[str, Any]:
    torch.manual_seed(args.seed)
    cv2.setRNGSeed(args.seed)
    pair_rows = _load_pairs(Path(args.pairs_jsonl), {str(args.scene)}, set(), 0, 1)
    if len(pair_rows) != 1:
        raise RuntimeError(f"expected one pair for scene={args.scene!r}, got {len(pair_rows)}")
    pair = pair_rows[0]
    device = torch.device(str(args.device))
    model = _load_dino_model(str(args.dino_repo), str(args.dino_model), device, str(args.dino_weights))
    mesh = _load_mesh(Path(str(pair["mesh_obj"])))
    anchor_xyz, anchor_normal, anchor_color = _sample_anchors(
        mesh, int(args.object_anchors), int(args.seed)
    )
    if bool(args.scene_only_store):
        descriptor = view_direction = descriptor_valid = template_memory = None
    else:
        descriptor, view_direction, descriptor_valid, template_memory = _render_atlas_observations(
            pair, mesh, anchor_xyz, model, device, args
        )
    scene_dir = Path(str(pair["scene_dir"]))
    K = np.loadtxt(str(pair["cam_K"]), dtype=np.float64).reshape(3, 3)
    if args.frame_manifest:
        manifest = [
            row for row in read_jsonl(Path(args.frame_manifest)) if str(row["scene"]) == str(args.scene)
        ]
        frame_ids = [str(row["frame_id"]) for row in manifest]
    else:
        frame_map = json.loads(Path(str(pair["frame_map"])).read_text())
        ordered = sorted(frame_map.items(), key=lambda item: int(item[1].get("frame_idx", 0)))
        frame_ids = [str(frame_id) for frame_id, _ in ordered][:: max(int(args.frame_stride), 1)]
        if int(args.max_frames) > 0:
            frame_ids = frame_ids[: int(args.max_frames)]
    frames = []
    skipped = []
    for index, frame_id in enumerate(frame_ids):
        frame = _scene_frame_tokens(scene_dir, frame_id, K, model, device, args)
        if frame is None:
            skipped.append(frame_id)
            continue
        frame["frame_index"] = index
        frames.append(frame)
        if int(args.progress_every) > 0 and len(frames) % int(args.progress_every) == 0:
            print(json.dumps({"scene": args.scene, "frames": len(frames)}, sort_keys=True), flush=True)
    if not frames:
        raise RuntimeError(f"no valid scene-token frames for scene={args.scene!r}")
    if bool(args.scene_only_store):
        descriptor_dim = int(frames[0]["descriptor"].shape[-1])
        descriptor = np.empty((len(anchor_xyz), 0, descriptor_dim), dtype=np.float32)
        view_direction = np.empty((len(anchor_xyz), 0, 3), dtype=np.float32)
        descriptor_valid = np.empty((len(anchor_xyz), 0), dtype=np.bool_)
        template_memory = {
            "descriptor": np.empty((0, 0, descriptor_dim), dtype=np.float32),
            "object_xyz": np.empty((0, 0, 3), dtype=np.float32),
            "valid": np.empty((0, 0), dtype=np.bool_),
            "rotation": np.empty((0, 3, 3), dtype=np.float32),
            "global_descriptor": np.empty((0, descriptor_dim), dtype=np.float32),
        }
    store = {
        "protocol": (
            "candidate-independent object anchors + real scene patch tokens; no pose/teacher inputs"
            if bool(args.scene_only_store)
            else "candidate-independent canonical DINO atlas + real scene patch tokens; no pose/teacher inputs"
        ),
        "scene": str(args.scene),
        "pair": pair,
        "cam_K": torch.from_numpy(K.astype(np.float32)),
        "anchor_xyz": torch.from_numpy(anchor_xyz),
        "anchor_normal": torch.from_numpy(anchor_normal),
        "anchor_color": torch.from_numpy(anchor_color),
        "atlas_descriptor": torch.from_numpy(descriptor),
        "atlas_view_direction": torch.from_numpy(view_direction),
        "atlas_valid": torch.from_numpy(descriptor_valid),
        "template_descriptor": torch.from_numpy(template_memory["descriptor"]),
        "template_object_xyz": torch.from_numpy(template_memory["object_xyz"]),
        "template_valid": torch.from_numpy(template_memory["valid"]),
        "template_rotation": torch.from_numpy(template_memory["rotation"]),
        "template_global_descriptor": torch.from_numpy(template_memory["global_descriptor"]),
        "frames": frames,
        "config": vars(args),
    }
    out_file = Path(args.out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    torch.save(store, out_file)
    summary = {
        "method": "surface_atlas",
        "protocol": store["protocol"],
        "scene": str(args.scene),
        "out_file": str(out_file),
        "object_anchors": int(len(anchor_xyz)),
        "descriptor_slots": int(descriptor.shape[1]),
        "descriptor_dim": int(descriptor.shape[2]),
        "templates": int(template_memory["descriptor"].shape[0]),
        "template_tokens": int(template_memory["descriptor"].shape[1]),
        "frames": int(len(frames)),
        "skipped_frames": skipped,
        "scene_tokens_mean": float(np.mean([len(frame["descriptor"]) for frame in frames]))
        if frames
        else 0.0,
        "scene_depth_valid_mean": float(
            np.mean([float(frame["valid_depth"].float().mean()) for frame in frames])
        )
        if frames
        else 0.0,
    }
    write_json(out_file.with_suffix(".summary.json"), summary)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pairs_jsonl",
        type=Path,
        required=True,
    )
    parser.add_argument("--scene", required=True)
    parser.add_argument("--out_file", type=Path, required=True)
    parser.add_argument("--frame_manifest", type=Path)
    parser.add_argument("--frame_stride", type=int, default=20)
    parser.add_argument("--max_frames", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dino_repo", default="third_party/dinov3")
    parser.add_argument("--dino_model", default="dinov3_vitb16")
    parser.add_argument("--dino_weights", default="checkpoints/dinov3/model.safetensors")
    parser.add_argument("--dino_layers", type=int, default=4)
    parser.add_argument("--dino_pool", choices=["last", "mean", "concat"], default="concat")
    parser.add_argument("--dino_batch", type=int, default=24)
    parser.add_argument("--object_anchors", type=int, default=512)
    parser.add_argument("--descriptor_slots", type=int, default=4)
    parser.add_argument(
        "--scene_only_store",
        action="store_true",
        help="Skip rendered template/atlas DINO encoding when downstream only needs object anchors and real-frame tokens.",
    )
    parser.add_argument("--template_tokens", type=int, default=128)
    parser.add_argument("--render_size", type=int, default=384)
    parser.add_argument("--render_fx", type=float, default=520.0)
    parser.add_argument("--render_fill_frac", type=float, default=0.82)
    parser.add_argument("--image_size", type=int, default=512)
    parser.add_argument("--crop_expand", type=float, default=1.35)
    parser.add_argument("--depth_scale", type=float, default=1000.0)
    parser.add_argument("--yaws", default="0,30,60,90,120,150,180,210,240,270,300,330")
    parser.add_argument("--pitches", default="-60,-30,0,30,60")
    parser.add_argument("--rolls", default="0,90,180,270")
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--progress_every", type=int, default=10)
    return parser.parse_args()


if __name__ == "__main__":
    build(parse_args())

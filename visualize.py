"""Export the current recording's camera-space predictions to the bundled WebGL viewer."""

import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import shutil

import cv2
import numpy as np
import trimesh


def export(output: Path, scene: Path | None = None):
    pair = json.loads((output / "pairs.jsonl").read_text())
    info = json.loads((output / "mot/grc_pose_summary.json").read_text())
    name = pair["scene"]
    source = scene or Path(pair["scene_dir"])
    if not source.is_dir():
        raise FileNotFoundError("Pass --scene PATH to the corresponding input directory")
    tracks = {"GRC-Pose": "grc_pose_fused", "Geometry only": "geometric_parent"}
    if info.get("surface_memory_command"):
        tracks["Memory selection"] = "surface_memory/selected"
    frame_ids = [
        json.loads(line)["frame_id"]
        for line in (output / "mot/geometric_parent/geometric_parent_predictions.jsonl")
        .read_text()
        .splitlines()
    ]
    ids = [frame_ids[i] for i in np.linspace(0, len(frame_ids) - 1, min(len(frame_ids), 32), dtype=int)]
    trajectories = {}
    for title, folder in tracks.items():
        pose_dir = output / "mot" / folder / name / "ob_in_cam"
        matrices = np.stack([np.loadtxt(pose_dir / f"{fid}.txt") for fid in ids])
        if matrices.shape != (len(ids), 4, 4) or not np.isfinite(matrices).all():
            raise ValueError(f"Invalid pose matrices in {pose_dir}")
        trajectories[title] = matrices
    poses = trajectories["GRC-Pose"]
    mesh = trimesh.load(source / "mesh.ply", force="mesh", process=False)
    K = np.loadtxt(source / "cam_K.txt")
    root = output / "viewer"
    shutil.copytree(
        Path(__file__).parent / "grc-pose-site/interactive-3d/web", root / "web", dirs_exist_ok=True
    )
    data = root / "visualization/web"
    case = data / "cases" / name
    case.mkdir(parents=True, exist_ok=True)
    n = len(ids)
    cols = min(n, 6)
    rows = (n + cols - 1) // cols
    thumbnails = []
    clouds, colors = [], []
    rng = np.random.default_rng(41)
    for i, fid in enumerate(ids):
        img = cv2.imread(str(source / "rgb" / f"{fid}.png"))
        mask = cv2.imread(str(source / "masks" / f"{fid}.png"), 0)
        depth = cv2.imread(str(source / "depth" / f"{fid}.png"), -1).astype(np.float32) / 1000
        # Keep valid background across the full image so the viewer retains
        # the reconstructed room and workspace around the tracked object.
        v, u = np.nonzero((depth > 0) & (mask == 0))
        z = depth[v, u]
        xyz = np.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z], axis=-1)
        if len(z) == 0:
            raise ValueError(f"No background depth in frame {fid}")
        keep = rng.choice(len(z), min(75000, len(z)), replace=False)
        clouds.append(xyz[keep])
        colors.append(img[v[keep], u[keep], ::-1])
        h, w = img.shape[:2]
        scale = 384 / max(h, w)
        thumb = cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
        thumbnails.append(thumb)
    th, tw = thumb.shape[:2]
    atlas = np.zeros((rows * th, cols * tw, 3), np.uint8)
    for i, thumb in enumerate(thumbnails):
        x, y = (i % cols) * tw, (i // cols) * th
        atlas[y : y + th, x : x + tw] = thumb
    cv2.imwrite(str(case / "rgb.webp"), atlas)
    capacity = max(map(len, clouds))
    low, high = np.min(np.vstack(clouds), axis=0), np.max(np.vstack(clouds), axis=0)
    xyz = np.zeros((n, capacity, 3), dtype="<u2")
    rgb = np.zeros_like(xyz, dtype=np.uint8)
    for i, cloud in enumerate(clouds):
        xyz[i, : len(cloud)] = np.rint(65535 * (cloud - low) / np.maximum(high - low, 1e-9))
        rgb[i, : len(cloud)] = colors[i]

    def save(filename, array, dtype):
        np.asarray(array, dtype=dtype).tofile(case / filename)
        return filename

    obj = dict(
        name=name,
        vertex_count=len(mesh.vertices),
        face_count=len(mesh.faces),
        vertices=save("vertices.f32", mesh.vertices, "<f4"),
        faces=save("faces.u32", mesh.faces, "<u4"),
        rgb=save("colors.u8", np.tile([16, 198, 175], (len(mesh.vertices), 1)), "u1"),
        poses="grc_pose_fused.f32",
        trajectories={
            title: save(f"{Path(tracks[title]).name}.f32", p, "<f4") for title, p in trajectories.items()
        },
        valid=save("valid.u8", np.ones(n), "u1"),
    )
    meta = dict(
        id=name,
        objects=[name],
        objects_data=[obj],
        frame_count=n,
        frame_indices=list(map(int, ids)),
        point_capacity=capacity,
        scene_counts=list(map(len, clouds)),
        scene_bounds_min=low.tolist(),
        scene_bounds_max=high.tolist(),
        scene_xyz=save("xyz.u16", xyz, "<u2"),
        scene_rgb=save("rgb.u8", rgb, "u1"),
        camera_centers=save("centers.f32", np.zeros((n, 3)), "<f4"),
        camera_rotations=save("rotations.f32", np.tile(np.eye(3), (n, 1, 1)), "<f4"),
        camera_intrinsics=save("K.f32", np.tile(K, (n, 1, 1)), "<f4"),
        rgb_atlas=dict(path="rgb.webp", columns=cols, rows=rows, width=tw, height=th),
    )
    (data / "manifest.json").write_text(json.dumps({"cases": [meta]}, indent=2, allow_nan=False))
    return root


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("demo/output/tracking"))
    parser.add_argument("--scene", type=Path, help="Path to the original input if it has moved")
    parser.add_argument("--port", type=int, default=7863)
    parser.add_argument("--export-only", action="store_true")
    args = parser.parse_args()
    folder = export(args.output, args.scene)
    print("Viewer exported to", folder)
    if not args.export_only:
        with ThreadingHTTPServer(
            ("127.0.0.1", args.port), partial(SimpleHTTPRequestHandler, directory=str(folder))
        ) as http:
            print(f"Open http://127.0.0.1:{http.server_port}/web/", flush=True)
            http.serve_forever()

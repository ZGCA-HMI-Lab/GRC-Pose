"""Convert aligned SAM 3 masks, SAM 3D mesh and VGGT-Ω arrays to the tracker input format."""

import argparse
from pathlib import Path
import shutil

import cv2
import numpy as np
import trimesh


def prepare(source: Path, output: Path):
    frames = sorted((source / "rgb").glob("*.png"))
    if len(frames) < 2 or any(not p.stem.isdecimal() or len(p.stem) != len(frames[0].stem) for p in frames):
        raise ValueError("Supply at least two zero-padded numeric RGB frames")
    mesh = trimesh.load(source / "mesh.ply", force="mesh", process=False)
    diameter = np.linalg.norm(np.ptp(mesh.vertices, axis=0))
    if not np.isfinite(diameter) or diameter < 1e-6 or not len(mesh.faces):
        raise ValueError("Expected a nonempty triangle mesh")
    fixed = source / "cam_K.txt"
    fixed_K = np.loadtxt(fixed) if fixed.exists() else None
    scales, intrinsics = [], []
    for path in frames:
        fid = path.stem
        K = fixed_K if fixed_K is not None else np.load(source / "intrinsics" / f"{fid}.npy")
        if K.shape != (3, 3) or not np.isfinite(K).all() or min(K[0, 0], K[1, 1]) <= 0:
            raise ValueError(f"Invalid intrinsics for {fid}")
        intrinsics.append(K)
        rgb = cv2.imread(str(path), cv2.IMREAD_COLOR)
        mask = cv2.imread(str(source / "masks" / path.name), cv2.IMREAD_GRAYSCALE)
        depth = np.load(source / "depth" / f"{fid}.npy").astype(np.float32)
        if rgb is None or mask is None or mask.shape != depth.shape or mask.shape != rgb.shape[:2]:
            raise ValueError(f"Align RGB, mask and depth at the same resolution for {fid}")
        foreground = mask > 0
        values = depth[foreground & np.isfinite(depth) & (depth > 1e-6)]
        y, x = np.nonzero(foreground)
        if len(x) < 4 or not len(values):
            scales.append(np.nan)
            continue
        diagonal = np.hypot(np.ptp(x) + 1, np.ptp(y) + 1)
        scales.append(np.sqrt(K[0, 0] * K[1, 1]) * diameter / (diagonal * np.median(values)))

    scales = np.asarray(scales)
    if not np.isfinite(scales).any():
        raise ValueError("No valid foreground depth in the sequence")
    scales[~np.isfinite(scales)] = np.median(scales[np.isfinite(scales)])
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Use an empty output directory instead of {output}")
    for folder in ("rgb", "depth", "masks"):
        (output / folder).mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source / "mesh.ply", output / "mesh.ply")
    np.savetxt(output / "cam_K.txt", np.median(intrinsics, axis=0), fmt="%.9f")
    for i, path in enumerate(frames):
        scale = np.median(scales[max(0, i - 2) : i + 3])
        depth = np.load(source / "depth" / f"{path.stem}.npy").astype(np.float32)
        valid = np.isfinite(depth) & (depth > 0)
        scaled = np.where(valid, np.clip(depth * float(scale), 0.05, 5.0), 0.0)
        depth_mm = np.rint(scaled * 1000).astype(np.uint16)
        mask = cv2.imread(str(source / "masks" / path.name), cv2.IMREAD_GRAYSCALE)
        shutil.copyfile(path, output / "rgb" / path.name)
        for folder, image in (("masks", (mask > 0).astype(np.uint8) * 255), ("depth", depth_mm)):
            if not cv2.imwrite(str(output / folder / path.name), image):
                raise OSError(f"Could not write {folder}/{path.name}")
    print(f"Prepared {len(frames)} frames in {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.input, args.output)

#!/usr/bin/env python3
"""Replay the released sequence-adapted posterior on its bundled support bank."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch


REPO = Path(__file__).resolve().parents[1]
SCENE = "marker_demo_96f"
ASSETS = REPO / "demo" / "assets" / SCENE
DEFAULT_OUTPUT = REPO / "demo" / "output"


def _command(args: argparse.Namespace, device: str) -> tuple[list[str], list[str]]:
    posterior_root = args.output_dir / "posterior"
    fused_root = args.output_dir / "fused"
    run_posterior = [
        sys.executable,
        str(REPO / "mot_adapter/scripts/run_grc_pose_posterior.py"),
        "--candidates_jsonl",
        str(ASSETS / "candidates.jsonl"),
        "--structured_root",
        str(ASSETS / "parent"),
        "--motion_cache",
        str(ASSETS / "motion.json"),
        "--scene",
        SCENE,
        "--out_root",
        str(posterior_root),
        "--checkpoint",
        str(REPO / "demo/weights/marker_demo_posterior_seed41.pt"),
        "--device",
        device,
        "--topk",
        "16",
        "--seed",
        "41",
        "--target_temperature",
        "0.01",
        "--transport_gain",
        "1.0",
        "--max_rot_deg",
        "8",
        "--max_trans",
        "0.015",
    ]
    run_fusion = [
        sys.executable,
        str(REPO / "mot_adapter/scripts/fuse_standard_video_pose_subspaces.py"),
        "--parent_root",
        str(ASSETS / "parent"),
        "--update_root",
        str(posterior_root / "raw"),
        "--metadata_root",
        str(posterior_root / "raw"),
        "--out_root",
        str(fused_root),
        "--scenes",
        SCENE,
        "--rotation_source",
        "update",
        "--translation_source",
        "parent",
        "--scale_source",
        "parent",
        "--rotation_weight_mode",
        "mot_trust_region",
        "--minimum_rotation_trust_deg",
        "0",
        "--maximum_parent_support_deg",
        "2.5",
        "--missing_update_mode",
        "parent",
    ]
    return run_posterior, run_fusion


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0", help="CUDA device, e.g. cuda:1")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Check the NVIDIA driver and PyTorch installation.")
    device = args.device
    args.output_dir = args.output_dir.expanduser().resolve()
    run_posterior, run_fusion = _command(args, device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Device: {device}", flush=True)
    subprocess.run(run_posterior, cwd=REPO, check=True)
    subprocess.run(run_fusion, cwd=REPO, check=True)

    fused_dir = args.output_dir / "fused" / SCENE / "ob_in_cam"
    poses = sorted(fused_dir.glob("*.txt"))
    if len(poses) != 96:
        raise RuntimeError(f"Expected 96 fused poses, found {len(poses)} in {fused_dir}")
    for path in poses:
        matrix = np.loadtxt(path, dtype=np.float64).reshape(4, 4)
        if not np.isfinite(matrix).all():
            raise RuntimeError(f"Non-finite pose in {path}")

    reference_path = REPO / "demo/reference/marker_demo_fused_poses.jsonl"
    reference = {}
    for line in reference_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        reference[row["frame_id"]] = np.asarray(row["T_cam_obj"], dtype=np.float64).reshape(4, 4)
    if set(reference) != {path.stem for path in poses}:
        raise RuntimeError("Frame IDs differ from the reference recording")
    max_delta = max(float(np.max(np.abs(np.loadtxt(path) - reference[path.stem]))) for path in poses)
    print(f"Wrote {len(poses)} fused poses to {fused_dir}")
    print(f"Max absolute pose difference from reference run: {max_delta:.3g}")
    if max_delta > 1e-3:
        raise RuntimeError("Replay differs from reference by more than 0.001 in at least one matrix entry")


if __name__ == "__main__":
    main()

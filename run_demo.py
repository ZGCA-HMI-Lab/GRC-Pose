"""Track one object from RGB frames, masks, proxy depth and a generated mesh."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

from demo.setup_weights import tracker_weights
from mot_adapter.scripts.multiobject_stageb_utils import write_json, write_jsonl
from mot_adapter.support import (
    merge_solver_support,
    combine_branch_support,
    resolve_dual_support_capacity,
    select_geometric_parent,
)


def _command(stage, **options):
    return [
        sys.executable,
        "-m",
        f"mot_adapter.scripts.{stage}",
        *(f"--{key}={value}" for key, value in options.items()),
    ]


def _run(command: list[str], *, cwd: Path, env: dict[str, str], log_path: Path) -> None:
    stage = command[2].split(".")[-1]
    print(f"Running {stage} • {log_path.name}", flush=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as handle:
        result = subprocess.run(
            command, cwd=str(cwd), env=env, stdout=handle, stderr=subprocess.STDOUT, text=True
        )
    if result.returncode:
        tail = "\n".join(log_path.read_text().splitlines()[-8:])
        raise RuntimeError(f"{stage} failed. See {log_path}\n{tail}")


def _profile(name: str) -> dict[str, Any]:
    if name == "showcase":
        return {
            "max_templates": 0,
            "template_size": 384,
            "image_size": 512,
            "topk": 64,
            "support_topk": 64,
            "model_topk": 48,
            "minimum_model_topk": 24,
            "epochs": 160,
            "yaws": "0,30,60,90,120,150,180,210,240,270,300,330",
            "pitches": "-60,-30,0,30,60",
            "rolls": "0,90,180,270",
            "atlas_render_size": 384,
        }
    return {
        "max_templates": 48,
        "template_size": 320,
        "image_size": 384,
        "topk": 32,
        "support_topk": 32,
        "model_topk": 24,
        "minimum_model_topk": 12,
        "epochs": 48,
        "yaws": "0,45,90,135,180,225,270,315",
        "pitches": "-30,0,30",
        "rolls": "0,90",
        "atlas_render_size": 320,
    }


def prepare(scene_dir: Path, job_dir: Path) -> dict:
    import trimesh
    import cv2

    frames = sorted((scene_dir / "rgb").glob("*.png"))
    if len(frames) < 2:
        raise ValueError(f"Expected a sequence in {scene_dir}/rgb")
    shape = None
    for frame in frames:
        rgb = cv2.imread(str(frame), cv2.IMREAD_UNCHANGED)
        if rgb is None or rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
            raise ValueError(f"Expected an 8-bit RGB image at {frame}")
        if shape is None:
            shape = rgb.shape[:2]
        if rgb.shape[:2] != shape:
            raise ValueError(f"Image resolution changed at {frame}")
        for channel, dtype in (("depth", np.uint16), ("masks", np.uint8)):
            path = scene_dir / channel / frame.name
            if not path.is_file():
                raise FileNotFoundError(path)
            image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            if image is None or image.shape != shape or image.dtype != dtype:
                raise ValueError(f"Expected a {dtype.__name__} image with shape {shape} at {path}")
    if not all(f.stem.isdecimal() for f in frames) or len({len(f.stem) for f in frames}) != 1:
        raise ValueError("Use fixed-width numeric PNG names, e.g. 000001.png")
    K = np.loadtxt(scene_dir / "cam_K.txt")
    if K.shape != (3, 3) or not np.isfinite(K).all() or min(K[0, 0], K[1, 1]) <= 0:
        raise ValueError("Expected a 3x3 intrinsic matrix with positive focal lengths")
    mesh = scene_dir / "mesh.ply"
    xyz = trimesh.load(mesh, force="mesh", process=False).vertices
    if not len(xyz) or not np.isfinite(xyz).all() or np.linalg.norm(np.ptp(xyz, axis=0)) < 1e-6:
        raise ValueError(f"Invalid mesh extent at {mesh}")
    frame_map = job_dir / "frames.json"
    write_json(
        frame_map,
        {
            f.stem: {
                "frame_idx": i,
                "rgb_path": str(f),
                "depth_path": str(scene_dir / "depth" / f.name),
                "mask_path": str(scene_dir / "masks" / f.name),
            }
            for i, f in enumerate(frames)
        },
    )
    return dict(
        scene=scene_dir.name,
        dataset="GRC-Pose",
        asset="object",
        scene_dir=str(scene_dir),
        cam_K=str(scene_dir / "cam_K.txt"),
        mesh_obj=str(mesh),
        frame_map=str(frame_map),
        frames=len(frames),
        diameter_m=float(np.linalg.norm(np.ptp(xyz, axis=0))),
    )


def run(
    scene_dir: Path,
    job_dir: Path,
    profile_name: str,
    device: str,
    dino_repo: Path,
    weights: Path | None,
    memory: bool,
) -> dict:
    job_dir = job_dir.resolve()
    repo = Path(__file__).resolve().parent
    summary_path = job_dir / "mot/grc_pose_summary.json"
    if summary_path.exists() and json.loads(summary_path.read_text())["scene"] != scene_dir.resolve().name:
        raise ValueError("Choose a separate --output directory for each scene")
    if not (dino_repo / "hubconf.py").is_file():
        raise FileNotFoundError(
            f"Missing {dino_repo / 'hubconf.py'}. See docs/MODEL_WEIGHTS.md or pass --dino-repo."
        )
    weights = tracker_weights(weights)
    dino = dict(dino_repo=dino_repo.resolve(), dino_weights=weights.resolve())
    pair = prepare(scene_dir.resolve(), job_dir)
    scene = pair["scene"]
    pairs_path = job_dir / "pairs.jsonl"
    write_jsonl(pairs_path, [pair])
    cfg = _profile(profile_name)
    env = os.environ.copy()
    env["PYOPENGL_PLATFORM"] = "egl"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    candidate_root = job_dir / "features" / "grc_proposals"
    candidate_cmd = _command(
        "proposals",
        **dino,
        pairs_jsonl=pairs_path,
        out_root=candidate_root,
        scenes=scene,
        frame_stride=1,
        max_frames_per_pair=0,
        device=device,
        template_size=cfg["template_size"],
        image_size=cfg["image_size"],
        template_fx=520,
        max_templates=cfg["max_templates"],
        yaws=cfg["yaws"],
        pitches=cfg["pitches"],
        rolls=cfg["rolls"],
        solver_mode="pnp",
        topk=cfg["topk"],
        score_tokens=2048,
        depth_weight=0.12,
        texture_weight=0.2,
        progress_every=8,
    )
    _run(candidate_cmd, cwd=repo, env=env, log_path=job_dir / "logs" / "grc_candidates.log")
    proposal_file = candidate_root / "dino_correspondence_candidates_all.jsonl"

    # The pose-conditioned local correspondence stage is the demo's native
    # GeoCorr entry point.  The first bank only supplies broad proposals; it
    # is not used as the final pose output.
    conditioned_root = job_dir / "features" / "grc_pose_conditioned"
    conditioned_common = _command(
        "geocorr",
        **dino,
        pairs_jsonl=pairs_path,
        proposal_candidates_jsonl=proposal_file,
        scenes=scene,
        frame_stride=1,
        max_frames_per_pair=0,
        frame_shard_count=1,
        frame_shard_index=0,
        device=device,
        image_size=cfg["image_size"],
        proposal_topk=cfg["topk"],
        topk=cfg["support_topk"],
        pnp_flag="sqpnp",
        pnp_refine="lm",
        pnp_refine_iters=20,
        local_radius=4,
        max_render_patches=512,
        min_matches=10,
        min_inliers=6,
        keep_failed_proposal=1,
        max_render_size=cfg["image_size"],
        save_match_pack=int(memory),
        progress_every=8,
    )
    conditioned_pnp_root = conditioned_root / "pnp"
    conditioned_kabsch_root = conditioned_root / "kabsch"
    conditioned_pnp_cmd = [
        *conditioned_common,
        "--out_root",
        str(conditioned_pnp_root),
        "--solver_mode",
        "pnp",
    ]
    conditioned_kabsch_cmd = [
        *conditioned_common,
        "--out_root",
        str(conditioned_kabsch_root),
        "--solver_mode",
        "kabsch",
    ]
    _run(conditioned_pnp_cmd, cwd=repo, env=env, log_path=job_dir / "logs" / "grc_pose_conditioned_pnp.log")
    _run(
        conditioned_kabsch_cmd,
        cwd=repo,
        env=env,
        log_path=job_dir / "logs" / "grc_pose_conditioned_kabsch.log",
    )
    pnp_file = conditioned_pnp_root / "pose_conditioned_dino_candidates_all.jsonl"
    kabsch_file = conditioned_kabsch_root / "pose_conditioned_dino_candidates_all.jsonl"
    effective_topk, eligible_frames, support_capacity = resolve_dual_support_capacity(
        pnp_file,
        kabsch_file,
        expected_frames={(scene, fid) for fid in json.loads(Path(pair["frame_map"]).read_text())},
        requested_topk=int(cfg["model_topk"]),
        minimum_topk=int(cfg["minimum_model_topk"]),
    )
    candidate_file = conditioned_root / "grc_dual_solver_candidates.jsonl"
    branch_summary = combine_branch_support(
        pnp_file,
        kabsch_file,
        candidate_file,
        topk=effective_topk,
        eligible_frames=eligible_frames,
    )

    store_path = job_dir / "features" / "grc_canonical_atlas_store.pt"
    store_cmd = _command(
        "surface_atlas",
        **dino,
        pairs_jsonl=pairs_path,
        scene=scene,
        out_file=store_path,
        frame_stride=1,
        max_frames=0,
        device=device,
        object_anchors=512,
        descriptor_slots=4,
        template_tokens=128,
        render_size=cfg["atlas_render_size"],
        image_size=cfg["image_size"],
        yaws=cfg["yaws"],
        pitches=cfg["pitches"],
        rolls=cfg["rolls"],
        progress_every=8,
    )
    _run(store_cmd, cwd=repo, env=env, log_path=job_dir / "logs" / "grc_atlas_store.log")

    # Keep native scores and add view-conditioned surface evidence before refinement.
    prior_root = job_dir / "features" / "canonical_prior"
    prior_cmd = _command(
        "canonical_prior",
        store=store_path,
        candidates_jsonl=candidate_file,
        out_root=prior_root,
        scene=scene,
        device=device,
        robust_rank_fusion=1,
    )
    _run(prior_cmd, cwd=repo, env=env, log_path=job_dir / "logs" / "canonical_prior.log")
    prior_file = prior_root / "canonical_prior_candidates_all.jsonl"

    solver_root = job_dir / "mot" / "grc_correspondence_solver"
    solver_cmd = _command(
        "refine_support",
        store=store_path,
        candidates_jsonl=prior_file,
        out_root=solver_root,
        scene=scene,
        device=device,
        support_topk=effective_topk,
        model_topk=effective_topk,
        d_model=128,
        heads=4,
        hypothesis_layers=2,
        dropout=0.05,
        correction_amplitude=0.1,
        solve_scale=0,
        solver_iterations=2,
        solver_observability_threshold=0.0002,
        solver_observability_log_scale=0.75,
        solver_strength_floor=0.005,
        descriptor_logit_scale=12,
        correspondence_topk=4,
        local_scene_topk=16,
        geometry_uv_sigma=1,
        geometry_xyz_sigma=0,
        solver_max_rotation_step_deg=3,
        solver_max_translation_step_m=0.008,
        use_pose_chart=1,
        use_pose_chart_tokens=1,
        use_pose_conditioned_template=1,
        use_appearance=1,
        use_geometry=1,
        use_dual_softmax=1,
        use_matchability=1,
        use_uncertainty_weighting=1,
        use_solver_feedback=1,
        epochs=8,
        lr=0.0001,
        weight_decay=0.0001,
        posterior_temperature=0.3,
        target_solver_weight=0.15,
        target_solver_mix=0.35,
        anchor_weight=0.75,
        reconstruction_weight=0.2,
        invalid_weight=0.5,
        delta_weight=0.1,
        export_gain=0.05,
        export_solver_descendants=1,
        solver_descendant_min_information=0.005,
        solver_descendant_max_rot_deg=3.1,
        solver_descendant_max_trans_m=0.0081,
        seed=41,
        log_every=4,
    )
    _run(solver_cmd, cwd=repo, env=env, log_path=job_dir / "logs" / "grc_correspondence_solver.log")

    bank_root = job_dir / "features" / "grc_candidates"
    refined_path = bank_root / "refined.jsonl"
    merge_summary = merge_solver_support(
        solver_root / "solver_coupled_candidates.jsonl",
        solver_root / "solver_descendant_candidates.jsonl",
        refined_path,
        effective_topk,
    )
    # Measure dense evidence at the final pose of each rank. The bank stays
    # fixed throughout posterior adaptation.
    merged_path = bank_root / "grc_pose_candidate_bank.jsonl"
    dense_cmd = _command(
        "dense_evidence",
        scene=pair["scene_dir"],
        candidates=refined_path,
        output=merged_path,
        device=device,
    )
    _run(dense_cmd, cwd=repo, env=env, log_path=job_dir / "logs" / "dense_evidence.log")

    diameter = float(pair.get("diameter_m", 1.0))
    parent_root = job_dir / "mot" / "geometric_parent"
    parent_summary = select_geometric_parent(merged_path, parent_root, scene, diameter, effective_topk)

    if memory:
        matches = conditioned_root / "matches.jsonl"
        with matches.open("wb") as output:
            for root in (conditioned_pnp_root, conditioned_kabsch_root):
                with (root / "pose_conditioned_dino_match_pack_all.jsonl").open("rb") as src:
                    shutil.copyfileobj(src, output)
        memory_cmd = _command(
            "surface_memory",
            pairs_jsonl=pairs_path,
            candidates_jsonl=merged_path,
            match_pack_jsonl=matches,
            scene=scene,
            out_dir=job_dir / "mot" / "surface_memory",
            device=device,
            hypotheses=effective_topk,
            hypothesis_conditioned_memory=1,
            adaptation_protocol="all_frames",
            epochs=8,
            seed=41,
        )
        _run(memory_cmd, cwd=repo, env=env, log_path=job_dir / "logs" / "surface_memory.log")

    # The recurrent variant supplies the adaptation targets and the fusion
    # reference. Keep the geometry-only path available for comparison.
    reference_root = job_dir / "mot/surface_memory/selected" if memory else parent_root
    if memory:
        reference_ids = {p.stem for p in (reference_root / scene / "ob_in_cam").glob("*.txt")}
        missing = {fid for _, fid in eligible_frames} - reference_ids
        if missing:
            raise ValueError(f"Missing surface matches at {sorted(missing)[:8]}. Try --no-memory.")

    motion_path = job_dir / "features" / "grc_fullframe_motion.pt"
    motion_cmd = _command(
        "motion",
        pairs_jsonl=pairs_path,
        candidates_jsonl=merged_path,
        scene=scene,
        out_file=motion_path,
        device=device,
        crop_size=512,
        crop_pad=1.5,
        min_matches=12,
        edge_inlier_m=0.03 * diameter,
        progress_every=32,
    )
    _run(motion_cmd, cwd=repo, env=env, log_path=job_dir / "logs" / "grc_fullframe_motion.log")

    posterior_root = job_dir / "mot" / "grc_pose_posterior"
    posterior_cmd = _command(
        "run_grc_pose_posterior",
        candidates_jsonl=merged_path,
        structured_root=reference_root,
        motion_cache=motion_path,
        scene=scene,
        out_root=posterior_root,
        device=device,
        topk=effective_topk,
        epochs=cfg["epochs"],
        lr=0.0002,
        target_temperature=0.01,
        posterior_weight=1,
        pose_weight=20,
        entropy_weight=0.002,
        delta_weight=0.001,
        transport_gain=1.0,
        max_rot_deg=8,
        max_trans=0.015,
        seed=41,
    )
    _run(posterior_cmd, cwd=repo, env=env, log_path=job_dir / "logs" / "grc_pose_posterior.log")

    fused_root = job_dir / "mot" / "grc_pose_fused"
    fuse_cmd = _command(
        "fuse_standard_video_pose_subspaces",
        parent_root=reference_root,
        update_root=posterior_root / "raw",
        metadata_root=posterior_root / "raw",
        out_root=fused_root,
        scenes=scene,
        rotation_source="update",
        translation_source="parent",
        scale_source="parent",
        rotation_weight_mode="mot_trust_region",
        minimum_rotation_trust_deg=0,
        maximum_parent_support_deg=2.5,
        missing_update_mode="parent",
    )
    _run(fuse_cmd, cwd=repo, env=env, log_path=job_dir / "logs" / "grc_pose_fusion.log")

    summary = {
        "method": "GRC-Pose",
        "stage": "grc_pose_tracking",
        "scene": scene,
        "profile": profile_name,
        "surface_memory_command": memory_cmd if memory else None,
        "candidate_command": candidate_cmd,
        "conditioned_pnp_command": conditioned_pnp_cmd,
        "conditioned_kabsch_command": conditioned_kabsch_cmd,
        "store_command": store_cmd,
        "prior_command": prior_cmd,
        "dense_command": dense_cmd,
        "reference": str(reference_root.relative_to(job_dir)),
        "solver_command": solver_cmd,
        "motion_command": motion_cmd,
        "posterior_command": posterior_cmd,
        "fusion_command": fuse_cmd,
        "proposal_file": str(proposal_file.resolve()),
        "candidate_file": str(candidate_file.resolve()),
        "candidate_bank": str(merged_path.resolve()),
        "canonical_store": str(store_path.resolve()),
        "geometric_parent_root": str(parent_root.resolve()),
        "posterior_root": str(posterior_root.resolve()),
        "selected_root": str(fused_root.resolve()),
        "merge": merge_summary,
        "dual_solver_support": branch_summary,
        "support_capacity": support_capacity,
        "effective_model_topk": int(effective_topk),
        "parent": parent_summary,
        "protocol": "Recording-local GeoCorr and dual-solver support, posterior transport and bounded rotation fusion",
    }
    write_json(job_dir / "mot" / "grc_pose_summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, default=Path("demo/assets/marker"))
    parser.add_argument("--output", type=Path, default=Path("demo/output/tracking"))
    parser.add_argument(
        "--dino-repo", type=Path, default=Path("third_party/dinov3"),
        help="Local DINOv3 source checkout (default: %(default)s)",
    )
    parser.add_argument(
        "--weights", type=Path,
        help="Use a local DINOv3 ViT-B/16 file. By default download it once to checkpoints/dinov3/.",
    )
    parser.add_argument(
        "--memory",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Select the posterior and fusion reference from the bank with recurrent surface memory",
    )
    parser.add_argument("--profile", choices=("preview", "showcase"), default="preview")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    result = run(
        args.scene, args.output, args.profile, args.device, args.dino_repo, args.weights, args.memory
    )
    if result["support_capacity"]["omitted_frames"]:
        print("Frames with insufficient support:", result["support_capacity"]["omitted_frames"])
    print("Poses written to", Path(result["selected_root"]) / result["scene"] / "ob_in_cam")


if __name__ == "__main__":
    main()

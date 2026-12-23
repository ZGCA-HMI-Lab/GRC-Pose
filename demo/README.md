# Tracking demo

Run the commands from the repository root after [installation](../README.md#installation). The shortest reproducible path is the [checkpoint replay](#checkpoint-replay), which needs no model access. The prepared marker scene and full tracker are documented below as an optional extension. Verify the bundled inputs, checkpoint and reference files with `sha256sum -c demo/SHA256SUMS`.

## Input format

The [marker example](assets/marker) contains frames 000020 through 000031 of a self-collected whiteboard recording. Use one directory per target and matching, zero-padded numeric filenames. All images must share the same undistorted pixel grid.

```text
data/my_object/
├── cam_K.txt
├── mesh.ply
├── rgb/000000.png
├── masks/000000.png
└── depth/000000.png
```

| File | Convention |
| --- | --- |
| `cam_K.txt` | Whitespace-separated 3 × 3 OpenCV intrinsic matrix in pixels at the input resolution |
| `mesh.ply` | Generated triangle mesh in a fixed object frame with vertex colors |
| `rgb/` | 8-bit color PNG frames in temporal order |
| `masks/` | 8-bit single-channel PNGs with 255 for the target and 0 for background |
| `depth/` | Unsigned 16-bit PNGs storing camera-axis depth in mesh units multiplied by 1,000 |

For estimated depth, follow the [scale convention](../docs/UPSTREAM_MODELS.md#depth-and-scale). The released tracker assumes fixed intrinsics. If the input was resized, scale the focal lengths and principal point accordingly.

## Outputs

The full tracker is an optional extension after the [DINOv3 setup](../docs/MODEL_WEIGHTS.md#tracker-setup). Run `python run_demo.py` from the repository root. For another sequence, pass `--scene data/my_object --output demo/output/my_object`. The paths below are relative to the output directory and use the sample scene name `marker`.

| Path | Contents |
| --- | --- |
| `logs/` | Per-stage logs |
| `features/grc_pose_conditioned/grc_dual_solver_candidates.jsonl` | Joint PnP and Kabsch support |
| `features/canonical_prior/canonical_prior_candidates_all.jsonl` | Canonical, native and fused scores |
| `features/grc_candidates/grc_pose_candidate_bank.jsonl` | Fixed hypotheses and their 17 evidence values |
| `mot/grc_pose_summary.json` | Commands, reference trajectory, support size and skipped frames |
| `mot/geometric_parent/marker/ob_in_cam/` | Path selected by geometric scores and temporal continuity |
| `mot/surface_memory/selected/marker/ob_in_cam/` | Candidate selected by the recurrent model |
| `mot/grc_pose_posterior/trained/marker.pt` | Posterior fitted to this recording |
| `mot/grc_pose_fused/marker/ob_in_cam/` | Final object-to-camera matrices, one text file per supported frame |
| `mot/grc_pose_fused/subspace_fusion_summary.json` | Rotation trust limits and applied weights |

The tracker keeps candidates from each solver. A frame with insufficient support is recorded in `support_capacity.omitted_frames`. The sample check requires every input frame to have a pose. Use a fresh output directory when changing the input frames.

## Remote viewing

To view results from a remote server, export the WebGL files next to your run.

```bash
python visualize.py --output demo/output/my_object --export-only
```

Copy the entire `demo/output/my_object/viewer/` directory to your workstation. From inside that directory, run `python -m http.server 7863 --bind 127.0.0.1` and open [the viewer](http://127.0.0.1:7863/web/). If you moved the inputs before export, supply their new path with `--scene`. For three standalone examples, see the [gallery](../grc-pose-site/interactive-3d/README.md).

## Checkpoint replay

```bash
python demo/run_precomputed_demo.py
```

This independent check uses the [96-frame candidate bank](assets/marker_demo_96f/manifest.json), 16 hypotheses per frame, motion edges and a [sequence-specific checkpoint](weights/marker_demo_posterior_seed41.pt) adapted for 48 epochs with seed 41. It requires no upstream model downloads. The script checks frame IDs and finite matrices and reports the maximum absolute matrix entry difference from the [saved output](reference/marker_demo_fused_poses.jsonl). Differences above 0.001 fail the replay check. Pass `--output-dir /path/to/output` to keep generated files outside the repository. This measures numerical agreement with a previous run. Pose accuracy requires ground truth.

For a new recording, run `run_demo.py` to construct fresh hypotheses and fit a new posterior.

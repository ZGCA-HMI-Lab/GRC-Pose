"""Combine geometric hypotheses, select bounded updates and trace the geometric path."""

from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from mot_adapter.scripts.multiobject_stageb_utils import read_jsonl, write_json, write_jsonl


def _pose_components(pose: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    block = np.asarray(pose, dtype=np.float64)[:3, :3]
    scale = max(abs(float(np.linalg.det(block))) ** (1.0 / 3.0), 1.0e-8)
    rotation = block / scale
    u, _, vh = np.linalg.svd(rotation)
    rotation = u @ vh
    if np.linalg.det(rotation) < 0.0:
        u[:, -1] *= -1.0
        rotation = u @ vh
    return rotation, np.asarray(pose, dtype=np.float64)[:3, 3]


def _rotation_distance_deg(lhs: np.ndarray, rhs: np.ndarray) -> float:
    rl, _ = _pose_components(lhs)
    rr, _ = _pose_components(rhs)
    cosine = np.clip((float(np.trace(rl @ rr.T)) - 1.0) * 0.5, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosine)))


def _translation_distance(lhs: np.ndarray, rhs: np.ndarray, diameter: float) -> float:
    _, tl = _pose_components(lhs)
    _, tr = _pose_components(rhs)
    return float(np.linalg.norm(tl - tr) / max(float(diameter), 1.0e-6))


def merge_solver_support(
    base_path: Path, descendant_path: Path, out_path: Path, model_topk: int
) -> dict[str, Any]:
    """Keep one pose per support rank, preferring an accepted solver child.

    The base file contains the structured candidate support; the descendant
    file contains the bounded correspondence-solver updates.  Keeping the
    same rank layout is important because the v2.4 posterior model treats the
    rank-indexed rows as one fixed recording-local hypothesis set.
    """
    base = list(read_jsonl(base_path))
    descendants = list(read_jsonl(descendant_path)) if descendant_path.is_file() else []
    by_key: dict[tuple[str, str, int], dict[str, Any]] = {}
    child_by_key: dict[tuple[str, str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in base:
        key = (str(row.get("scene")), str(row.get("frame_id")), int(row.get("rank", -1)))
        if key[2] >= 0:
            by_key[key] = dict(row)
    for row in descendants:
        rank = row.get("solver_parent_rank", row.get("rank", -1))
        try:
            rank_i = int(rank)
        except (TypeError, ValueError):
            continue
        key = (str(row.get("scene")), str(row.get("frame_id")), rank_i)
        child_by_key[key].append(dict(row))

    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for key, row in by_key.items():
        groups[key[:2]].append(row)
    merged: list[dict[str, Any]] = []
    child_count = 0
    for frame_key in sorted(groups, key=lambda key: (key[0], int(groups[key][0].get("frame_index", 0)))):
        rows_by_rank = {int(row.get("rank", -1)): row for row in groups[frame_key]}
        selected: list[dict[str, Any]] = []
        for rank in range(int(model_topk)):
            row = rows_by_rank.get(rank)
            candidates = child_by_key.get((frame_key[0], frame_key[1], rank), [])
            if candidates:
                row = max(candidates, key=lambda item: float(item.get("score", -1.0e9)))
                child_count += 1
            if row is None:
                continue
            row = dict(row)
            row["rank"] = rank
            row["support_rank"] = rank
            row["grc_pose_support_source"] = (
                "bounded_correspondence_solver_descendant" if candidates else "geometric_candidate"
            )
            selected.append(row)
        if len(selected) < int(model_topk):
            raise RuntimeError(
                f"incomplete GRC-Pose support for {frame_key[0]}:{frame_key[1]}: {len(selected)} < {model_topk}"
            )
        merged.extend(selected[: int(model_topk)])
    if not merged:
        raise RuntimeError("GRC-Pose support merge produced no rows")
    write_jsonl(out_path, merged)
    return {
        "base_rows": len(base),
        "descendant_rows": len(descendants),
        "merged_rows": len(merged),
        "frames": len({(str(row["scene"]), str(row["frame_id"])) for row in merged}),
        "solver_descendants_used": child_count,
        "model_topk": int(model_topk),
    }


def combine_branch_support(
    pnp_path: Path,
    kabsch_path: Path,
    out_path: Path,
    *,
    topk: int,
    eligible_frames: set[tuple[str, str]] | None = None,
) -> dict[str, Any]:
    """Retain both 2D--3D and 3D--3D pose support before scoring descendants."""
    branch_paths = {"2D-3D": pnp_path, "3D-3D": kabsch_path}
    groups: dict[tuple[str, str], dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for branch, path in branch_paths.items():
        if not path.is_file():
            raise FileNotFoundError(path)
        for row in read_jsonl(path):
            key = (str(row.get("scene")), str(row.get("frame_id")))
            copied = dict(row)
            copied["grc_solver_branch"] = branch
            groups[key][branch].append(copied)
    output: list[dict[str, Any]] = []
    branch_counts: dict[str, int] = {branch: 0 for branch in branch_paths}
    incomplete: list[str] = []
    for key, branches in sorted(
        groups.items(),
        key=lambda item: (item[0][0], int(next(iter(item[1].values()))[0].get("frame_index", 0))),
    ):
        if eligible_frames is not None and key not in eligible_frames:
            continue
        for values in branches.values():
            values.sort(key=lambda row: float(row.get("score", -1.0e9)), reverse=True)
        # Reserve one candidate from each branch, then retain the highest
        # remaining emissions. This implements delayed selection over a union,
        # rather than deciding PnP versus Kabsch before downstream scoring.
        selected: list[dict[str, Any]] = []
        used: set[tuple[str, int]] = set()
        for branch in ("2D-3D", "3D-3D"):
            values = branches.get(branch, [])
            if values:
                selected.append(values[0])
                used.add((branch, 0))
        remainder: list[tuple[float, str, int, dict[str, Any]]] = []
        for branch, values in branches.items():
            for index, value in enumerate(values):
                if (branch, index) not in used:
                    remainder.append((float(value.get("score", -1.0e9)), branch, index, value))
        remainder.sort(key=lambda item: item[0], reverse=True)
        selected.extend(item[-1] for item in remainder)
        selected = selected[: int(topk)]
        if len(selected) < int(topk):
            incomplete.append(f"{key[0]}:{key[1]}={len(selected)}")
            continue
        for rank, row in enumerate(selected):
            copied = dict(row)
            copied["rank"] = int(rank)
            copied["support_rank"] = int(rank)
            output.append(copied)
            branch_counts[str(copied["grc_solver_branch"])] += 1
    if incomplete:
        raise RuntimeError("incomplete dual-solver GRC-Pose support: " + ", ".join(incomplete[:8]))
    write_jsonl(out_path, output)
    return {
        "rows": len(output),
        "frames": len({(str(row["scene"]), str(row["frame_id"])) for row in output}),
        "topk": int(topk),
        "branch_rows": branch_counts,
        "protocol": "candidate support retains both 2D--3D PnP and 3D--3D Kabsch hypotheses before posterior selection",
    }


def resolve_dual_support_capacity(
    pnp_path: Path,
    kabsch_path: Path,
    *,
    expected_frames: set[tuple[str, str]],
    requested_topk: int,
    minimum_topk: int,
) -> tuple[int, set[tuple[str, str]], dict[str, Any]]:
    """Find a fixed support width from frames with sufficient dual evidence.

    Benchmark runs use a precomputed fixed bank. A user video has natural
    visibility failures, so the demo must not fabricate missing candidates.
    It instead adapts one fixed width to the supported frames and records each
    omitted frame for the renderer and job manifest.
    """
    counts: dict[tuple[str, str], dict[str, int]] = defaultdict(lambda: {"2D-3D": 0, "3D-3D": 0})
    for branch, path in (("2D-3D", pnp_path), ("3D-3D", kabsch_path)):
        for row in read_jsonl(path):
            counts[(str(row.get("scene")), str(row.get("frame_id")))][branch] += 1
    capacities = {
        key: values["2D-3D"] + values["3D-3D"]
        for key, values in counts.items()
        if values["2D-3D"] > 0 and values["3D-3D"] > 0
    }
    eligible = {key for key, capacity in capacities.items() if capacity >= int(minimum_topk)}
    if not eligible:
        detail = ", ".join(
            f"{scene}:{fid}={capacities.get((scene, fid), 0)}" for scene, fid in sorted(counts)[:8]
        )
        raise RuntimeError(
            f"GRC-Pose found no frame with at least {minimum_topk} retained dual-solver hypotheses; "
            f"candidate capacities: {detail}"
        )
    effective_topk = min(int(requested_topk), min(capacities[key] for key in eligible))
    if effective_topk < int(minimum_topk):
        raise RuntimeError(
            f"resolved GRC-Pose support width {effective_topk} is below the minimum {minimum_topk}"
        )
    all_keys = expected_frames
    omitted = sorted(all_keys - eligible)
    summary = {
        "requested_topk": int(requested_topk),
        "minimum_topk": int(minimum_topk),
        "effective_topk": int(effective_topk),
        "supported_frames": len(eligible),
        "omitted_frames": [
            {"scene": scene, "frame_id": fid, "capacity": int(capacities.get((scene, fid), 0))}
            for scene, fid in omitted
        ],
        "per_frame_capacity": {
            f"{scene}:{fid}": int(value) for (scene, fid), value in sorted(capacities.items())
        },
    }
    return int(effective_topk), eligible, summary


def select_geometric_parent(
    candidate_path: Path, out_root: Path, scene: str, diameter: float, model_topk: int
) -> dict[str, Any]:
    """Select a GT-free geometric parent with a small temporal continuity prior."""
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in read_jsonl(candidate_path):
        if str(row.get("scene")) != str(scene):
            continue
        groups[str(row["frame_id"])].append(dict(row))
    ordered = sorted(groups.items(), key=lambda item: int(item[1][0].get("frame_index", 0)))
    if not ordered:
        raise RuntimeError(f"no GRC-Pose candidates for {scene}")
    candidates = [rows[: int(model_topk)] for _, rows in ordered]
    if any(len(rows) < int(model_topk) for rows in candidates):
        raise RuntimeError(f"geometric parent received an incomplete support group for {scene}")

    # Candidate scores are used only as relative measurements.  The smooth
    # term breaks ties between ambiguous geometric modes without importing a
    # pose label or an external tracker.
    costs: list[np.ndarray] = []
    back: list[np.ndarray] = []
    first = np.asarray([-float(row.get("score", 0.0)) for row in candidates[0]], dtype=np.float64)
    costs.append(first)
    back.append(np.full((model_topk,), -1, dtype=np.int64))
    for t in range(1, len(candidates)):
        current = np.asarray([-float(row.get("score", 0.0)) for row in candidates[t]], dtype=np.float64)
        transition = np.empty((model_topk, model_topk), dtype=np.float64)
        for j, right in enumerate(candidates[t]):
            right_pose = np.asarray(right["T_cam_obj"], dtype=np.float64).reshape(4, 4)
            for i, left in enumerate(candidates[t - 1]):
                left_pose = np.asarray(left["T_cam_obj"], dtype=np.float64).reshape(4, 4)
                transition[i, j] = 0.004 * _rotation_distance_deg(
                    left_pose, right_pose
                ) + 0.08 * _translation_distance(left_pose, right_pose, diameter)
        total = costs[-1][:, None] + transition
        back.append(np.argmin(total, axis=0).astype(np.int64))
        costs.append(current + np.min(total, axis=0))
    index = int(np.argmin(costs[-1]))
    picks = [index]
    for t in range(len(candidates) - 1, 0, -1):
        index = int(back[t][index])
        picks.append(index)
    picks.reverse()

    pose_root = out_root / scene / "ob_in_cam"
    pose_root.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for (frame_id, frame_rows), pick in zip(ordered, picks):
        selected = dict(frame_rows[pick])
        pose = np.asarray(selected["T_cam_obj"], dtype=np.float64).reshape(4, 4)
        np.savetxt(pose_root / f"{frame_id}.txt", pose, fmt="%.9f")
        selected.update(
            method="GRC-Pose-geometric-parent",
            selected_rank=int(pick),
            parent_selection="score-continuity dynamic programming",
            T_cam_obj=pose.reshape(-1).tolist(),
        )
        rows.append(selected)
    predictions = out_root / "geometric_parent_predictions.jsonl"
    write_jsonl(predictions, rows)
    summary = {
        "method": "GRC-Pose geometric parent",
        "protocol": "recording-local geometric candidate support with score-continuity selection; no GT pose or external tracker input",
        "scene": scene,
        "frames": len(rows),
        "model_topk": int(model_topk),
        "predictions": str(predictions.resolve()),
        "pose_root": str(out_root.resolve()),
    }
    write_json(out_root / "geometric_parent_summary.json", summary)
    return summary

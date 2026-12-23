"""Check frame coverage, branch retention and homogeneous pose files for a run."""

import argparse
from collections import defaultdict
import sys
import json
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mot_adapter.scripts.run_grc_pose_posterior import FEATURE_KEYS  # noqa: E402
from mot_adapter.scripts.multiobject_stageb_utils import read_jsonl  # noqa: E402


def check(root: Path):
    info = json.loads((root / "mot/grc_pose_summary.json").read_text())
    expected = set(json.loads((root / "frames.json").read_text()))
    support = info["dual_solver_support"]
    counts = support["branch_rows"]
    if support["frames"] != len(expected) or any(
        counts.get(branch, 0) <= 0 for branch in ("2D-3D", "3D-3D")
    ):
        raise ValueError(f"Incomplete solver support: {support}")
    bank = defaultdict(list)
    for row in read_jsonl(root / "features/grc_candidates/grc_pose_candidate_bank.jsonl"):
        bank[row["frame_id"]].append(row)
    if set(bank) != expected:
        raise ValueError("Candidate frames differ from the input")
    width = info["effective_model_topk"]
    for fid, rows in bank.items():
        if sorted(r["rank"] for r in rows) != list(range(width)):
            raise ValueError(f"Missing or repeated candidate ranks at frame {fid}")
        if {r["grc_solver_branch"] for r in rows} != {"2D-3D", "3D-3D"}:
            raise ValueError(f"Missing geometric branch at frame {fid}")
        features = np.asarray([[r[k] for k in FEATURE_KEYS] for r in rows])
        if not np.isfinite(features).all():
            raise ValueError(f"Non-finite candidate evidence at frame {fid}")
        ref = np.loadtxt(root / info["reference"] / info["scene"] / "ob_in_cam" / f"{fid}.txt")
        if not any(np.allclose(ref, np.reshape(r["T_cam_obj"], (4, 4)), atol=1e-6) for r in rows):
            raise ValueError(f"Reference pose outside the support bank at frame {fid}")
    print(f"{len(bank)} frames x {width} candidates x {len(FEATURE_KEYS)} features")
    trajectories = ["geometric_parent", "grc_pose_posterior/raw", "grc_pose_fused"]
    if info["surface_memory_command"]:
        trajectories.extend(["surface_memory", "surface_memory/selected"])
    for name in trajectories:
        directory = root / "mot" / name / info["scene"] / "ob_in_cam"
        ids = {p.stem for p in directory.glob("*.txt")}
        if ids != expected:
            raise ValueError(f"{directory}: unexpected or missing frames {sorted(ids ^ expected)}")
        for fid in sorted(ids):
            path = directory / f"{fid}.txt"
            pose = np.loadtxt(path)
            if (
                pose.shape != (4, 4)
                or not np.isfinite(pose).all()
                or not np.allclose(pose[3], [0, 0, 0, 1])
            ):
                raise ValueError(f"Invalid transform in {path}")
            block = pose[:3, :3]
            scale = np.cbrt(np.linalg.det(block))
            if scale <= 0 or not np.allclose(block.T @ block / scale**2, np.eye(3), atol=1e-4):
                raise ValueError(f"Invalid scaled rotation in {path}")
        print(f"{name}: {len(ids)} valid poses")
    print("Solver candidates", counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("demo/output/tracking"))
    check(parser.parse_args().output)

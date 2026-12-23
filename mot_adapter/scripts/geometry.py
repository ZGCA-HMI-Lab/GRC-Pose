"""Mesh sampling, template rotations and observation scoring."""

from __future__ import annotations
import math
from typing import Any
from pathlib import Path
import numpy as np
import trimesh
from mot_adapter.scripts.multiobject_stageb_utils import read_jsonl


def _load_pairs(
    path: Path, scenes: set[str], datasets: set[str], max_pairs: int, min_frames: int
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for r in read_jsonl(path):
        if scenes and str(r.get("scene")) not in scenes:
            continue
        if datasets and str(r.get("dataset")) not in datasets:
            continue
        if int(r.get("frames", 0)) < int(min_frames):
            continue
        rows.append(dict(r))
    rows.sort(key=lambda x: (str(x.get("dataset")), str(x.get("scene")), str(x.get("asset"))))
    if int(max_pairs) > 0:
        rows = rows[: int(max_pairs)]
    return rows


def _load_mesh(path: Path) -> Any:
    if trimesh is None:
        raise RuntimeError("trimesh is required")
    mesh = trimesh.load(str(path), force="mesh", process=False)
    if hasattr(mesh, "geometry"):
        mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))
    return mesh


def _vertex_texture_colors(mesh: Any, v_flip: bool) -> np.ndarray | None:
    visual = getattr(mesh, "visual", None)
    if visual is None:
        return None

    if hasattr(visual, "uv"):
        material = getattr(visual, "material", None)
        image = getattr(material, "image", None)
        if image is not None:
            try:
                tex = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
                uv = np.asarray(visual.uv, dtype=np.float64)
                if uv.shape[0] == len(mesh.vertices):
                    h, w = tex.shape[:2]
                    u = np.clip(uv[:, 0], 0.0, 1.0)
                    v = np.clip(uv[:, 1], 0.0, 1.0)
                    if bool(v_flip):
                        v = 1.0 - v
                    xs = np.clip(np.rint(u * (w - 1)).astype(np.int64), 0, w - 1)
                    ys = np.clip(np.rint(v * (h - 1)).astype(np.int64), 0, h - 1)
                    return tex[ys, xs].astype(np.float64)
            except Exception:
                pass

    # Generated SAM3D priors are commonly exported as vertex-coloured PLY
    # files rather than textured GLBs.  Use native vertex RGB when no texture
    # map is available instead of silently replacing appearance with grey.
    vertex_colors = getattr(visual, "vertex_colors", None)
    if vertex_colors is None:
        return None
    colors = np.asarray(vertex_colors)
    if colors.ndim != 2 or len(colors) != len(mesh.vertices) or colors.shape[1] < 3:
        return None
    colors = colors[:, :3]
    if np.issubdtype(colors.dtype, np.floating):
        if colors.size and float(np.nanmax(colors)) <= 1.5:
            colors = colors * 255.0
    return np.clip(colors, 0, 255).astype(np.float32) / 255.0


def _sample_mesh_tokens(
    path: Path, n: int, seed: int, texture_v_flip: bool
) -> tuple[np.ndarray, np.ndarray | None]:
    mesh = _load_mesh(path)
    rng = np.random.default_rng(seed)
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    colors = _vertex_texture_colors(mesh, texture_v_flip)
    if len(verts) == 0:
        return verts, colors
    if len(verts) <= int(n):
        return verts, colors
    idx = rng.choice(len(verts), size=int(n), replace=False)
    return verts[idx], None if colors is None else colors[idx]


def _rotx(deg: float) -> np.ndarray:
    a = math.radians(float(deg))
    c, s = math.cos(a), math.sin(a)
    return np.asarray([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _roty(deg: float) -> np.ndarray:
    a = math.radians(float(deg))
    c, s = math.cos(a), math.sin(a)
    return np.asarray([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rotz(deg: float) -> np.ndarray:
    a = math.radians(float(deg))
    c, s = math.cos(a), math.sin(a)
    return np.asarray([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _parse_floats(text: str) -> list[float]:
    return [float(x) for x in str(text).replace(",", " ").split() if x.strip()]


def _rotation_bank(
    yaws: list[float], pitches: list[float], rolls: list[float]
) -> list[tuple[np.ndarray, str]]:
    out: list[tuple[np.ndarray, str]] = []
    seen: set[tuple[int, ...]] = set()
    for yaw in yaws:
        for pitch in pitches:
            for roll in rolls:
                R = _rotz(yaw) @ _roty(pitch) @ _rotx(roll)
                key = tuple(np.round(R.reshape(-1) * 10000).astype(int).tolist())
                if key in seen:
                    continue
                seen.add(key)
                out.append((R, f"yaw{yaw:g}_pitch{pitch:g}_roll{roll:g}"))
    return out


def _bbox(mask: np.ndarray) -> tuple[float, float, float, float] | None:
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return None
    return float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())


def _bbox_center(mask: np.ndarray, K: np.ndarray) -> tuple[float, float]:
    b = _bbox(mask)
    if b is None:
        return float(K[0, 2]), float(K[1, 2])
    x1, y1, x2, y2 = b
    return (x1 + x2) * 0.5, (y1 + y2) * 0.5


def _project(K: np.ndarray, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    z = pts[:, 2]
    ok = np.isfinite(pts).all(axis=1) & (z > 1.0e-6)
    uv = np.zeros((len(pts), 2), dtype=np.float64)
    if np.any(ok):
        uv[ok, 0] = K[0, 0] * pts[ok, 0] / z[ok] + K[0, 2]
        uv[ok, 1] = K[1, 1] * pts[ok, 1] / z[ok] + K[1, 2]
    return uv, ok


def _score_tokens(
    pts_cam: np.ndarray,
    xyz_rgb: np.ndarray | None,
    K: np.ndarray,
    mask: np.ndarray,
    depth: np.ndarray,
    rgb: np.ndarray | None,
    depth_scale: float,
    diameter: float,
    texture_weight: float,
    depth_weight: float,
    bbox_weight: float,
) -> dict[str, float]:
    uv, ok = _project(K, pts_cam)
    h, w = mask.shape[:2]
    xs = np.rint(uv[:, 0]).astype(np.int64)
    ys = np.rint(uv[:, 1]).astype(np.int64)
    inb = ok & (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
    if not np.any(inb):
        return {
            "score": -1.0e6,
            "mask_f1": 0.0,
            "mask_precision": 0.0,
            "mask_recall": 0.0,
            "bbox_center_px": 1.0e6,
            "depth_abs_norm_median": 1.0,
            "texture_l1_median": 1.0,
            "texture_valid": 0.0,
            "proj_valid_frac": 0.0,
        }
    x = xs[inb]
    y = ys[inb]
    hit = mask[y, x] > 0
    precision = float(np.mean(hit))
    if np.any(hit):
        pix = np.unique(y[hit].astype(np.int64) * int(w) + x[hit].astype(np.int64))
        recall = float(min(1.0, len(pix) / max(float((mask > 0).sum()), 1.0)))
    else:
        recall = 0.0
    f1 = 2.0 * precision * recall / max(precision + recall, 1.0e-12)

    bbox_center_px = 1.0e3
    if np.any(inb):
        pc = np.asarray([(float(x.min()) + float(x.max())) * 0.5, (float(y.min()) + float(y.max())) * 0.5])
        gc = np.asarray(_bbox_center(mask, K))
        bbox_center_px = float(np.linalg.norm(pc - gc))

    z_obs = depth[y, x].astype(np.float64) / float(depth_scale)
    dz_ok = (z_obs > 1.0e-6) & hit
    if np.any(dz_ok):
        dz = np.abs(z_obs[dz_ok] - pts_cam[inb][dz_ok, 2]) / max(float(diameter), 1.0e-6)
        depth_med = float(np.median(dz))
    else:
        depth_med = 1.0

    tex_l1 = 1.0
    tex_valid = 0
    if rgb is not None and xyz_rgb is not None and float(texture_weight) > 0.0 and np.any(hit):
        rgb_f = rgb.astype(np.float64) / 255.0
        idx_inb = np.nonzero(inb)[0]
        idx_hit = idx_inb[hit]
        obs = rgb_f[ys[idx_hit], xs[idx_hit], ::-1]
        ref = np.clip(xyz_rgb[idx_hit], 0.0, 1.0)
        l1 = np.mean(np.abs(obs - ref), axis=1)
        if len(l1):
            tex_l1 = float(np.median(l1))
            tex_valid = int(len(l1))

    score = (
        float(f1)
        - float(depth_weight) * min(1.0, depth_med)
        - float(bbox_weight) * min(1.0, bbox_center_px / max(float(K[0, 0]), 1.0))
        + float(texture_weight) * (1.0 - min(1.0, tex_l1 / 0.35))
        + 0.05 * float(np.mean(inb))
    )
    return {
        "score": float(score),
        "mask_f1": float(f1),
        "mask_precision": float(precision),
        "mask_recall": float(recall),
        "bbox_center_px": float(bbox_center_px),
        "depth_abs_norm_median": float(depth_med),
        "texture_l1_median": float(tex_l1),
        "texture_valid": float(tex_valid),
        "proj_valid_frac": float(np.mean(inb)),
    }

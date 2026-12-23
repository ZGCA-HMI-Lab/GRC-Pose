"""Render object views and map crop coordinates to the object surface."""

from __future__ import annotations
import os
import math
from typing import Any
import numpy as np
import cv2


def _ensure_egl() -> None:
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")


def _load_pyrender() -> tuple[Any, Any]:
    _ensure_egl()
    import pyrender
    import trimesh

    return pyrender, trimesh


def _bbox(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def _expand_square(
    box: tuple[int, int, int, int], hw: tuple[int, int], expand: float
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    h, w = hw
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    side = max(float(x2 - x1 + 1), float(y2 - y1 + 1), 8.0) * float(expand)
    nx1 = max(0, int(math.floor(cx - 0.5 * side)))
    ny1 = max(0, int(math.floor(cy - 0.5 * side)))
    nx2 = min(w - 1, int(math.ceil(cx + 0.5 * side)))
    ny2 = min(h - 1, int(math.ceil(cy + 0.5 * side)))
    return nx1, ny1, nx2, ny2


def _masked_crop(
    rgb_bgr: np.ndarray, mask: np.ndarray, box: tuple[int, int, int, int], size: int
) -> tuple[np.ndarray, np.ndarray]:
    x1, y1, x2, y2 = box
    rgb = rgb_bgr[:, :, ::-1].copy()
    m = mask.astype(bool)
    white = np.full_like(rgb, 255)
    white[m] = rgb[m]
    crop = white[y1 : y2 + 1, x1 : x2 + 1]
    mc = m[y1 : y2 + 1, x1 : x2 + 1].astype(np.uint8) * 255
    crop = cv2.resize(crop, (int(size), int(size)), interpolation=cv2.INTER_AREA)
    mc = cv2.resize(mc, (int(size), int(size)), interpolation=cv2.INTER_NEAREST)
    return crop, mc


def _cv_to_gl() -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[1, 1] = -1.0
    T[2, 2] = -1.0
    return T


def _pose_template(
    R: np.ndarray, xyz: np.ndarray, image_size: int, fill_frac: float, fx: float
) -> np.ndarray:
    center = np.median(xyz, axis=0)
    rad = float(np.linalg.norm(xyz - center[None], axis=1).max())
    z = max(0.05, float(fx) * rad / max(float(image_size) * float(fill_frac) * 0.5, 1.0))
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = np.asarray([0.0, 0.0, z], dtype=np.float64) - R @ center
    return T


def _render_template(
    mesh: Any,
    T_cv_obj: np.ndarray,
    size: int,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    renderer: Any,
    pyrender: Any,
) -> tuple[np.ndarray, np.ndarray]:
    scene = pyrender.Scene(bg_color=[255, 255, 255, 0], ambient_light=[0.85, 0.85, 0.85])
    pm = pyrender.Mesh.from_trimesh(mesh, smooth=False)
    scene.add(pm, pose=_cv_to_gl() @ T_cv_obj)
    camera = pyrender.IntrinsicsCamera(
        fx=float(fx), fy=float(fy), cx=float(cx), cy=float(cy), znear=0.01, zfar=10.0
    )
    scene.add(camera, pose=np.eye(4))
    light_pose = np.eye(4)
    scene.add(pyrender.DirectionalLight(color=np.ones(3), intensity=2.5), pose=light_pose)
    color, depth = renderer.render(scene)
    return color[:, :, :3].astype(np.uint8), depth.astype(np.float32)


def _object_point_from_template_depth(
    kp_xy: tuple[float, float], depth: np.ndarray, T_cv_obj: np.ndarray, Kt: np.ndarray
) -> np.ndarray | None:
    u = int(round(float(kp_xy[0])))
    v = int(round(float(kp_xy[1])))
    h, w = depth.shape[:2]
    if u < 0 or u >= w or v < 0 or v >= h:
        return None
    z = float(depth[v, u])
    if not math.isfinite(z) or z <= 1.0e-6:
        # Search a small window because SIFT keypoints may lie between rendered pixels.
        r = 2
        y1, y2 = max(0, v - r), min(h, v + r + 1)
        x1, x2 = max(0, u - r), min(w, u + r + 1)
        vals = depth[y1:y2, x1:x2]
        nz = vals[vals > 1.0e-6]
        if len(nz) == 0:
            return None
        z = float(np.median(nz))
    # PyRender camera uses OpenGL camera coordinates. Convert back to CV camera.
    x_gl = (float(kp_xy[0]) - float(Kt[0, 2])) * z / float(Kt[0, 0])
    y_gl = -(float(kp_xy[1]) - float(Kt[1, 2])) * z / float(Kt[1, 1])
    p_gl = np.asarray([x_gl, y_gl, -z, 1.0], dtype=np.float64)
    T_gl_obj = _cv_to_gl() @ T_cv_obj
    p_obj = np.linalg.inv(T_gl_obj) @ p_gl
    if not np.all(np.isfinite(p_obj[:3])):
        return None
    return p_obj[:3].astype(np.float32)

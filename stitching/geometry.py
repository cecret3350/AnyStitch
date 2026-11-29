"""Construct the two independent source-to-panorama coordinate maps used by FLUX."""
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image


@dataclass
class View:
    rgb: np.ndarray
    depth: np.ndarray
    K: np.ndarray
    R: np.ndarray
    T: np.ndarray


def estimate_views(paths, model):
    images = [cv2.imread(str(p))[:, :, [2, 1, 0]] for p in paths]
    h, w = images[0].shape[:2]
    scale = 1024 / max(w, h)
    size = tuple(max(16, ((int(n * scale) + 8) // 16) * 16) for n in (w, h))
    images = [cv2.resize(rgb, size, interpolation=cv2.INTER_LANCZOS4) for rgb in images]
    prediction = model.inference(images)
    if np.asarray(prediction.intrinsics).shape != (len(images), 3, 3):
        raise ValueError("Expected one DA3 intrinsic matrix per input view.")
    views = []
    for i, rgb in enumerate(images):
        h, w = rgb.shape[:2]
        ph, pw = prediction.processed_images[i].shape[:2]
        K = np.array(prediction.intrinsics[i], dtype=np.float64)
        K[0] *= w / pw
        K[1] *= h / ph
        E = prediction.extrinsics[i]
        views.append(View(rgb, cv2.resize(prediction.depth[i], (w, h)), K, E[:, :3], E[:, 3]))
    return views


def reference_view(views, target):
    return views[{"first": 0, "mid": len(views) // 2, "last": -1}[target]]


def target_camera(views, target):
    if target != "avg":
        view = reference_view(views, target)
        return -view.T @ view.R, view.R.T
    center = np.stack([-v.T @ v.R for v in views]).mean(axis=0)
    u, _, vt = np.linalg.svd(np.stack([v.R for v in views]).mean(axis=0))
    rotation = u @ vt
    if np.linalg.det(rotation) < 0:
        u[:, -1] *= -1
        rotation = u @ vt
    return center, rotation.T


def project(points, mode, width, height, focal, scale, *, focal_y):
    x, y, z = points.T
    if mode in ("cylindrical", "equirectangular"):
        sphere = mode == "equirectangular"
        radius = np.sqrt(x**2 + y**2 + z**2) if sphere else np.sqrt(x**2 + z**2)
        keep = radius > 0.05
        u = focal * np.arctan2(x[keep], z[keep]) + focal * np.pi
        ratio = y[keep] / (radius[keep] + 1e-8)
        v = focal * (np.arcsin(np.clip(ratio, -1, 1)) if sphere else ratio) + focal * np.pi / 2
        return np.stack([u, v], axis=1), keep
    if mode == "vertical_plane":
        keep = np.isfinite(x) & np.isfinite(y)
        u, v = scale * x[keep], scale * y[keep]
    elif mode in ("rectilinear", "pushbroom"):
        keep = z > 0.1
        u = focal * (x[keep] / z[keep]) if mode == "rectilinear" else scale * x[keep]
        fy = focal_y if mode == "rectilinear" else focal
        v = fy * (y[keep] / z[keep])
    else:
        raise ValueError(f"Unknown projection: {mode}")
    return np.stack([u + width / 2, v + height / 2], axis=1), keep


def splat(view, depth, camera, mode, size, focal, scale, *, focal_y):
    """Return the dense source map and its discrete RGB projection for cropping."""
    w, h = size
    rows, cols = depth.shape
    u, v = np.meshgrid(np.arange(cols), np.arange(rows))
    valid = depth.ravel() > 0
    u, v, z = u.ravel()[valid], v.ravel()[valid], depth.ravel()[valid]
    x = (u - view.K[0, 2]) * z / view.K[0, 0]
    y = (v - view.K[1, 2]) * z / view.K[1, 1]
    local = np.stack([x, y, z], axis=1)
    world = (local - view.T) @ view.R
    center, rotation = camera
    uv, keep = project((world - center) @ rotation, mode, w, h, focal, scale, focal_y=focal_y)
    coords = np.full((rows, cols, 2), -1.0, dtype=np.float32)
    coords[v[keep], u[keep]] = uv
    px, py = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
    inside = (px >= 0) & (px < w) & (py >= 0) & (py < h)
    canvas = np.zeros((h, w, 3), dtype=np.uint8)
    canvas[py[inside], px[inside]] = view.rgb.reshape(-1, 3)[valid][keep][inside]
    return coords, canvas


def bounds(images):
    # Preserve the historical uint8 sum, including wraparound on overlaps.
    y, x = np.where(sum(images).sum(axis=2) > 0)
    if not len(x):
        raise ValueError("No projected pixels on the canvas")
    return x.min(), x.max() + 1, y.min(), y.max() + 1


def align16(n):
    return n + (-n % 16)


def project_views(views, mode, target):
    camera = target_camera(views, target)
    K = (np.median(np.stack([v.K for v in views]), axis=0) if target == "avg"
         else reference_view(views, target).K)
    focal, focal_y = K[0, 0], K[1, 1]
    canvas = int(2 * np.pi * focal), int(np.pi * (focal_y if mode == "rectilinear" else focal))
    medians = [np.median(v.depth[v.depth > 0]) if (v.depth > 0).any() else np.nan for v in views]
    scale = 1.0
    if mode in ("pushbroom", "vertical_plane"):
        valid = [m for m in medians if not np.isnan(m)]
        scale = focal / (np.mean(valid) if valid else 10.0)
    projections = [[], []]
    maps = [[], []]
    for view, median in zip(views, medians):
        flat = np.full_like(view.depth, 3 if np.isnan(median) or median < 0 else median)
        for group, depth in enumerate((flat, view.depth)):
            coords, rgb = splat(view, depth, camera, mode, canvas, focal, scale, focal_y=focal_y)
            maps[group].append(coords)
            projections[group].append(rgb)

    crops = [bounds(group) for group in projections]
    left, right, top, bottom = crops[1]
    content = right - left, bottom - top
    images = [Image.fromarray(v.rgb) for v in views]
    for group, (left, right, top, bottom) in enumerate(crops):
        projections[group] = [p[top:bottom, left:right] for p in projections[group]]
        for i, coords in enumerate(maps[group]):
            # Each depth map has its own crop origin. Padding at generation
            # time adds pixels only on the right/bottom; it does not scale UVs.
            coords[..., 0] -= left
            coords[..., 1] -= top
            h, w = coords.shape[:2]
            tokens = cv2.resize(coords, (w // 16, h // 16), interpolation=cv2.INTER_LINEAR) / 16
            tokens[tokens < 0] = 1000
            maps[group][i] = tokens
    return images, maps, content, projections

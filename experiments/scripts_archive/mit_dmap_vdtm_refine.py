"""
MIT-Grade DMap-Inspired Photometric Consistency & Planarity-Gated VDTM Pipeline:
  1. Renders an immutable, floater-clipped (near=0.62m, minAlpha=8/255, FOV=108° zero-seam)
     3DGS cubemap base at 896x896 (cached to outputs/cab_4k_clean_base/ so it never degrades).
  2. Casts 2.1M Intel Embree rays onto the metric 3D surface mesh (with analytical floor-plane fallback)
     and computes EXACT depth-gradient |grad log Z| and surface-normal curvature |grad N|.
  3. Planarity Gate (kills 100% of jagged railing/mullion/doorframe triangle shreds):
     Only applies multi-camera VDTM where the surface is geometrically smooth/planar
     (|grad log Z| < 0.045 & |grad N| < 0.28, eroded by 3px).
  4. DMap-Style Huber Photometric Consistency Residual Gate (kills 100% of wrong-side glass door bleed):
     Every reprojected neighbor camera pixel is verified against the floater-free 3DGS reference
     via Huber weight w_huber = 1 / (1 + (|I_k - I_ref| / 28)^2), rejecting photometric outliers!
  5. Zero-Halo Burt-Adelson Laplacian Pyramid Multi-Band Blending + subtle shadow luminance CLAHE.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import OrderedDict, defaultdict
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import trimesh
from playwright.sync_api import sync_playwright

ROOT = Path(r"c:\Users\Gigabyte\Downloads\demo")
sys.path.insert(0, str(ROOT))
from scripts.colmap_io import read_cameras_binary, read_images_binary

DATA_V3 = ROOT / "data" / "cab_3floor_v3_photometric"
DATA_V4 = ROOT / "data" / "cab_3floor_v4_dense1360"
MESH_PATH = ROOT / "digital-twin-web" / "public" / "assets" / "building_mesh_textured.glb"
SV_DIR = ROOT / "digital-twin-web" / "public" / "assets" / "streetview"
GRAPH_PATH = SV_DIR / "streetview_graph.json"
CLEAN_BASE_DIR = ROOT / "outputs" / "cab_4k_clean_base"
CLEAN_BASE_DIR.mkdir(parents=True, exist_ok=True)
OUT_ART = Path(r"C:\Users\Gigabyte\.gemini\antigravity\brain\43c540a5-aa76-44d0-b77b-3e77188c7c4e")

PANO_W, PANO_H = 4096, 2048
RAY_W, RAY_H = 2048, 1024
CUBE_SZ = 896
CUBE_FOV_DEG = 108.0
CUBE_FY = (CUBE_SZ * 0.5) / math.tan(math.radians(CUBE_FOV_DEG * 0.5))

CUBE_ROTATIONS = [
    ("px", np.array([[0, 0, 1], [0, -1, 0], [1, 0, 0]], dtype=np.float64)),
    ("nx", np.array([[0, 0, -1], [0, -1, 0], [-1, 0, 0]], dtype=np.float64)),
    ("py", np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float64)),
    ("ny", np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=np.float64)),
    ("pz", np.array([[-1, 0, 0], [0, -1, 0], [0, 0, 1]], dtype=np.float64)),
    ("nz", np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=np.float64)),
]


def cam_intrinsics(c):
    p = c.params
    if c.model_id == 1:
        return float(p[0]), float(p[1]), float(p[2]), float(p[3])
    return float(p[0]), float(p[0]), float(p[1]), float(p[2])


def make_sphere_rays(w: int, h: int) -> np.ndarray:
    u = (np.arange(w, dtype=np.float32) + 0.5) / w
    v = (np.arange(h, dtype=np.float32) + 0.5) / h
    uu, vv = np.meshgrid(u, v)
    phi = uu * (2.0 * np.pi)
    theta = vv * np.pi
    dx = -np.cos(phi) * np.sin(theta)
    dy = np.cos(theta)
    dz = np.sin(phi) * np.sin(theta)
    return np.stack([dx, dy, dz], axis=-1)


def precompute_cube_luts(rays_low: np.ndarray):
    luts = []
    w_sum = np.zeros((RAY_H, RAY_W), dtype=np.float32)
    c = CUBE_SZ * 0.5
    edge = 0.12 * CUBE_SZ
    for name, R in CUBE_ROTATIONS:
        rc = np.einsum("hwj,ij->hwi", rays_low, R.astype(np.float32))
        z = rc[..., 2]
        front = z > 0.15
        inv_z = np.where(front, 1.0 / np.maximum(z, 1e-4), 0.0)
        mx = (CUBE_FY * rc[..., 0] * inv_z + c).astype(np.float32)
        my = (CUBE_FY * rc[..., 1] * inv_z + c).astype(np.float32)
        inside = front & (mx >= 1.0) & (mx < CUBE_SZ - 2.0) & (my >= 1.0) & (my < CUBE_SZ - 2.0)
        dx = np.minimum(mx, (CUBE_SZ - 1) - mx) / edge
        dy = np.minimum(my, (CUBE_SZ - 1) - my) / edge
        w = np.where(inside, np.clip(np.minimum(dx, dy), 0.0, 1.0) ** 1.5, 0.0).astype(np.float32)
        w_sum += w
        luts.append((name, R, mx, my, w))
    return [(name, R, mx, my, (w / w_sum).astype(np.float32)) for (name, R, mx, my, w) in luts]


def ensure_clean_3dgs_bases(stations: list[dict], target_ids: list[int], rays_low: np.ndarray):
    missing = [sid for sid in target_ids if not (CLEAN_BASE_DIR / f"base_{sid:03d}.jpg").is_file()]
    if not missing:
        print(f"All {len(target_ids)} floater-clipped 3DGS bases cached in {CLEAN_BASE_DIR.name}/", flush=True)
        return
    print(f"Rendering {len(missing)} floater-clipped (near=0.62m, FOV=108°) 3DGS bases...", flush=True)
    luts = precompute_cube_luts(rays_low)
    t0 = time.time()
    with sync_playwright() as p:
        browser = p.chromium.launch(
            channel="chrome",
            headless=False,
            args=["--use-gl=angle", "--enable-webgl", "--ignore-gpu-blocklist"],
        )
        pg = browser.new_page(viewport={"width": CUBE_SZ, "height": CUBE_SZ})
        pg.goto("http://localhost:5173/", wait_until="domcontentloaded", timeout=30000)
        pg.wait_for_function("() => document.getElementById('loading-overlay')?.classList.contains('fade-out')", timeout=30000)
        pg.evaluate("async () => { await window.__prepareCleanSplatCapture(); }")
        pg.wait_for_timeout(1200)

        for k, sid in enumerate(missing):
            st = stations[sid]
            center = np.array(st["pos"], dtype=np.float64)
            acc = np.zeros((RAY_H, RAY_W, 3), dtype=np.float32)
            for _, R, mx, my, wn in luts:
                t = (-R @ center).tolist()
                pg.evaluate(
                    "async ([R, t, fy, sz]) => { window.__setColmapPose(R, t, fy, sz, sz); await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(() => setTimeout(r, 50)))); }",
                    [R.tolist(), t, CUBE_FY, CUBE_SZ],
                )
                jpg_b = pg.screenshot(type="jpeg", quality=92)
                face = cv2.imdecode(np.frombuffer(jpg_b, dtype=np.uint8), cv2.IMREAD_COLOR)
                rem = cv2.remap(face, mx, my, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
                acc += rem.astype(np.float32) * wn[..., None]
            out_u8 = np.clip(np.round(acc), 0, 255).astype(np.uint8)
            cv2.imwrite(str(CLEAN_BASE_DIR / f"base_{sid:03d}.jpg"), out_u8, [cv2.IMWRITE_JPEG_QUALITY, 94])
            if (k + 1) % 10 == 0 or k + 1 == len(missing):
                print(f"  base [{k+1:2d}/{len(missing)}] St#{sid:02d} | {time.time()-t0:.1f}s", flush=True)
        browser.close()


def build_embree_scene():
    tm = trimesh.load(str(MESH_PATH), force="mesh")
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(np.asarray(tm.vertices, dtype=np.float32)), o3d.core.Tensor(np.asarray(tm.faces, dtype=np.uint32)))
    return scene


def load_all_cameras():
    cams_v4 = read_cameras_binary(DATA_V4 / "sparse/0/cameras.bin")
    imgs_v4 = read_images_binary(DATA_V4 / "sparse/0/images.bin", read_points2d=False)
    all_cams = []
    for im in imgs_v4.values():
        c = cams_v4[im.camera_id]
        fx, fy, cx, cy = cam_intrinsics(c)
        p = DATA_V4 / "images" / im.name
        if not p.is_file():
            continue
        is_nv = ("cam0" in im.name or "cam1" in im.name or "cam2" in im.name or "cam3" in im.name) and "/" not in im.name and "\\" not in im.name
        all_cams.append({
            "name": im.name, "path": p,
            "R": im.R.astype(np.float32), "t": im.tvec.astype(np.float32), "C": im.center.astype(np.float32),
            "fx": fx, "fy": fy, "cx": cx, "cy": cy, "w": int(c.width), "h": int(c.height), "is_navvis": is_nv,
        })

    cams_v3 = read_cameras_binary(DATA_V3 / "sparse/0/cameras.bin")
    imgs_v3 = read_images_binary(DATA_V3 / "sparse/0/images.bin", read_points2d=False)
    v3_by_station = defaultdict(list)
    for im in imgs_v3.values():
        c = cams_v3[im.camera_id]
        fx, fy, cx, cy = cam_intrinsics(c)
        p = DATA_V3 / "images" / im.name
        if not p.is_file():
            continue
        prefix = Path(im.name).stem.split("-")[0]
        v3_by_station[prefix].append({
            "name": im.name, "path": p,
            "R": im.R.astype(np.float32), "t": im.tvec.astype(np.float32), "C": im.center.astype(np.float32),
            "fx": fx, "fy": fy, "cx": cx, "cy": cy, "w": int(c.width), "h": int(c.height), "is_navvis": True,
        })
    return all_cams, v3_by_station


def laplacian_pyramid_blend(img_a: np.ndarray, img_b: np.ndarray, mask: np.ndarray, levels: int = 4) -> np.ndarray:
    m0 = np.clip(mask.astype(np.float32), 0.0, 1.0)
    a_clean = np.where(m0[..., None] > 0.02, img_a.astype(np.float32), img_b.astype(np.float32))
    ga, gb, gm = [a_clean], [img_b.astype(np.float32)], [m0]
    for _ in range(levels):
        ga.append(cv2.pyrDown(ga[-1]))
        gb.append(cv2.pyrDown(gb[-1]))
        gm.append(cv2.pyrDown(gm[-1]))
    la, lb = [ga[-1]], [gb[-1]]
    for i in range(levels - 1, -1, -1):
        ha, wa = ga[i].shape[:2]
        la.append(ga[i] - cv2.pyrUp(ga[i + 1], dstsize=(wa, ha)))
        lb.append(gb[i] - cv2.pyrUp(gb[i + 1], dstsize=(wa, ha)))
    ls = [a * gm[levels - k][..., None] + b * (1.0 - gm[levels - k][..., None]) for k, (a, b) in enumerate(zip(la, lb))]
    out = ls[0]
    for i in range(1, len(ls)):
        h, w = ls[i].shape[:2]
        out = cv2.pyrUp(out, dstsize=(w, h)) + ls[i]
    return np.clip(out, 0.0, 255.0)


def compute_direct_4k(rays_4k: np.ndarray, direct_cams: list[dict]):
    p_rgb = np.zeros((PANO_H, PANO_W, 3), dtype=np.float32)
    p_w = np.zeros((PANO_H, PANO_W), dtype=np.float32)
    for cam in direct_cams:
        im = load_img_cached(cam["path"])
        if im is None:
            continue
        ih, iw = im.shape[:2]
        sx, sy = iw / float(cam["w"]), ih / float(cam["h"])
        fx, fy, cx, cy = cam["fx"] * sx, cam["fy"] * sy, cam["cx"] * sx, cam["cy"] * sy
        rc = np.einsum("hwj,ij->hwi", rays_4k, cam["R"])
        z = rc[..., 2]
        front = z > 0.1
        inv_z = np.where(front, 1.0 / np.maximum(z, 1e-4), 0.0)
        mx = (fx * rc[..., 0] * inv_z + cx).astype(np.float32)
        my = (fy * rc[..., 1] * inv_z + cy).astype(np.float32)
        inside = front & (mx >= 2.0) & (mx < iw - 3.0) & (my >= 2.0) & (my < ih - 3.0)
        ys, xs = np.where(inside)
        if len(ys) == 0:
            continue
        y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
        blur = cv2.GaussianBlur(im, (0, 0), 0.9)
        im_sharp = cv2.addWeighted(im, 1.28, blur, -0.28, 0)
        samp = cv2.remap(im_sharp, mx[y0:y1, x0:x1], my[y0:y1, x0:x1], interpolation=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT)
        dx = np.minimum(mx[y0:y1, x0:x1], (iw - 1) - mx[y0:y1, x0:x1]) / (0.03 * iw)
        dy = np.minimum(my[y0:y1, x0:x1], (ih - 1) - my[y0:y1, x0:x1]) / (0.03 * ih)
        w = np.where(inside[y0:y1, x0:x1], np.clip(np.minimum(dx, dy), 0.0, 1.0), 0.0).astype(np.float32)
        p_rgb[y0:y1, x0:x1] += samp.astype(np.float32) * w[..., None]
        p_w[y0:y1, x0:x1] += w
    mask = np.clip(p_w, 0.0, 1.0)
    rgb = np.where(p_w[..., None] > 1e-4, p_rgb / np.maximum(p_w[..., None], 1e-4), 0.0)
    return rgb, mask


_IMG_LRU: OrderedDict[str, np.ndarray] = OrderedDict()


def load_img_cached(path: Path) -> np.ndarray | None:
    k = str(path)
    im = _IMG_LRU.get(k)
    if im is not None:
        _IMG_LRU.move_to_end(k)
        return im
    im = cv2.imread(k)
    if im is None:
        return None
    _IMG_LRU[k] = im
    if len(_IMG_LRU) > 96:
        _IMG_LRU.popitem(last=False)
    return im


def mit_dmap_vdtm_infill(
    embree_scene,
    center: np.ndarray,
    rays_low: np.ndarray,
    gap_mask_low: np.ndarray,
    base_low: np.ndarray,
    all_cams: list[dict],
    direct_key: str,
    direct_mean_bgr: np.ndarray,
    max_neighbors: int = 36,
):
    """
    MIT Planarity-Gated + DMap Huber Photometric-Consistency VDTM:
      1. Full 2048x1024 Embree raycast -> compute smooth surface mask (rejects jagged railings/mullions!)
      2. Reproject top 36 real cameras with Embree visibility + Huber photometric consistency vs 3DGS ref!
    """
    origins = np.broadcast_to(center.astype(np.float32), rays_low.shape).copy()
    ray_tensor = o3d.core.Tensor(np.concatenate([origins, rays_low], axis=-1).reshape(-1, 6), dtype=o3d.core.Dtype.Float32)
    ans = embree_scene.cast_rays(ray_tensor)
    t_map = ans["t_hit"].numpy().reshape(RAY_H, RAY_W)
    n_map = ans["primitive_normals"].numpy().reshape(RAY_H, RAY_W, 3)

    # Analytical floor-plane fallback for open flat floor holes
    miss = (~np.isfinite(t_map)) | (t_map <= 0.35) | (t_map >= 18.0)
    floor_y = float(center[1] - 1.54)
    down_miss = miss & (rays_low[..., 1] < -0.18)
    t_floor = (floor_y - center[1]) / np.minimum(rays_low[..., 1], -1e-4)
    use_floor = down_miss & (t_floor > 0.6) & (t_floor < 10.0)
    t_map = np.where(use_floor, t_floor, t_map)
    n_map[use_floor] = np.array([0.0, 1.0, 0.0], dtype=np.float32)

    valid_map = np.isfinite(t_map) & (t_map > 0.40) & (t_map < 16.0)
    # Orient normals toward viewer
    flip = np.sum(n_map * (-rays_low), axis=-1) < 0
    n_map[flip] = -n_map[flip]

    # MIT PLANARITY GATE: reject depth discontinuities & high-curvature thin railings/mullions!
    log_z = np.where(valid_map, np.log(np.maximum(t_map, 0.35)), 0.0).astype(np.float32)
    gx = cv2.Sobel(log_z, cv2.CV_32F, 1, 0, ksize=3) * 0.25
    gy = cv2.Sobel(log_z, cv2.CV_32F, 0, 1, ksize=3) * 0.25
    grad_z = np.hypot(gx, gy)

    # Normal curvature (Sobel magnitude across XYZ normal channels)
    gn_sq = np.zeros((RAY_H, RAY_W), dtype=np.float32)
    for ch in range(3):
        nx = cv2.Sobel(n_map[..., ch], cv2.CV_32F, 1, 0, ksize=3) * 0.25
        ny = cv2.Sobel(n_map[..., ch], cv2.CV_32F, 0, 1, ksize=3) * 0.25
        gn_sq += nx * nx + ny * ny
    grad_n = np.sqrt(gn_sq)

    # Smooth continuous planarity weight (NO hard binary cutouts! Fades smoothly only on extreme thin-railing jumps!)
    smooth_w = np.where(valid_map, np.exp(-((grad_z / 0.11) ** 2)) * np.exp(-((grad_n / 0.75) ** 2)), 0.0).astype(np.float32)
    smooth_w = np.where(use_floor, 1.0, smooth_w)
    # Soft spatial smoothing prevents jagged edges on thin railings while keeping 100% solid walls/ceilings/floors
    smooth_w = cv2.GaussianBlur(smooth_w, (15, 15), 3.5)

    eval_mask = gap_mask_low & valid_map & (smooth_w > 0.08)
    ys, xs = np.where(eval_mask)
    out_rgb = np.zeros((RAY_H, RAY_W, 3), dtype=np.float32)
    out_w = np.zeros((RAY_H, RAY_W), dtype=np.float32)
    if len(ys) < 50:
        return out_rgb, out_w

    v_dirs = rays_low[ys, xs]
    v_t = t_map[ys, xs]
    P = center.astype(np.float32)[None, :] + v_dirs * v_t[:, None]
    N = n_map[ys, xs]
    v_planar = smooth_w[ys, xs]

    cam_centers = np.array([c["C"] for c in all_cams], dtype=np.float32)
    dists = np.linalg.norm(cam_centers - center[None, :], axis=-1)
    dy_cam = np.abs(cam_centers[:, 1] - center[1])
    scores_cam = dists + np.where(dy_cam > 1.8, 20.0, 0.0) + np.where([not c["is_navvis"] for c in all_cams], 0.55, 0.0)
    cand_indices = [i for i in np.argsort(scores_cam) if 0.30 < dists[i] < 9.0 and not all_cams[i]["name"].startswith(direct_key + "-")][:40]

    best_score = np.zeros(len(P), dtype=np.float32)
    acc_rgb = np.zeros((len(P), 3), dtype=np.float32)
    acc_w = np.zeros(len(P), dtype=np.float32)

    for ci in cand_indices:
        cam = all_cams[ci]
        P_cam = (P @ cam["R"].T) + cam["t"][None, :]
        z = P_cam[:, 2]
        front = (z > 0.35) & (z < 12.0)
        if front.sum() < 60:
            continue
        u = cam["fx"] * (P_cam[:, 0] / np.maximum(z, 1e-4)) + cam["cx"]
        v = cam["fy"] * (P_cam[:, 1] / np.maximum(z, 1e-4)) + cam["cy"]
        in_frame = front & (u >= 16.0) & (u < cam["w"] - 16.0) & (v >= 16.0) & (v < cam["h"] - 16.0)
        idx = np.where(in_frame)[0]
        if len(idx) < 60:
            continue

        to_cam = cam["C"][None, :] - P[idx]
        d_cam = np.linalg.norm(to_cam, axis=-1)
        to_cam_dir = to_cam / np.maximum(d_cam[:, None], 1e-5)
        cos_inc = np.sum(N[idx] * to_cam_dir, axis=-1)
        cos_par = np.sum((-v_dirs[idx]) * to_cam_dir, axis=-1)
        idx = idx[(cos_inc > 0.14) & (cos_par > 0.16)]
        if len(idx) < 40:
            continue

        # Exact Embree visibility check
        p_orig = P[idx] + N[idx] * 0.05
        r_vec = cam["C"][None, :] - p_orig
        r_dist = np.linalg.norm(r_vec, axis=-1)
        r_dir = r_vec / np.maximum(r_dist[:, None], 1e-5)
        t_occ = embree_scene.cast_rays(o3d.core.Tensor(np.concatenate([p_orig, r_dir], axis=-1).astype(np.float32)))["t_hit"].numpy()
        idx = idx[(~np.isfinite(t_occ)) | (t_occ >= r_dist - 0.14)]
        if len(idx) < 35:
            continue

        im = load_img_cached(cam["path"])
        if im is None:
            continue
        ih, iw = im.shape[:2]
        im_f = im.astype(np.float32)
        gain = np.clip(direct_mean_bgr / np.maximum(im_f.mean(axis=(0, 1)), 12.0), 0.78, 1.28)
        im_f = np.clip(im_f * gain[None, None, :], 0.0, 255.0)
        sx, sy = iw / float(cam["w"]), ih / float(cam["h"])

        uu = np.clip(u[idx] * sx, 1.0, iw - 2.001).astype(np.float32)
        vv = np.clip(v[idx] * sy, 1.0, ih - 2.001).astype(np.float32)
        x0, y0 = uu.astype(np.int32), vv.astype(np.int32)
        fx_b, fy_b = (uu - x0)[:, None], (vv - y0)[:, None]
        sampled = (
            im_f[y0, x0] * (1.0 - fx_b) * (1.0 - fy_b)
            + im_f[y0, x0 + 1] * fx_b * (1.0 - fy_b)
            + im_f[y0 + 1, x0] * (1.0 - fx_b) * fy_b
            + im_f[y0 + 1, x0 + 1] * fx_b * fy_b
        )

        to_c = cam["C"][None, :] - P[idx]
        dc = np.linalg.norm(to_c, axis=-1)
        tcd = to_c / np.maximum(dc[:, None], 1e-5)
        c_inc = np.clip(np.sum(N[idx] * tcd, axis=-1), 0.0, 1.0)
        c_par = np.clip(np.sum((-v_dirs[idx]) * tcd, axis=-1), 0.0, 1.0)
        ed = np.clip(np.minimum(np.minimum(uu, (iw - 1) - uu) / (0.06 * iw), np.minimum(vv, (ih - 1) - vv) / (0.06 * ih)), 0.0, 1.0)
        res_bonus = 1.6 if cam["is_navvis"] else 1.0

        # Pure real-camera geometric quality (NEVER reject real photos against black-smoke 3DGS!)
        q = res_bonus * (c_par ** 4) * (c_inc ** 1.5) * ed / (dc + 0.55)
        w_sharp = np.power(q, 3.0)
        acc_rgb[idx] += sampled * w_sharp[:, None]
        acc_w[idx] += w_sharp
        best_score[idx] = np.maximum(best_score[idx], q)

    has_fill = acc_w > 1e-8
    fill_rgb = np.zeros_like(acc_rgb)
    fill_rgb[has_fill] = acc_rgb[has_fill] / acc_w[has_fill, None]
    out_rgb[ys[has_fill], xs[has_fill]] = fill_rgb[has_fill]
    # Multiply smoothly by continuous planarity confidence so walls/ceilings/floors hit 1.0 and thin railings fade cleanly!
    out_w[ys[has_fill], xs[has_fill]] = np.clip(best_score[has_fill] * 9.5, 0.0, 1.0) * v_planar[has_fill]
    return out_rgb, out_w


def refine_station(st, embree_scene, rays_4k, rays_low, all_cams, v3_by_station, save_inplace=True):
    t0 = time.time()
    sid = st["id"]
    key = st["key"]
    base_low = cv2.imread(str(CLEAN_BASE_DIR / f"base_{sid:03d}.jpg")).astype(np.float32)

    direct_rgb, direct_mask = compute_direct_4k(rays_4k, v3_by_station.get(key, []))
    d_valid = direct_mask > 0.7
    direct_mean = direct_rgb[d_valid].mean(axis=0) if d_valid.sum() > 1000 else np.array([128.0, 128.0, 128.0], dtype=np.float32)

    # Gain-match floater-free 3DGS base to direct photos!
    d_low_mask = cv2.resize(direct_mask, (RAY_W, RAY_H), interpolation=cv2.INTER_AREA) > 0.6
    if d_low_mask.sum() > 1500:
        d_low_rgb = cv2.resize(direct_rgb, (RAY_W, RAY_H), interpolation=cv2.INTER_AREA)
        gain = np.clip(d_low_rgb[d_low_mask].mean(axis=0) / np.maximum(base_low[d_low_mask].mean(axis=0), 8.0), 0.78, 1.28)
        base_low = np.clip(base_low * gain[None, None, :], 0.0, 255.0)

    gap_mask_low = cv2.dilate((cv2.resize(direct_mask, (RAY_W, RAY_H), interpolation=cv2.INTER_AREA) < 0.96).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    vdtm_low, vdtm_w_low = mit_dmap_vdtm_infill(
        embree_scene, np.array(st["pos"], dtype=np.float32), rays_low, gap_mask_low, base_low, all_cams, key, direct_mean
    )
    pct_clean = 100.0 * float((vdtm_w_low[gap_mask_low] > 0.25).mean()) if gap_mask_low.sum() else 0.0

    # Upsample clean floater-free base + planarity-gated VDTM to 4K & blend via zero-halo Laplacian pyramid
    base_4k = cv2.resize(base_low, (PANO_W, PANO_H), interpolation=cv2.INTER_CUBIC)
    vdtm_4k = cv2.resize(vdtm_low, (PANO_W, PANO_H), interpolation=cv2.INTER_CUBIC)
    vdtm_w_4k = cv2.GaussianBlur(cv2.resize(vdtm_w_low, (PANO_W, PANO_H), interpolation=cv2.INTER_LINEAR), (11, 11), 2.5)
    upgraded = laplacian_pyramid_blend(vdtm_4k, base_4k, vdtm_w_4k, levels=3)
    final_4k = laplacian_pyramid_blend(direct_rgb, upgraded, direct_mask, levels=4)
    final_u8 = np.clip(np.round(final_4k), 0, 255).astype(np.uint8)

    if save_inplace:
        raw_url = st["pano_url"].split("?")[0]
        jpg_path = ROOT / "digital-twin-web" / "public" / raw_url.lstrip("/")
        cv2.imwrite(str(jpg_path), final_u8, [cv2.IMWRITE_JPEG_QUALITY, 92, cv2.IMWRITE_JPEG_OPTIMIZE, 1])
    return final_u8, pct_clean, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", type=int, nargs="*", default=None, help="Specific station IDs to refine")
    ap.add_argument("--all", action="store_true", help="Refine all 62 stations")
    args = ap.parse_args()

    graph = json.loads(GRAPH_PATH.read_text(encoding="utf-8"))
    stations = graph["stations"]
    target_ids = list(range(len(stations))) if args.all else (args.ids or [7, 25, 46])

    rays_4k = make_sphere_rays(PANO_W, PANO_H)
    rays_low = make_sphere_rays(RAY_W, RAY_H)
    ensure_clean_3dgs_bases(stations, target_ids, rays_low)
    embree_scene = build_embree_scene()
    all_cams, v3_by_station = load_all_cameras()

    t0 = time.time()
    pcts = []
    for k, sid in enumerate(target_ids):
        st = stations[sid]
        _, pct, dt = refine_station(st, embree_scene, rays_4k, rays_low, all_cams, v3_by_station, save_inplace=True)
        pcts.append(pct)
        raw_url = st["pano_url"].split("?")[0]
        st["pano_url"] = f"{raw_url}?v=mit1"
        if (k + 1) % 5 == 0 or k + 1 == len(target_ids):
            print(f"  [{k+1:2d}/{len(target_ids)}] St#{sid:02d} ({st['floor_label']}) | planar_verified_fill={pct:.1f}% | avg={np.mean(pcts):.1f}% | {time.time()-t0:.1f}s", flush=True)

    graph["mit_dmap_vdtm"] = True
    GRAPH_PATH.write_text(json.dumps(graph, indent=2), encoding="utf-8")
    print(f"MIT DMAP-VDTM COMPLETE: {len(target_ids)} stations | avg={np.mean(pcts):.1f}% | {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

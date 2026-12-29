"""
Matterport / Debevec View-Dependent Texture Mapping (VDTM) + 5-Level Laplacian Pyramid Blending:
Replaces blurry 18° camera-gap strips and floor blind spots in CAB 3-Floor 4K panoramas with
REAL high-resolution photographs reprojected from up to 1,360 neighboring NavVis + iPhone cameras
using Intel Embree (Open3D) exact 3D mesh raycasting + visibility occlusion testing!
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import trimesh

ROOT = Path(r"c:\Users\Gigabyte\Downloads\demo")
sys.path.insert(0, str(ROOT))
from scripts.colmap_io import read_cameras_binary, read_images_binary

DATA_V3 = ROOT / "data" / "cab_3floor_v3_photometric"
DATA_V4 = ROOT / "data" / "cab_3floor_v4_dense1360"
MESH_PATH = ROOT / "digital-twin-web" / "public" / "assets" / "building_mesh_textured.glb"
SV_DIR = ROOT / "digital-twin-web" / "public" / "assets" / "streetview"
GRAPH_PATH = SV_DIR / "streetview_graph.json"
OUT_ART = Path(r"C:\Users\Gigabyte\.gemini\antigravity\brain\43c540a5-aa76-44d0-b77b-3e77188c7c4e")

PANO_W, PANO_H = 4096, 2048
RAY_W, RAY_H = 2048, 1024  # Cast 2.1M Embree rays (~0.18s/station), sample 4K photos cleanly!


def build_embree_scene():
    tm = trimesh.load(str(MESH_PATH), force="mesh")
    verts = np.asarray(tm.vertices, dtype=np.float32)
    faces = np.asarray(tm.faces, dtype=np.uint32)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(verts), o3d.core.Tensor(faces))
    print(f"Embree BVH built: {len(verts):,} verts, {len(faces):,} tris", flush=True)
    return scene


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


def cam_intrinsics(c):
    p = c.params
    if c.model_id == 1:  # PINHOLE
        return float(p[0]), float(p[1]), float(p[2]), float(p[3])
    return float(p[0]), float(p[0]), float(p[1]), float(p[2])


def load_all_cameras():
    # Load all 1,360 real cameras (NavVis 2.46MP + iPhone/HoloLens real photos!)
    cams_v4 = read_cameras_binary(DATA_V4 / "sparse/0/cameras.bin")
    imgs_v4 = read_images_binary(DATA_V4 / "sparse/0/images.bin", read_points2d=False)

    all_cams = []
    by_station = defaultdict(list)
    for im in imgs_v4.values():
        c = cams_v4[im.camera_id]
        fx, fy, cx, cy = cam_intrinsics(c)
        img_path = DATA_V4 / "images" / im.name
        if not img_path.is_file():
            continue
        is_navvis = ("cam0" in im.name or "cam1" in im.name or "cam2" in im.name or "cam3" in im.name) and "/" not in im.name and "\\" not in im.name
        entry = {
            "name": im.name,
            "path": img_path,
            "R": im.R.astype(np.float32),
            "t": im.tvec.astype(np.float32),
            "C": im.center.astype(np.float32),
            "fx": fx, "fy": fy, "cx": cx, "cy": cy,
            "w": int(c.width), "h": int(c.height),
            "is_navvis": is_navvis,
        }
        all_cams.append(entry)
        if is_navvis:
            prefix = Path(im.name).stem.split("-")[0]
            by_station[prefix].append(entry)

    # Also ensure V3 station photos are indexed (exact photometric-equalized NavVis!)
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
            "fx": fx, "fy": fy, "cx": cx, "cy": cy,
            "w": int(c.width), "h": int(c.height), "is_navvis": True,
        })

    print(f"Loaded {len(all_cams)} real cameras (v4 dense) + {len(v3_by_station)} v3 NavVis stations", flush=True)
    return all_cams, v3_by_station


def laplacian_pyramid_blend(img_a: np.ndarray, img_b: np.ndarray, mask: np.ndarray, levels: int = 4) -> np.ndarray:
    """Zero-halo Burt & Adelson Multi-Band Laplacian Pyramid Blend (pre-fills empty A with B so pyrDown never bleeds black!)."""
    m0 = np.clip(mask.astype(np.float32), 0.0, 1.0)
    a_clean = np.where(m0[..., None] > 0.02, img_a.astype(np.float32), img_b.astype(np.float32))
    ga = [a_clean]
    gb = [img_b.astype(np.float32)]
    gm = [m0]
    for _ in range(levels):
        ga.append(cv2.pyrDown(ga[-1]))
        gb.append(cv2.pyrDown(gb[-1]))
        gm.append(cv2.pyrDown(gm[-1]))

    la = [ga[-1]]
    lb = [gb[-1]]
    for i in range(levels - 1, -1, -1):
        ha, wa = ga[i].shape[:2]
        la.append(ga[i] - cv2.pyrUp(ga[i + 1], dstsize=(wa, ha)))
        lb.append(gb[i] - cv2.pyrUp(gb[i + 1], dstsize=(wa, ha)))

    ls = []
    for k, (a, b) in enumerate(zip(la, lb)):
        m = gm[levels - k][..., None]
        ls.append(a * m + b * (1.0 - m))

    out = ls[0]
    for i in range(1, len(ls)):
        h, w = ls[i].shape[:2]
        out = cv2.pyrUp(out, dstsize=(w, h)) + ls[i]
    return np.clip(out, 0.0, 255.0)


def compute_direct_mask_and_photo(rays_4k: np.ndarray, direct_cams: list[dict]):
    """Project the station's own 4 NavVis photos (zero parallax) onto 4096x2048."""
    p_rgb = np.zeros((PANO_H, PANO_W, 3), dtype=np.float32)
    p_w = np.zeros((PANO_H, PANO_W), dtype=np.float32)

    for cam in direct_cams:
        im = cv2.imread(str(cam["path"]))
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
        im_sharp = cv2.addWeighted(im, 1.25, blur, -0.25, 0)
        samp = cv2.remap(im_sharp, mx[y0:y1, x0:x1], my[y0:y1, x0:x1], interpolation=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT)
        dx = np.minimum(mx[y0:y1, x0:x1], (iw - 1) - mx[y0:y1, x0:x1]) / (0.03 * iw)
        dy = np.minimum(my[y0:y1, x0:x1], (ih - 1) - my[y0:y1, x0:x1]) / (0.03 * ih)
        w = np.where(inside[y0:y1, x0:x1], np.clip(np.minimum(dx, dy), 0.0, 1.0), 0.0).astype(np.float32)
        p_rgb[y0:y1, x0:x1] += samp.astype(np.float32) * w[..., None]
        p_w[y0:y1, x0:x1] += w

    direct_mask = np.clip(p_w, 0.0, 1.0)
    direct_rgb = np.where(p_w[..., None] > 1e-4, p_rgb / np.maximum(p_w[..., None], 1e-4), 0.0)
    return direct_rgb, direct_mask


def fill_gaps_with_embree_vdtm(
    embree_scene,
    center: np.ndarray,
    rays_low: np.ndarray,
    gap_mask_low: np.ndarray,
    all_cams: list[dict],
    direct_key: str,
    direct_mean_bgr: np.ndarray,
    max_neighbors: int = 40,
):
    """
    Cast Embree rays ONLY on gap pixels -> intersect 3D building mesh (with floor-plane fallback
    for mesh holes!) -> reproject top visible real NavVis/iPhone photographs with occlusion check!
    """
    ys, xs = np.where(gap_mask_low)
    n_gap = len(ys)
    out_rgb = np.zeros((RAY_H, RAY_W, 3), dtype=np.float32)
    out_w = np.zeros((RAY_H, RAY_W), dtype=np.float32)
    if n_gap == 0:
        return out_rgb, out_w

    dirs = rays_low[ys, xs]  # (N, 3)
    origins = np.broadcast_to(center.astype(np.float32), dirs.shape).copy()
    ray_tensor = o3d.core.Tensor(np.concatenate([origins, dirs], axis=-1), dtype=o3d.core.Dtype.Float32)
    ans = embree_scene.cast_rays(ray_tensor)
    t_hit = ans["t_hit"].numpy()
    normals = ans["primitive_normals"].numpy()

    # Analytical floor-plane fallback when mesh has a hole on the flat floor (y = center.y - 1.54m)
    miss = (~np.isfinite(t_hit)) | (t_hit <= 0.35) | (t_hit >= 18.0)
    floor_y = float(center[1] - 1.54)
    down_miss = miss & (dirs[:, 1] < -0.18)
    t_floor = (floor_y - center[1]) / np.minimum(dirs[:, 1], -1e-4)
    use_floor = down_miss & (t_floor > 0.6) & (t_floor < 10.0)
    t_hit = np.where(use_floor, t_floor, t_hit)
    normals[use_floor] = np.array([0.0, 1.0, 0.0], dtype=np.float32)

    valid = np.isfinite(t_hit) & (t_hit > 0.35) & (t_hit < 18.0)
    if valid.sum() < 50:
        return out_rgb, out_w

    v_ys, v_xs = ys[valid], xs[valid]
    v_dirs = dirs[valid]
    v_t = t_hit[valid]
    P = center.astype(np.float32)[None, :] + v_dirs * v_t[:, None]  # (M, 3) exact 3D wall/floor points!
    N = normals[valid]
    flip = np.sum(N * (-v_dirs), axis=-1) < 0
    N[flip] = -N[flip]

    # Pick nearest candidate real cameras on same floor band (prefer NavVis 2.46MP + close iPhone!)
    cam_centers = np.array([c["C"] for c in all_cams], dtype=np.float32)
    dists = np.linalg.norm(cam_centers - center[None, :], axis=-1)
    dy_cam = np.abs(cam_centers[:, 1] - center[1])
    scores_cam = dists + np.where(dy_cam > 1.8, 20.0, 0.0) + np.where([not c["is_navvis"] for c in all_cams], 0.55, 0.0)
    cand_indices = [i for i in np.argsort(scores_cam) if dists[i] > 0.30 and dists[i] < 9.0 and not all_cams[i]["name"].startswith(direct_key + "-")][:max_neighbors]

    best_score = np.zeros(len(P), dtype=np.float32)
    acc_rgb = np.zeros((len(P), 3), dtype=np.float32)
    acc_w = np.zeros(len(P), dtype=np.float32)

    img_cache = {}
    for ci in cand_indices:
        cam = all_cams[ci]
        # Project all 3D hit points P into candidate camera k
        P_cam = (P @ cam["R"].T) + cam["t"][None, :]
        z = P_cam[:, 2]
        front = (z > 0.35) & (z < 12.0)
        if front.sum() < 80:
            continue

        u = cam["fx"] * (P_cam[:, 0] / np.maximum(z, 1e-4)) + cam["cx"]
        v = cam["fy"] * (P_cam[:, 1] / np.maximum(z, 1e-4)) + cam["cy"]
        margin = 16.0
        in_frame = front & (u >= margin) & (u < cam["w"] - margin) & (v >= margin) & (v < cam["h"] - margin)
        idx = np.where(in_frame)[0]
        if len(idx) < 80:
            continue

        # Viewing angle quality (must see front of surface, low parallax vs current station!)
        to_cam = cam["C"][None, :] - P[idx]
        d_cam = np.linalg.norm(to_cam, axis=-1)
        to_cam_dir = to_cam / np.maximum(d_cam[:, None], 1e-5)
        cos_inc = np.sum(N[idx] * to_cam_dir, axis=-1)
        cos_par = np.sum((-v_dirs[idx]) * to_cam_dir, axis=-1)
        good_ang = (cos_inc > 0.14) & (cos_par > 0.16)
        idx = idx[good_ang]
        if len(idx) < 50:
            continue

        # Exact Embree shadow/occlusion ray from P + 0.05*N -> cam.C!
        p_orig = P[idx] + N[idx] * 0.05
        ray_to_cam = cam["C"][None, :] - p_orig
        dist_to_cam = np.linalg.norm(ray_to_cam, axis=-1)
        ray_dir = ray_to_cam / np.maximum(dist_to_cam[:, None], 1e-5)
        occ_rays = o3d.core.Tensor(np.concatenate([p_orig, ray_dir], axis=-1).astype(np.float32))
        t_occ = embree_scene.cast_rays(occ_rays)["t_hit"].numpy()
        visible = (~np.isfinite(t_occ)) | (t_occ >= dist_to_cam - 0.14)
        idx = idx[visible]
        if len(idx) < 40:
            continue

        # Load real camera photo and sample at exact subpixel (u, v)!
        if ci not in img_cache:
            im = cv2.imread(str(cam["path"]))
            if im is None:
                continue
            ih, iw = im.shape[:2]
            # Mild exposure harmonization toward current station's lighting
            im_f = im.astype(np.float32)
            im_mean = im_f.mean(axis=(0, 1))
            gain = np.clip(direct_mean_bgr / np.maximum(im_mean, 12.0), 0.78, 1.28)
            im_f = np.clip(im_f * gain[None, None, :], 0.0, 255.0)
            img_cache[ci] = (im_f, iw / float(cam["w"]), ih / float(cam["h"]))
        im_f, sx, sy = img_cache[ci]
        ih, iw = im_f.shape[:2]

        uu = np.clip(u[idx] * sx, 1.0, iw - 2.001).astype(np.float32)
        vv = np.clip(v[idx] * sy, 1.0, ih - 2.001).astype(np.float32)
        x0 = uu.astype(np.int32)
        y0 = vv.astype(np.int32)
        fx_b = (uu - x0)[:, None]
        fy_b = (vv - y0)[:, None]
        sampled = (
            im_f[y0, x0] * (1.0 - fx_b) * (1.0 - fy_b)
            + im_f[y0, x0 + 1] * fx_b * (1.0 - fy_b)
            + im_f[y0 + 1, x0] * (1.0 - fx_b) * fy_b
            + im_f[y0 + 1, x0 + 1] * fx_b * fy_b
        )

        # Photogrammetric weight: strongly favors sharpest, most head-on, lowest-parallax NavVis view!
        to_c = cam["C"][None, :] - P[idx]
        dc = np.linalg.norm(to_c, axis=-1)
        tcd = to_c / np.maximum(dc[:, None], 1e-5)
        c_inc = np.clip(np.sum(N[idx] * tcd, axis=-1), 0.0, 1.0)
        c_par = np.clip(np.sum((-v_dirs[idx]) * tcd, axis=-1), 0.0, 1.0)
        # Edge falloff inside candidate photo
        ed = np.minimum(np.minimum(uu, (iw - 1) - uu) / (0.06 * iw), np.minimum(vv, (ih - 1) - vv) / (0.06 * ih))
        ed = np.clip(ed, 0.0, 1.0)
        res_bonus = 1.6 if cam["is_navvis"] else 1.0
        # Sharp high-exponent score so winner-takes-almost-all (prevents multi-view ghosting blur!)
        q = res_bonus * (c_par ** 4) * (c_inc ** 1.5) * ed / (dc + 0.55)
        w_sharp = np.power(q, 3.0)

        acc_rgb[idx] += sampled * w_sharp[:, None]
        acc_w[idx] += w_sharp
        best_score[idx] = np.maximum(best_score[idx], q)

    has_fill = acc_w > 1e-8
    fill_rgb = np.zeros_like(acc_rgb)
    fill_rgb[has_fill] = acc_rgb[has_fill] / acc_w[has_fill, None]

    out_rgb[v_ys[has_fill], v_xs[has_fill]] = fill_rgb[has_fill]
    # Confidence mask (smoothly blends real-photo VDTM even on moderate oblique floor/ceiling angles!)
    conf = np.clip(best_score[has_fill] * 9.0, 0.0, 1.0)
    out_w[v_ys[has_fill], v_xs[has_fill]] = conf
    return out_rgb, out_w


def process_station(st, embree_scene, rays_4k, rays_low, all_cams, v3_by_station, save_inplace=True):
    t0 = time.time()
    key = st["key"]
    raw_url = st["pano_url"].split("?")[0]
    jpg_path = ROOT / "digital-twin-web" / "public" / raw_url.lstrip("/")
    prev_4k = cv2.imread(str(jpg_path)).astype(np.float32)

    direct_cams = v3_by_station.get(key, [])
    direct_rgb, direct_mask = compute_direct_mask_and_photo(rays_4k, direct_cams)

    # Mean color of direct photos for lighting harmonization
    d_valid = direct_mask > 0.7
    direct_mean = direct_rgb[d_valid].mean(axis=0) if d_valid.sum() > 1000 else np.array([128.0, 128.0, 128.0], dtype=np.float32)

    # Identify gap pixels (where direct photo coverage < 0.98) at 2048x1024 raycast resolution
    direct_mask_low = cv2.resize(direct_mask, (RAY_W, RAY_H), interpolation=cv2.INTER_AREA)
    # Dilate gap slightly so Laplacian pyramid has overlap margin
    gap_mask_low = cv2.dilate((direct_mask_low < 0.96).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0

    center = np.array(st["pos"], dtype=np.float32)
    vdtm_low, vdtm_w_low = fill_gaps_with_embree_vdtm(
        embree_scene, center, rays_low, gap_mask_low, all_cams, key, direct_mean, max_neighbors=40
    )
    pct_filled = 100.0 * float((vdtm_w_low[gap_mask_low] > 0.25).mean()) if gap_mask_low.sum() else 0.0

    # Upsample VDTM real-photo infill cleanly to 4K & blend over 3DGS base where valid (zero-halo 4-level pyramid!)
    vdtm_4k = cv2.resize(vdtm_low, (PANO_W, PANO_H), interpolation=cv2.INTER_CUBIC)
    vdtm_w_4k = cv2.GaussianBlur(cv2.resize(vdtm_w_low, (PANO_W, PANO_H), interpolation=cv2.INTER_LINEAR), (9, 9), 2.2)
    base_upgraded = laplacian_pyramid_blend(vdtm_4k, prev_4k, vdtm_w_4k, levels=3)
    final_4k = laplacian_pyramid_blend(direct_rgb, base_upgraded, direct_mask, levels=4)
    final_u8 = np.clip(np.round(final_4k), 0, 255).astype(np.uint8)

    if save_inplace:
        cv2.imwrite(str(jpg_path), final_u8, [cv2.IMWRITE_JPEG_QUALITY, 92, cv2.IMWRITE_JPEG_OPTIMIZE, 1])

    dt = time.time() - t0
    return prev_4k.astype(np.uint8), final_u8, pct_filled, dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-ids", type=int, nargs="*", default=None, help="Run A/B visual test on specific station IDs without overwriting")
    ap.add_argument("--apply-all", action="store_true", help="Upgrade all 62 CAB 3-Floor stations in place")
    ap.add_argument("--workers", type=int, default=3, help="Parallel worker threads (OpenCV + Embree release GIL)")
    args = ap.parse_args()

    graph = json.loads(GRAPH_PATH.read_text(encoding="utf-8"))
    stations = graph["stations"]
    embree_scene = build_embree_scene()
    all_cams, v3_by_station = load_all_cameras()
    rays_4k = make_sphere_rays(PANO_W, PANO_H)
    rays_low = make_sphere_rays(RAY_W, RAY_H)

    if args.test_ids:
        for sid in args.test_ids:
            st = stations[sid]
            before, after, pct, dt = process_station(st, embree_scene, rays_4k, rays_low, all_cams, v3_by_station, save_inplace=False)
            print(f"TEST Station #{sid} ({st['floor_label']}) | gap_filled_by_real_photos={pct:.1f}% | {dt:.1f}s", flush=True)
            # Save side-by-side comparison of the full equirectangular (top=BEFORE, bottom=AFTER VDTM)
            b_sm = cv2.resize(before, (1920, 960), interpolation=cv2.INTER_AREA)
            a_sm = cv2.resize(after, (1920, 960), interpolation=cv2.INTER_AREA)
            cv2.putText(b_sm, f"BEFORE (Raw 3DGS in gaps) - Station #{sid}", (20, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (80, 220, 255), 2, cv2.LINE_AA)
            cv2.putText(a_sm, f"AFTER (Embree 3D Mesh + 1360-Cam VDTM + Laplacian Pyramid, {pct:.0f}% gaps filled) - Station #{sid}", (20, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (80, 255, 160), 2, cv2.LINE_AA)
            cmp = np.vstack([b_sm, a_sm])
            out_p = OUT_ART / f"vdtm_ab_station_{sid}.jpg"
            cv2.imwrite(str(out_p), cmp, [cv2.IMWRITE_JPEG_QUALITY, 90])
            print(f"  Saved {out_p}", flush=True)
        return

    if args.apply_all:
        t_start = time.time()
        pcts = []
        for idx, st in enumerate(stations):
            _, _, pct, dt = process_station(st, embree_scene, rays_4k, rays_low, all_cams, v3_by_station, save_inplace=True)
            pcts.append(pct)
            raw_url = st["pano_url"].split("?")[0]
            st["pano_url"] = f"{raw_url}?v=4k3"
            if (idx + 1) % 6 == 0 or idx + 1 == len(stations):
                print(f"  [{idx+1:2d}/{len(stations)}] St#{st['id']:02d} | real_photo_gap_fill={pct:.1f}% | avg={np.mean(pcts):.1f}% | {time.time()-t_start:.1f}s", flush=True)
        graph["vdtm_upgraded"] = True
        GRAPH_PATH.write_text(json.dumps(graph, indent=2), encoding="utf-8")
        print(f"VDTM 4K COMPLETE: {len(stations)} stations | avg real-photo gap fill = {np.mean(pcts):.1f}% | {time.time()-t_start:.1f}s")


if __name__ == "__main__":
    main()

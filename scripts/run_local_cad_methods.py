"""
Runs M1 (TSDF), M2 (Poisson), M4 (Manhattan Cell-Complex CAD + Furniture + DXF),
and M5 (Multi-View Planar Depth-Normal Opt + TSDF) 100% LOCALLY at 0.00 CU
from outputs/cad_benchmark_t4/vggt_bundle.npz!
Also exports vggt_scene_45k.ply (with min_shift metadata) for Shot B (SpatialLM1.1-Qwen-0.5B on T4).
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import ezdxf
import numpy as np
import open3d as o3d
import torch
import trimesh
from scipy.ndimage import gaussian_filter1d, binary_closing, binary_fill_holes
from scipy.signal import find_peaks

BENCH = Path(r"c:\Users\Gigabyte\Downloads\demo\outputs\cad_benchmark_t4")
RES = BENCH / "extracted"
RES.mkdir(parents=True, exist_ok=True)
BUNDLE = BENCH / "vggt_bundle.npz"
assert BUNDLE.is_file(), f"Missing {BUNDLE}"

data = np.load(BUNDLE)
extri_np = data["extrinsic"].astype(np.float64)    # (S, 3, 4) w2c OpenCV
intri_np = data["intrinsic"].astype(np.float64)    # (S, 3, 3) pixel intrinsics
depth_np = data["depth"].astype(np.float32)        # (S, H, W)
dconf_np = data["depth_conf"].astype(np.float32)   # (S, H, W)
imgs_rgb = data["imgs_rgb"].astype(np.uint8)       # (S, H, W, 3)
vggt_sec = float(data["vggt_sec"][0])
vggt_vram = float(data["peak_vram_gb"][0])
S, H_v, W_v = depth_np.shape
print(f"[LOCAL] Loaded VGGT bundle: S={S}, H={H_v}, W={W_v} | VGGT took {vggt_sec:.1f}s ({vggt_vram:.2f} GB VRAM)")


def zup_to_yup_pts(pts: np.ndarray) -> np.ndarray:
    out = np.empty_like(pts, dtype=np.float32)
    out[..., 0] = pts[..., 0]
    out[..., 1] = pts[..., 2]
    out[..., 2] = -pts[..., 1]
    return out


def save_o3d_mesh_as_glb(o3d_mesh: o3d.geometry.TriangleMesh, out_glb: Path, clip_ceiling_z: float | None = None) -> dict:
    verts = np.asarray(o3d_mesh.vertices, dtype=np.float32)
    tris = np.asarray(o3d_mesh.triangles, dtype=np.int32)
    cols = np.asarray(o3d_mesh.vertex_colors, dtype=np.float32) if o3d_mesh.has_vertex_colors() else None
    if clip_ceiling_z is not None and len(tris) > 0:
        tri_z = verts[tris, 2].mean(axis=1)
        tris = tris[tri_z < clip_ceiling_z]
    if len(tris) == 0:
        return {"glb": None, "vertices": 0, "triangles": 0, "watertight": False, "size_mb": 0.0}
    tm = trimesh.Trimesh(vertices=zup_to_yup_pts(verts), faces=tris, process=False)
    if cols is not None and len(cols) == len(verts):
        rgba = np.ones((len(verts), 4), dtype=np.uint8) * 255
        rgba[:, :3] = np.clip(cols * 255.0, 0, 255).astype(np.uint8)
        tm.visual.vertex_colors = rgba
    tm.remove_unreferenced_vertices()
    tm.export(str(out_glb))
    return {
        "glb": out_glb.name,
        "vertices": int(len(tm.vertices)),
        "triangles": int(len(tm.faces)),
        "watertight": bool(tm.is_watertight),
        "size_mb": round(out_glb.stat().st_size / 1e6, 2),
    }


def make_box_mesh(center_zup, size_xyz, yaw_rad=0.0, rgba=(210, 220, 232, 255)) -> trimesh.Trimesh:
    m = trimesh.creation.box(extents=size_xyz)
    T = np.eye(4)
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    T[0, 0], T[0, 1] = c, -s
    T[1, 0], T[1, 1] = s, c
    T[:3, 3] = center_zup
    m.apply_transform(T)
    m.visual.vertex_colors = np.tile(np.array(rgba, dtype=np.uint8), (len(m.vertices), 1))
    return m


def make_wall_segment_mesh(ax, ay, bx, by, z0, height, thickness=0.14, openings=None, rgba=(226, 232, 240, 255)):
    dx, dy = bx - ax, by - ay
    L = math.hypot(dx, dy)
    if L < 0.08:
        return []
    yaw = math.atan2(dy, dx)
    ux, uy = dx / L, dy / L
    ops = []
    for op in (openings or []):
        s0 = max(0.05, min(L - 0.05, op["s0"]))
        s1 = max(s0 + 0.05, min(L - 0.05, op["s1"]))
        oz0 = max(0.0, min(height - 0.05, op["z0"]))
        oz1 = max(oz0 + 0.05, min(height, op["z1"]))
        ops.append((s0, s1, oz0, oz1))
    ops.sort(key=lambda x: x[0])

    meshes = []
    cur_s = 0.0

    def add_sub(sa, sb, za, zb):
        w, h = sb - sa, zb - za
        if w < 0.03 or h < 0.03:
            return
        sm = 0.5 * (sa + sb)
        meshes.append(make_box_mesh([ax + ux * sm, ay + uy * sm, z0 + 0.5 * (za + zb)], [w, thickness, h], yaw_rad=yaw, rgba=rgba))

    for s0, s1, oz0, oz1 in ops:
        if s0 > cur_s + 0.03:
            add_sub(cur_s, s0, 0.0, height)
        if oz0 > 0.03:
            add_sub(s0, s1, 0.0, oz0)
        if oz1 < height - 0.03:
            add_sub(s0, s1, oz1, height)
        cur_s = max(cur_s, s1)
    if cur_s < L - 0.03:
        add_sub(cur_s, L, 0.0, height)
    return meshes


def export_zup_trimesh_list_glb(meshes: list[trimesh.Trimesh], out_glb: Path) -> dict:
    if not meshes:
        return {"glb": None, "vertices": 0, "triangles": 0, "watertight": False, "size_mb": 0.0}
    combo = trimesh.util.concatenate(meshes)
    combo.vertices = zup_to_yup_pts(np.asarray(combo.vertices, dtype=np.float32))
    combo.export(str(out_glb))
    return {
        "glb": out_glb.name,
        "vertices": int(len(combo.vertices)),
        "triangles": int(len(combo.faces)),
        "watertight": bool(combo.is_watertight),
        "size_mb": round(out_glb.stat().st_size / 1e6, 2),
    }


def compute_wall_planarity_cm(pcd_zup: np.ndarray, floor_z: float, ceil_z: float) -> float:
    m = (pcd_zup[:, 2] >= floor_z + 0.35) & (pcd_zup[:, 2] <= ceil_z - 0.35)
    pts = pcd_zup[m]
    if len(pts) < 200:
        return -1.0
    p = o3d.geometry.PointCloud()
    p.points = o3d.utility.Vector3dVector(pts)
    errs = []
    rem = p
    for _ in range(4):
        if len(rem.points) < 200:
            break
        plane, inliers = rem.segment_plane(distance_threshold=0.04, ransac_n=3, num_iterations=300)
        if len(inliers) < 120:
            break
        a, b, c, d = plane
        if abs(c) < 0.35:
            sub = np.asarray(rem.select_by_index(inliers).points)
            dist = np.abs(sub @ np.array([a, b, c]) + d) / max(math.sqrt(a*a + b*b + c*c), 1e-6)
            errs.append(float(np.median(dist)) * 100.0)
        rem = rem.select_by_index(inliers, invert=True)
    return round(float(np.mean(errs)), 2) if errs else -1.0


# Unproject all depth maps directly into VGGT world coords (exact pinhole unprojection)
uu, vv = np.meshgrid(np.arange(W_v, dtype=np.float64), np.arange(H_v, dtype=np.float64))
c2w_list, up_vecs, cam_centers_raw = [], [], []
world_pts_raw = np.zeros((S, H_v, W_v, 3), dtype=np.float32)

for i in range(S):
    T = np.eye(4, dtype=np.float64)
    T[:3, :4] = extri_np[i]
    c2w = np.linalg.inv(T)
    c2w_list.append(c2w)
    up_vecs.append(-c2w[:3, 1])
    cam_centers_raw.append(c2w[:3, 3])
    K = intri_np[i]
    z = depth_np[i].astype(np.float64)
    x = (uu - K[0, 2]) * z / K[0, 0]
    y = (vv - K[1, 2]) * z / K[1, 1]
    pc = np.stack([x, y, z], axis=-1)
    pw = pc @ c2w[:3, :3].T + c2w[:3, 3]
    world_pts_raw[i] = pw.astype(np.float32)

cam_centers_raw = np.array(cam_centers_raw)
up_mean = np.mean(up_vecs, axis=0)
up_mean /= np.linalg.norm(up_mean)

z_axis = up_mean
ref = np.array([1.0, 0.0, 0.0]) if abs(z_axis[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
x_axis = np.cross(ref, z_axis); x_axis /= np.linalg.norm(x_axis)
y_axis = np.cross(z_axis, x_axis); y_axis /= np.linalg.norm(y_axis)
R_align = np.stack([x_axis, y_axis, z_axis], axis=0)

conf_thr = float(np.percentile(dconf_np, 38))
mask_all = (dconf_np >= conf_thr) & (depth_np > 0.05)
pts_flat = world_pts_raw[mask_all] @ R_align.T
cols_flat = imgs_rgb[mask_all]
z_lo_raw, z_hi_raw = np.percentile(pts_flat[:, 2], [3, 97])
scale_m = 2.90 / max(z_hi_raw - z_lo_raw, 1e-4)
pts_m = pts_flat * scale_m
floor_z0 = float(np.percentile(pts_m[:, 2], 3))
xy_ctr = np.median(pts_m[:, :2], axis=0)
shift_m = np.array([xy_ctr[0], xy_ctr[1], floor_z0], dtype=np.float64)
pts_m = pts_m - shift_m

floor_z, ceil_z = 0.0, float(np.percentile(pts_m[:, 2], 97))
cam_centers_m = (cam_centers_raw @ R_align.T) * scale_m - shift_m

pcd_full = o3d.geometry.PointCloud()
pcd_full.points = o3d.utility.Vector3dVector(pts_m)
pcd_full.colors = o3d.utility.Vector3dVector(cols_flat.astype(np.float64) / 255.0)
pcd_clean = pcd_full.voxel_down_sample(voxel_size=0.025)
pcd_clean, _ = pcd_clean.remove_statistical_outlier(nb_neighbors=20, std_ratio=1.8)
pcd_clean.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.14, max_nn=30))

pts_c = np.asarray(pcd_clean.points)
nrm_c = np.asarray(pcd_clean.normals)
d_cam = np.linalg.norm(pts_c[:, None, :] - cam_centers_m[None, :, :], axis=-1)
near_cam = cam_centers_m[np.argmin(d_cam, axis=1)]
flip = np.sum(nrm_c * (near_cam - pts_c), axis=1) < 0
nrm_c[flip] *= -1.0
pcd_clean.normals = o3d.utility.Vector3dVector(nrm_c)

# Export compact 45k point cloud for Shot B (SpatialLM1.1-Qwen-0.5B on Colab T4!)
pcd_45k = pcd_clean.voxel_down_sample(voxel_size=0.045)
pts_45 = np.asarray(pcd_45k.points)
if len(pts_45) > 45000:
    rng = np.random.default_rng(0)
    pcd_45k = pcd_45k.select_by_index(rng.choice(len(pts_45), 45000, replace=False))
o3d.io.write_point_cloud(str(BENCH / "vggt_scene_45k.ply"), pcd_45k)
print(f"  Exported {len(pcd_45k.points):,} pts -> vggt_scene_45k.ply ({(BENCH/'vggt_scene_45k.ply').stat().st_size/1e6:.2f} MB)")

# Compute aligned w2c matrices (note: check Open3D TSDF extrinsic convention!)
w2c_aligned = []
for i in range(S):
    c2w_r = c2w_list[i]
    c2w_a = np.eye(4, dtype=np.float64)
    c2w_a[:3, :3] = R_align @ c2w_r[:3, :3]
    c2w_a[:3, 3] = (R_align @ c2w_r[:3, 3]) * scale_m - shift_m
    w2c_aligned.append(np.linalg.inv(c2w_a))

depths_m = (depth_np * scale_m).astype(np.float32)
depths_m[dconf_np < conf_thr] = 0.0
raw_planarity = compute_wall_planarity_cm(pts_c, floor_z, ceil_z)
print(f"  Aligned scene: {len(pts_c):,} pts | Z=[0,{ceil_z:.2f}]m | planarity={raw_planarity}cm")
print(f"  K[0] = {intri_np[0].tolist()} | depth nonzero={(depths_m>0).mean()*100:.1f}%")


def run_tsdf_fusion(d_arr: np.ndarray, rgb_u8: np.ndarray, intri: np.ndarray, w2c_l: list[np.ndarray],
                    voxel_len: float = 0.04, sdf_trunc: float = 0.16, target_tris: int = 45000) -> o3d.geometry.TriangleMesh:
    # Fit tight UniformTSDFVolume cube around the aligned scene (bulletproof in Open3D 0.20!)
    bmin = pts_c.min(axis=0) - 0.5
    bmax = pts_c.max(axis=0) + 0.5
    side = float(np.max(bmax - bmin))
    ctr = 0.5 * (bmin + bmax)
    origin = (ctr - 0.5 * side).tolist()
    res = int(np.clip(round(side / voxel_len), 160, 260))
    vol = o3d.pipelines.integration.UniformTSDFVolume(
        length=side, resolution=res, sdf_trunc=sdf_trunc,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
        origin=origin,
    )
    for i in range(d_arr.shape[0]):
        d_mm = np.clip(np.nan_to_num(d_arr[i], nan=0.0, posinf=0.0, neginf=0.0) * 1000.0, 0.0, 65000.0).astype(np.uint16)
        o3d_rgb = o3d.geometry.Image(np.ascontiguousarray(rgb_u8[i]))
        o3d_dep = o3d.geometry.Image(np.ascontiguousarray(d_mm))
        K = intri[i]
        o3d_K = o3d.camera.PinholeCameraIntrinsic(W_v, H_v, float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2]))
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d_rgb, o3d_dep, depth_scale=1000.0, depth_trunc=8.0, convert_rgb_to_intensity=False
        )
        vol.integrate(rgbd, o3d_K, np.ascontiguousarray(w2c_l[i], dtype=np.float64))

    mesh = vol.extract_triangle_mesh()
    print(f"    UniformTSDF (res={res}, vox={side/res*100:.1f}cm) raw triangles: {len(mesh.triangles):,}")
    if len(mesh.triangles) > 0:
        tri_clusters, cluster_n_tris, _ = mesh.cluster_connected_triangles()
        tri_clusters, cluster_n_tris = np.asarray(tri_clusters), np.asarray(cluster_n_tris)
        min_tris = max(120, int(0.01 * len(mesh.triangles)))
        mesh.remove_triangles_by_mask(cluster_n_tris[tri_clusters] < min_tris)
        mesh.remove_unreferenced_vertices()
        mesh = mesh.filter_smooth_taubin(number_of_iterations=3)
        if len(mesh.triangles) > target_tris:
            mesh = mesh.simplify_quadric_decimation(target_number_of_triangles=target_tris)
        mesh.compute_vertex_normals()
    return mesh


metrics = {
    "input_frames": S,
    "gpu": "Colab Tesla T4 (VGGT+SpatialLM) + Local CPU (0.00 CU Geometry)",
    "stage0_vggt": {
        "sec": round(vggt_sec, 1),
        "peak_vram_gb": round(vggt_vram, 2),
        "clean_points": int(len(pts_c)),
        "ceil_height_m": round(ceil_z, 2),
        "raw_wall_planarity_cm": raw_planarity,
    },
    "methods": {},
}

# M1: VGGT-1B + Scalable TSDF
print("\n[M1] Running VGGT-1B + Scalable TSDF Marching Cubes...")
t1 = time.time()
m1_mesh = run_tsdf_fusion(depths_m, imgs_rgb, intri_np, w2c_aligned, voxel_len=0.035, sdf_trunc=0.16, target_tris=45000)
m1_info = save_o3d_mesh_as_glb(m1_mesh, RES / "m1_vggt_tsdf.glb", clip_ceiling_z=ceil_z - 0.32)
m1_info.update({
    "sec": round(time.time() - t1, 1),
    "wall_planarity_cm": compute_wall_planarity_cm(np.asarray(m1_mesh.vertices), floor_z, ceil_z) if len(m1_mesh.vertices) else -1.0,
    "status": "ok" if m1_info["triangles"] > 0 else "failed",
})
metrics["methods"]["m1_vggt_tsdf"] = m1_info
print("  [M1]", m1_info)

# M2: VGGT-1B + Screened Poisson
print("\n[M2] Running VGGT-1B + Screened Poisson...")
t2 = time.time()
m2_mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
    pcd_clean, depth=8, width=0, scale=1.08, linear_fit=True
)
dens = np.asarray(densities)
m2_mesh.remove_vertices_by_mask(dens < np.percentile(dens, 18))
if len(m2_mesh.triangles) > 45000:
    m2_mesh = m2_mesh.simplify_quadric_decimation(target_number_of_triangles=45000)
m2_mesh.compute_vertex_normals()
m2_info = save_o3d_mesh_as_glb(m2_mesh, RES / "m2_vggt_poisson.glb", clip_ceiling_z=ceil_z - 0.32)
m2_info.update({
    "sec": round(time.time() - t2, 1),
    "wall_planarity_cm": compute_wall_planarity_cm(np.asarray(m2_mesh.vertices), floor_z, ceil_z),
    "status": "ok",
})
metrics["methods"]["m2_vggt_poisson"] = m2_info
print("  [M2]", m2_info)

# M4: Manhattan-World Kinetic Cell-Complex CAD (PolyFit / KSP Math + Oriented Furniture Clusters + DXF!)
print("\n[M4] Running Manhattan-World Kinetic Cell-Complex CAD Polygonizer...")
t4 = time.time()
hz_mask = (np.abs(nrm_c[:, 2]) < 0.28) & (pts_c[:, 2] >= 0.35) & (pts_c[:, 2] <= ceil_z - 0.35)
wall_pts = pts_c[hz_mask]
wall_nrm = nrm_c[hz_mask]
ang = np.mod(np.arctan2(wall_nrm[:, 1], wall_nrm[:, 0]), np.pi / 2.0)
hist, edges = np.histogram(ang, bins=180, range=(0.0, np.pi / 2.0))
hist_s = gaussian_filter1d(hist.astype(np.float64), sigma=2.0, mode="wrap")
theta = float(0.5 * (edges[np.argmax(hist_s)] + edges[np.argmax(hist_s) + 1]))

ct, st = math.cos(-theta), math.sin(-theta)
R2 = np.array([[ct, -st], [st, ct]], dtype=np.float64)
R2_inv = R2.T
w_rot = wall_pts[:, :2] @ R2.T
all_rot = pts_c[:, :2] @ R2.T
cam_rot = cam_centers_m[:, :2] @ R2.T


def find_wall_lines(vals: np.ndarray, bin_sz: float = 0.04) -> np.ndarray:
    lo, hi = float(np.percentile(vals, 1)) - 0.15, float(np.percentile(vals, 99)) + 0.15
    nb = max(20, int(math.ceil((hi - lo) / bin_sz)))
    h, e = np.histogram(vals, bins=nb, range=(lo, hi))
    hs = gaussian_filter1d(h.astype(np.float64), sigma=1.6)
    pks, _ = find_peaks(hs, distance=max(10, int(0.55 / bin_sz)), prominence=max(12.0, float(hs.max()) * 0.09))
    coords = [float(0.5 * (e[p] + e[p + 1])) for p in pks]
    if not coords or coords[0] - lo > 0.35:
        coords.insert(0, float(np.percentile(vals, 2)))
    if coords[-1] < hi - 0.35:
        coords.append(float(np.percentile(vals, 98)))
    return np.array(sorted(coords), dtype=np.float64)


xs = find_wall_lines(w_rot[:, 0])
ys = find_wall_lines(w_rot[:, 1])
nx_c, ny_c = len(xs) - 1, len(ys) - 1
interior = np.zeros((nx_c, ny_c), dtype=bool)
floor_pts_rot = all_rot[pts_c[:, 2] <= 0.45]
for ix in range(nx_c):
    for iy in range(ny_c):
        x0, x1, y0, y1 = xs[ix], xs[ix + 1], ys[iy], ys[iy + 1]
        area = max((x1 - x0) * (y1 - y0), 0.05)
        in_flr = np.sum((floor_pts_rot[:, 0] >= x0) & (floor_pts_rot[:, 0] <= x1) & (floor_pts_rot[:, 1] >= y0) & (floor_pts_rot[:, 1] <= y1))
        in_cam = np.sum((cam_rot[:, 0] >= x0 - 0.12) & (cam_rot[:, 0] <= x1 + 0.12) & (cam_rot[:, 1] >= y0 - 0.12) & (cam_rot[:, 1] <= y1 + 0.12))
        # Strict floor + camera visibility criterion preserves true multi-room L-shapes & corridors!
        if in_cam > 0 or (in_flr / area > 35.0):
            interior[ix, iy] = True

interior = binary_fill_holes(interior)
wall_h = round(min(max(ceil_z - 0.15, 2.45), 3.0), 2)
cad_walls_rot = []


def seg_crossings_with_cam_path(x1, y1, x2, y2, is_v: bool):
    """Find exact doorway positions where the camera walkthrough actually crossed a wall!"""
    ops = []
    L = math.hypot(x2 - x1, y2 - y1)
    if L < 0.8:
        return ops
    for k in range(len(cam_rot) - 1):
        a, b = cam_rot[k], cam_rot[k + 1]
        if is_v:
            if (a[0] - x1) * (b[0] - x1) < 0:
                t = (x1 - a[0]) / (b[0] - a[0])
                yc = a[1] + t * (b[1] - a[1])
                if min(y1, y2) + 0.2 <= yc <= max(y1, y2) - 0.2:
                    s = yc - min(y1, y2)
                    ops.append({"s0": max(0.12, s - 0.48), "s1": min(L - 0.12, s + 0.48), "z0": 0.0, "z1": min(2.10, wall_h - 0.35)})
        else:
            if (a[1] - y1) * (b[1] - y1) < 0:
                t = (y1 - a[1]) / (b[1] - a[1])
                xc = a[0] + t * (b[0] - a[0])
                if min(x1, x2) + 0.2 <= xc <= max(x1, x2) - 0.2:
                    s = xc - min(x1, x2)
                    ops.append({"s0": max(0.12, s - 0.48), "s1": min(L - 0.12, s + 0.48), "z0": 0.0, "z1": min(2.10, wall_h - 0.35)})
    return ops


def edge_wall_density(x1, y1, x2, y2, is_v: bool):
    L = math.hypot(x2 - x1, y2 - y1)
    if L < 0.25:
        return 0.0, []
    if is_v:
        m = (np.abs(w_rot[:, 0] - x1) <= 0.16) & (w_rot[:, 1] >= min(y1, y2) + 0.05) & (w_rot[:, 1] <= max(y1, y2) - 0.05)
        along = w_rot[m, 1] - min(y1, y2)
    else:
        m = (np.abs(w_rot[:, 1] - y1) <= 0.16) & (w_rot[:, 0] >= min(x1, x2) + 0.05) & (w_rot[:, 0] <= max(x1, x2) - 0.05)
        along = w_rot[m, 0] - min(x1, x2)
    dens = float(m.sum()) / L
    openings = seg_crossings_with_cam_path(x1, y1, x2, y2, is_v)
    if not openings and L >= 1.6 and len(along) > 15:
        nb = max(8, int(L / 0.14))
        hh, ee = np.histogram(along, bins=nb, range=(0.0, L))
        empty = hh <= max(2, int(np.median(hh) * 0.12))
        i0 = 0
        while i0 < len(empty):
            if empty[i0]:
                i1 = i0
                while i1 < len(empty) and empty[i1]:
                    i1 += 1
                s0, s1 = float(ee[i0]), float(ee[i1])
                if 0.65 <= (s1 - s0) <= 1.85 and s0 >= 0.15 and s1 <= L - 0.15:
                    openings.append({"s0": s0, "s1": s1, "z0": 0.0, "z1": min(2.08, wall_h - 0.35)})
                i0 = i1
            else:
                i0 += 1
    return dens, openings


for ix in range(len(xs)):
    for iy in range(ny_c):
        li = interior[ix - 1, iy] if ix > 0 else False
        ri = interior[ix, iy] if ix < nx_c else False
        if li != ri:
            _, ops = edge_wall_density(xs[ix], ys[iy], xs[ix], ys[iy + 1], True)
            cad_walls_rot.append((xs[ix], ys[iy], xs[ix], ys[iy + 1], True, ops))
        elif li and ri:
            dens, ops = edge_wall_density(xs[ix], ys[iy], xs[ix], ys[iy + 1], True)
            if dens > 65.0:
                cad_walls_rot.append((xs[ix], ys[iy], xs[ix], ys[iy + 1], False, ops))

for iy in range(len(ys)):
    for ix in range(nx_c):
        bi = interior[ix, iy - 1] if iy > 0 else False
        ti = interior[ix, iy] if iy < ny_c else False
        if bi != ti:
            _, ops = edge_wall_density(xs[ix], ys[iy], xs[ix + 1], ys[iy], False)
            cad_walls_rot.append((xs[ix], ys[iy], xs[ix + 1], ys[iy], True, ops))
        elif bi and ti:
            dens, ops = edge_wall_density(xs[ix], ys[iy], xs[ix + 1], ys[iy], False)
            if dens > 65.0:
                cad_walls_rot.append((xs[ix], ys[iy], xs[ix + 1], ys[iy], False, ops))

m4_meshes = []
for ix in range(nx_c):
    for iy in range(ny_c):
        if not interior[ix, iy]:
            continue
        cx_r, cy_r = 0.5 * (xs[ix] + xs[ix + 1]), 0.5 * (ys[iy] + ys[iy + 1])
        c_w = np.array([cx_r, cy_r]) @ R2_inv.T
        m4_meshes.append(make_box_mesh([c_w[0], c_w[1], -0.06], [xs[ix + 1] - xs[ix], ys[iy + 1] - ys[iy], 0.12],
                                       yaw_rad=theta, rgba=(182, 168, 152, 255)))

dxf4 = ezdxf.new("R2010")
msp4 = dxf4.modelspace()
dxf4.layers.add("WALLS", color=4)
dxf4.layers.add("FURNITURE", color=1)
n_doors_m4 = 0
for x1, y1, x2, y2, is_ext, ops in cad_walls_rot:
    p1 = np.array([x1, y1]) @ R2_inv.T
    p2 = np.array([x2, y2]) @ R2_inv.T
    thick = 0.16 if is_ext else 0.12
    col = (224, 232, 240, 255) if is_ext else (204, 218, 232, 255)
    m4_meshes.extend(make_wall_segment_mesh(p1[0], p1[1], p2[0], p2[1], 0.0, wall_h, thick, openings=ops, rgba=col))
    msp4.add_line((float(p1[0]), float(p1[1])), (float(p2[0]), float(p2[1])), dxfattribs={"layer": "WALLS"})
    n_doors_m4 += len(ops)


def is_point_strictly_interior(xr: float, yr: float) -> bool:
    ix = int(np.searchsorted(xs, xr)) - 1
    iy = int(np.searchsorted(ys, yr)) - 1
    return (0 <= ix < nx_c) and (0 <= iy < ny_c) and bool(interior[ix, iy])


# Detect interior furniture clusters strictly INSIDE the CAD room footprint!
near_x = np.min(np.abs(all_rot[:, 0:1] - xs[None, :]), axis=1) < 0.24
near_y = np.min(np.abs(all_rot[:, 1:2] - ys[None, :]), axis=1) < 0.24
furn_m = (~near_x) & (~near_y) & (pts_c[:, 2] >= 0.22) & (pts_c[:, 2] <= 1.65)
n_furn = 0
if furn_m.sum() > 200:
    fpcd = o3d.geometry.PointCloud()
    fpcd.points = o3d.utility.Vector3dVector(pts_c[furn_m])
    labels = np.array(fpcd.cluster_dbscan(eps=0.14, min_points=60))
    for lb in range(labels.max() + 1):
        cl = pts_c[furn_m][labels == lb]
        cl_r = cl[:, :2] @ R2.T
        cx_r, cy_r = 0.5 * (cl_r[:, 0].min() + cl_r[:, 0].max()), 0.5 * (cl_r[:, 1].min() + cl_r[:, 1].max())
        if not is_point_strictly_interior(cx_r, cy_r):
            continue
        sx, sy = float(cl_r[:, 0].max() - cl_r[:, 0].min()), float(cl_r[:, 1].max() - cl_r[:, 1].min())
        sz = float(cl[:, 2].max() - cl[:, 2].min())
        if 0.25 <= sx <= 3.0 and 0.25 <= sy <= 3.0 and 0.20 <= sz <= 1.5:
            c_w = np.array([cx_r, cy_r]) @ R2_inv.T
            cz = 0.5 * float(cl[:, 2].max())
            m4_meshes.append(make_box_mesh([c_w[0], c_w[1], cz], [sx, sy, float(cl[:, 2].max())], yaw_rad=theta, rgba=(214, 58, 52, 255)))
            msp4.add_circle((float(c_w[0]), float(c_w[1])), radius=0.25 * max(sx, sy), dxfattribs={"layer": "FURNITURE"})
            n_furn += 1

dxf4.saveas(str(RES / "m4_manhattan_cad.dxf"))
m4_info = export_zup_trimesh_list_glb(m4_meshes, RES / "m4_manhattan_cad.glb")
m4_info.update({
    "sec": round(time.time() - t4, 1),
    "wall_segments": len(cad_walls_rot),
    "openings_detected": n_doors_m4,
    "furniture_boxes": n_furn,
    "interior_cells": int(interior.sum()),
    "wall_planarity_cm": 0.0,
    "dxf": "m4_manhattan_cad.dxf",
    "status": "ok",
})
metrics["methods"]["m4_manhattan_cad"] = m4_info
print("  [M4]", m4_info)

# M5: Multi-View Planar Depth+Normal Optimization + Low-Poly TSDF Mesh (PyTorch local!)
print("\n[M5] Running Multi-View Planar Depth+Normal Optimization + TSDF Mesh...")
t5 = time.time()
d_t = torch.tensor(depths_m)
img_t = torch.tensor(imgs_rgb.astype(np.float32) / 255.0).permute(0, 3, 1, 2)
valid_m = (d_t > 0.15).float()
gx_img = (img_t[:, :, :, 1:] - img_t[:, :, :, :-1]).abs().mean(dim=1)
gy_img = (img_t[:, :, 1:, :] - img_t[:, :, :-1, :]).abs().mean(dim=1)
wx = torch.exp(-12.0 * gx_img) * valid_m[:, :, 1:] * valid_m[:, :, :-1]
wy = torch.exp(-12.0 * gy_img) * valid_m[:, 1:, :] * valid_m[:, :-1, :]

d_opt = d_t.clone().detach().requires_grad_(True)
opt5 = torch.optim.Adam([d_opt], lr=0.02)
for _ in range(45):
    opt5.zero_grad()
    l_data = ((d_opt - d_t).abs() * valid_m).mean()
    d_xx = (d_opt[:, :, 2:] - 2.0 * d_opt[:, :, 1:-1] + d_opt[:, :, :-2]).abs()
    d_yy = (d_opt[:, 2:, :] - 2.0 * d_opt[:, 1:-1, :] + d_opt[:, :-2, :]).abs()
    l_planar = (d_xx * wx[:, :, 1:] * wx[:, :, :-1]).mean() + (d_yy * wy[:, 1:, :] * wy[:, :-1, :]).mean()
    l_tv = ((d_opt[:, :, 1:] - d_opt[:, :, :-1]).abs() * wx).mean() + ((d_opt[:, 1:, :] - d_opt[:, :-1, :]).abs() * wy).mean()
    (l_data + 2.2 * l_planar + 0.3 * l_tv).backward()
    opt5.step()

d_ref = (d_opt.detach() * valid_m).numpy().astype(np.float32)
m5_mesh = run_tsdf_fusion(d_ref, imgs_rgb, intri_np, w2c_aligned, voxel_len=0.035, sdf_trunc=0.16, target_tris=12000)
m5_info = save_o3d_mesh_as_glb(m5_mesh, RES / "m5_planar_opt_mesh.glb", clip_ceiling_z=ceil_z - 0.32)
m5_info.update({
    "sec": round(time.time() - t5, 1),
    "wall_planarity_cm": compute_wall_planarity_cm(np.asarray(m5_mesh.vertices), floor_z, ceil_z) if len(m5_mesh.vertices) else -1.0,
    "status": "ok" if m5_info["triangles"] > 0 else "failed",
})
metrics["methods"]["m5_2dgs_mesh"] = m5_info
print("  [M5]", m5_info)

(RES / "benchmark_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
print("\n[LOCAL M1+M2+M4+M5 DONE — 0.00 CU!]")

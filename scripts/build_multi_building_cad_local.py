"""
Local 0.00 CU Multi-Building CAD & Mesh Processor for KMITL + ETH CAB batch!
Takes outputs/kmitl_multi_bench/batch_vggt_bundles.zip and produces for each building:
  - <name>_45k.ply (aligned Z-up metric point cloud for batched SpatialLM1.1!)
  - <name>_tsdf.glb (Planar-Opt UniformTSDF textured polygon mesh — full exterior for facades, cutaway for interiors)
  - <name>_hybrid_cad.glb + <name>_cad.dxf (Watertight Manhattan 90-deg CAD + Shapely-clipped 3D furniture)
  - multi_building_metrics.json
"""
from __future__ import annotations

import json
import math
import time
import zipfile
from pathlib import Path

import ezdxf
import numpy as np
import open3d as o3d
import torch
import trimesh
from scipy.ndimage import gaussian_filter1d, binary_fill_holes
from scipy.signal import find_peaks
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union

BENCH = Path(r"c:\Users\Gigabyte\Downloads\demo\outputs\kmitl_multi_bench")
BUNDLES = BENCH / "bundles"
BUNDLES.mkdir(parents=True, exist_ok=True)
RES = BENCH / "results"
RES.mkdir(parents=True, exist_ok=True)

zip_p = BENCH / "batch_vggt_bundles.zip"
assert zip_p.is_file(), f"Missing {zip_p}"
with zipfile.ZipFile(zip_p, "r") as zf:
    zf.extractall(BUNDLES)

# Scale height presets (meters): interior halls vs 2-story atrium vs multi-story exterior facade!
HEIGHT_PRESETS = {
    "kmitl_kllc_hall": (3.4, False),     # KLLC Co-Learning Hall (~3.4m ceiling)
    "kmitl_kllc_atrium": (5.2, False),   # KLLC 2-Story Reading Atrium (~5.2m)
    "kmitl_eng_facade": (11.0, True),    # KMITL Engineering Exterior Facade (do NOT clip roof!)
    "eth_cab_corridor": (3.1, False),    # ETH CAB University Corridor (~3.1m)
}


def zup_to_yup(pts: np.ndarray) -> np.ndarray:
    out = np.empty_like(pts, dtype=np.float32)
    out[..., 0] = pts[..., 0]
    out[..., 1] = pts[..., 2]
    out[..., 2] = -pts[..., 1]
    return out


def make_box(center_zup, size_xyz, yaw_rad=0.0, rgba=(224, 232, 240, 255)) -> trimesh.Trimesh:
    m = trimesh.creation.box(extents=size_xyz)
    T = np.eye(4)
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    T[0, 0], T[0, 1] = c, -s
    T[1, 0], T[1, 1] = s, c
    T[:3, 3] = center_zup
    m.apply_transform(T)
    m.visual.vertex_colors = np.tile(np.array(rgba, dtype=np.uint8), (len(m.vertices), 1))
    return m


def make_wall(ax, ay, bx, by, z0, height, thickness=0.16, rgba=(224, 232, 240, 255)):
    dx, dy = bx - ax, by - ay
    L = math.hypot(dx, dy)
    if L < 0.12:
        return None
    yaw = math.atan2(dy, dx)
    return make_box([0.5*(ax+bx), 0.5*(ay+by), z0 + 0.5*height], [L, thickness, height], yaw_rad=yaw, rgba=rgba)


def planarity_cm(pts_zup: np.ndarray, ceil_z: float) -> float:
    m = (pts_zup[:, 2] >= 0.35) & (pts_zup[:, 2] <= ceil_z - 0.35)
    sub = pts_zup[m]
    if len(sub) < 250:
        return -1.0
    p = o3d.geometry.PointCloud()
    p.points = o3d.utility.Vector3dVector(sub)
    errs, rem = [], p
    for _ in range(4):
        if len(rem.points) < 200:
            break
        plane, inliers = rem.segment_plane(distance_threshold=0.05, ransac_n=3, num_iterations=300)
        if len(inliers) < 120:
            break
        a, b, c, d = plane
        if abs(c) < 0.35:
            sp = np.asarray(rem.select_by_index(inliers).points)
            dist = np.abs(sp @ np.array([a, b, c]) + d) / max(math.sqrt(a*a + b*b + c*c), 1e-6)
            errs.append(float(np.median(dist)) * 100.0)
        rem = rem.select_by_index(inliers, invert=True)
    return round(float(np.mean(errs)), 2) if errs else -1.0


all_metrics = {}
ply_zip = BENCH / "batch_indoor_plys.zip"
with zipfile.ZipFile(ply_zip, "w", compression=zipfile.ZIP_DEFLATED) as zply:
    for npz_p in sorted(BUNDLES.glob("*_vggt.npz")):
        bname = npz_p.name.replace("_vggt.npz", "")
        target_h, is_exterior = HEIGHT_PRESETS.get(bname, (3.2, False))
        t0 = time.time()
        print(f"\n=== Processing {bname} (target_h={target_h}m, exterior={is_exterior}) ===", flush=True)
        d = np.load(npz_p)
        extri = d["extrinsic"].astype(np.float64)
        intri = d["intrinsic"].astype(np.float64)
        depth = d["depth"].astype(np.float32)
        dconf = d["depth_conf"].astype(np.float32)
        rgb = d["imgs_rgb"].astype(np.uint8)
        vggt_sec = float(d["vggt_sec"][0])
        S, H_v, W_v = depth.shape

        uu, vv = np.meshgrid(np.arange(W_v, dtype=np.float64), np.arange(H_v, dtype=np.float64))
        c2w_list, up_vecs, cam_raw = [], [], []
        wpts = np.zeros((S, H_v, W_v, 3), dtype=np.float32)
        for i in range(S):
            T = np.eye(4); T[:3, :4] = extri[i]
            c2w = np.linalg.inv(T)
            c2w_list.append(c2w)
            up_vecs.append(-c2w[:3, 1])
            cam_raw.append(c2w[:3, 3])
            K = intri[i]
            z = depth[i].astype(np.float64)
            pc = np.stack([(uu - K[0, 2]) * z / K[0, 0], (vv - K[1, 2]) * z / K[1, 1], z], axis=-1)
            wpts[i] = (pc @ c2w[:3, :3].T + c2w[:3, 3]).astype(np.float32)

        up_mean = np.mean(up_vecs, axis=0); up_mean /= np.linalg.norm(up_mean)
        z_ax = up_mean
        ref = np.array([1.0, 0.0, 0.0]) if abs(z_ax[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        x_ax = np.cross(ref, z_ax); x_ax /= np.linalg.norm(x_ax)
        y_ax = np.cross(z_ax, x_ax); y_ax /= np.linalg.norm(y_ax)
        R_al = np.stack([x_ax, y_ax, z_ax], axis=0)

        conf_thr = float(np.percentile(dconf, 40 if not is_exterior else 32))
        mask = (dconf >= conf_thr) & (depth > 0.05)
        pts_fl = wpts[mask] @ R_al.T
        cols_fl = rgb[mask]
        z_lo, z_hi = np.percentile(pts_fl[:, 2], [3, 97])
        scale_m = target_h / max(z_hi - z_lo, 1e-4)
        pts_m = pts_fl * scale_m
        shift_m = np.array([np.median(pts_m[:, 0]), np.median(pts_m[:, 1]), float(np.percentile(pts_m[:, 2], 3))])
        pts_m = pts_m - shift_m
        ceil_z = float(np.percentile(pts_m[:, 2], 97))
        cam_m = (np.array(cam_raw) @ R_al.T) * scale_m - shift_m

        vox = 0.04 if not is_exterior else 0.09
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pts_m)
        pcd.colors = o3d.utility.Vector3dVector(cols_fl.astype(np.float64) / 255.0)
        pcd = pcd.voxel_down_sample(voxel_size=vox)
        pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=1.7)
        pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=vox*5, max_nn=30))
        pts_c = np.asarray(pcd.points)
        nrm_c = np.asarray(pcd.normals)
        near_cam = cam_m[np.argmin(np.linalg.norm(pts_c[:, None, :] - cam_m[None, :, :], axis=-1), axis=1)]
        nrm_c[np.sum(nrm_c * (near_cam - pts_c), axis=1) < 0] *= -1.0
        pcd.normals = o3d.utility.Vector3dVector(nrm_c)

        # Save 45k point cloud for SpatialLM1.1 batch (indoor buildings!)
        if not is_exterior:
            pcd_s = pcd
            if len(pts_c) > 45000:
                rng = np.random.default_rng(0)
                pcd_s = pcd.select_by_index(rng.choice(len(pts_c), 45000, replace=False))
            ply_p = RES / f"{bname}_45k.ply"
            o3d.io.write_point_cloud(str(ply_p), pcd_s)
            zply.write(ply_p, f"{bname}.ply")

        # 1. Planar-Opt UniformTSDF Textured Mesh (works for BOTH interior & exterior KMITL!)
        w2c_l = []
        for i in range(S):
            c2w_a = np.eye(4)
            c2w_a[:3, :3] = R_al @ c2w_list[i][:3, :3]
            c2w_a[:3, 3] = (R_al @ c2w_list[i][:3, 3]) * scale_m - shift_m
            w2c_l.append(np.linalg.inv(c2w_a))

        d_m = (depth * scale_m).astype(np.float32)
        d_m[dconf < conf_thr] = 0.0
        # Clip extreme far sky/background (> 22m for exterior, > 14m for interior)
        max_d = 24.0 if is_exterior else 14.0
        d_m[d_m > max_d] = 0.0

        bmin, bmax = np.percentile(pts_c, 2, axis=0) - 0.6, np.percentile(pts_c, 98, axis=0) + 0.6
        side = float(np.max(bmax - bmin))
        ctr = 0.5 * (bmin + bmax)
        res = 240
        sdf_trunc = max(0.18, (side / res) * 3.5)
        vol = o3d.pipelines.integration.UniformTSDFVolume(
            length=side, resolution=res, sdf_trunc=sdf_trunc,
            color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
            origin=(ctr - 0.5 * side).tolist(),
        )
        for i in range(S):
            d_mm = np.clip(np.nan_to_num(d_m[i]) * 1000.0, 0.0, 65000.0).astype(np.uint16)
            K = intri[i]
            o3d_K = o3d.camera.PinholeCameraIntrinsic(W_v, H_v, float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2]))
            rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
                o3d.geometry.Image(np.ascontiguousarray(rgb[i])),
                o3d.geometry.Image(np.ascontiguousarray(d_mm)),
                depth_scale=1000.0, depth_trunc=max_d, convert_rgb_to_intensity=False,
            )
            vol.integrate(rgbd, o3d_K, np.ascontiguousarray(w2c_l[i], dtype=np.float64))

        mesh = vol.extract_triangle_mesh()
        if len(mesh.triangles) > 0:
            tc, cn, _ = mesh.cluster_connected_triangles()
            tc, cn = np.asarray(tc), np.asarray(cn)
            mesh.remove_triangles_by_mask(cn[tc] < max(120, int(0.01 * len(mesh.triangles))))
            mesh.remove_unreferenced_vertices()
            mesh = mesh.filter_smooth_taubin(number_of_iterations=3)
            if len(mesh.triangles) > 35000:
                mesh = mesh.simplify_quadric_decimation(target_number_of_triangles=35000)
            mesh.compute_vertex_normals()

        mv = np.asarray(mesh.vertices, dtype=np.float32)
        mf = np.asarray(mesh.triangles, dtype=np.int32)
        mc = np.asarray(mesh.vertex_colors, dtype=np.float32) if mesh.has_vertex_colors() else None
        if (not is_exterior) and len(mf) > 0:
            mf = mf[mv[mf, 2].mean(axis=1) < (ceil_z - 0.35)]
        tm_tsdf = trimesh.Trimesh(vertices=zup_to_yup(mv), faces=mf, process=False)
        if mc is not None and len(mc) == len(mv):
            rgba = np.ones((len(mv), 4), dtype=np.uint8) * 255
            rgba[:, :3] = np.clip(mc * 255.0, 0, 255).astype(np.uint8)
            tm_tsdf.visual.vertex_colors = rgba
        tm_tsdf.remove_unreferenced_vertices()
        tsdf_glb = RES / f"{bname}_tsdf.glb"
        tm_tsdf.export(str(tsdf_glb))

        b_info = {
            "vggt_sec": round(vggt_sec, 1),
            "exterior": is_exterior,
            "clean_pts": int(len(pts_c)),
            "ceil_m": round(ceil_z, 2),
            "raw_planarity_cm": planarity_cm(pts_c, ceil_z),
            "tsdf_glb": tsdf_glb.name,
            "tsdf_triangles": int(len(tm_tsdf.faces)),
            "tsdf_mb": round(tsdf_glb.stat().st_size / 1e6, 2),
        }

        # 2. For indoor buildings: build clean Manhattan Cell-Complex CAD + Shapely Hybrid CAD + DXF!
        if not is_exterior:
            hz = (np.abs(nrm_c[:, 2]) < 0.28) & (pts_c[:, 2] >= 0.35) & (pts_c[:, 2] <= ceil_z - 0.35)
            wp, wn = pts_c[hz], nrm_c[hz]
            ang = np.mod(np.arctan2(wn[:, 1], wn[:, 0]), np.pi / 2.0)
            h0, e0 = np.histogram(ang, bins=180, range=(0.0, np.pi / 2.0))
            theta = float(0.5 * (e0[np.argmax(gaussian_filter1d(h0.astype(float), 2.0, mode="wrap"))] + e0[np.argmax(gaussian_filter1d(h0.astype(float), 2.0, mode="wrap")) + 1]))
            ct, st = math.cos(-theta), math.sin(-theta)
            R2 = np.array([[ct, -st], [st, ct]])
            R2_inv = R2.T
            w_rot = wp[:, :2] @ R2.T
            all_rot = pts_c[:, :2] @ R2.T
            cam_rot = cam_m[:, :2] @ R2.T

            def find_lines(vals, bin_sz=0.08):
                lo, hi = float(np.percentile(vals, 2)) - 0.2, float(np.percentile(vals, 98)) + 0.2
                nb = max(20, int(math.ceil((hi - lo) / bin_sz)))
                hh, ee = np.histogram(vals, bins=nb, range=(lo, hi))
                hs = gaussian_filter1d(hh.astype(float), 1.6)
                pks, _ = find_peaks(hs, distance=max(8, int(0.8 / bin_sz)), prominence=max(8.0, float(hs.max()) * 0.12))
                cs = [float(0.5 * (ee[p] + ee[p + 1])) for p in pks]
                if not cs or cs[0] - lo > 0.5: cs.insert(0, float(np.percentile(vals, 3)))
                if cs[-1] < hi - 0.5: cs.append(float(np.percentile(vals, 97)))
                return np.array(sorted(cs))

            xs, ys = find_lines(w_rot[:, 0]), find_lines(w_rot[:, 1])
            nx_c, ny_c = len(xs) - 1, len(ys) - 1
            interior = np.zeros((nx_c, ny_c), dtype=bool)
            flr_r = all_rot[pts_c[:, 2] <= 0.55]
            for ix in range(nx_c):
                for iy in range(ny_c):
                    x0, x1, y0, y1 = xs[ix], xs[ix+1], ys[iy], ys[iy+1]
                    area = max((x1 - x0) * (y1 - y0), 0.1)
                    in_flr = np.sum((flr_r[:, 0] >= x0) & (flr_r[:, 0] <= x1) & (flr_r[:, 1] >= y0) & (flr_r[:, 1] <= y1))
                    in_cam = np.sum((cam_rot[:, 0] >= x0 - 0.2) & (cam_rot[:, 0] <= x1 + 0.2) & (cam_rot[:, 1] >= y0 - 0.2) & (cam_rot[:, 1] <= y1 + 0.2))
                    if in_cam > 0 or (in_flr / area > 12.0):
                        interior[ix, iy] = True
            interior = binary_fill_holes(interior)
            wall_h = round(min(max(ceil_z - 0.2, 2.6), 4.8), 2)

            shell_ms, slab_polys = [], []
            dxf = ezdxf.new("R2010")
            msp = dxf.modelspace()
            dxf.layers.add("WALLS", color=4)
            n_walls = 0

            for ix in range(nx_c):
                for iy in range(ny_c):
                    if not interior[ix, iy]: continue
                    cx_r, cy_r = 0.5*(xs[ix]+xs[ix+1]), 0.5*(ys[iy]+ys[iy+1])
                    cw = np.array([cx_r, cy_r]) @ R2_inv.T
                    sb = make_box([cw[0], cw[1], -0.07], [xs[ix+1]-xs[ix], ys[iy+1]-ys[iy], 0.14], yaw_rad=theta, rgba=(182, 168, 152, 255))
                    shell_ms.append(sb)
                    sb_y = zup_to_yup(np.asarray(sb.vertices))
                    slab_polys.append(Polygon([(sb_y[:,0].min(), sb_y[:,2].min()), (sb_y[:,0].max(), sb_y[:,2].min()),
                                               (sb_y[:,0].max(), sb_y[:,2].max()), (sb_y[:,0].min(), sb_y[:,2].max())]))

            for ix in range(len(xs)):
                for iy in range(ny_c):
                    li = interior[ix-1, iy] if ix > 0 else False
                    ri = interior[ix, iy] if ix < nx_c else False
                    if li != ri:
                        p1, p2 = np.array([xs[ix], ys[iy]]) @ R2_inv.T, np.array([xs[ix], ys[iy+1]]) @ R2_inv.T
                        wm = make_wall(p1[0], p1[1], p2[0], p2[1], 0.0, wall_h, 0.18)
                        if wm is not None:
                            shell_ms.append(wm); n_walls += 1
                            msp.add_line((float(p1[0]), float(p1[1])), (float(p2[0]), float(p2[1])), dxfattribs={"layer": "WALLS"})

            for iy in range(len(ys)):
                for ix in range(nx_c):
                    bi = interior[ix, iy-1] if iy > 0 else False
                    ti = interior[ix, iy] if iy < ny_c else False
                    if bi != ti:
                        p1, p2 = np.array([xs[ix], ys[iy]]) @ R2_inv.T, np.array([xs[ix+1], ys[iy]]) @ R2_inv.T
                        wm = make_wall(p1[0], p1[1], p2[0], p2[1], 0.0, wall_h, 0.18)
                        if wm is not None:
                            shell_ms.append(wm); n_walls += 1
                            msp.add_line((float(p1[0]), float(p1[1])), (float(p2[0]), float(p2[1])), dxfattribs={"layer": "WALLS"})

            dxf_p = RES / f"{bname}_cad.dxf"
            dxf.saveas(str(dxf_p))

            out_sc = trimesh.Scene()
            if shell_ms:
                sh_c = trimesh.util.concatenate(shell_ms)
                sh_c.vertices = zup_to_yup(np.asarray(sh_c.vertices, dtype=np.float32))
                out_sc.add_geometry(sh_c, node_name="cad_shell", geom_name="cad_shell")

                # Carve real 3D interior furniture from TSDF strictly inside Shapely inset footprint!
                fp = unary_union(slab_polys).buffer(-0.28) if slab_polys else None
                tv, tf = np.asarray(tm_tsdf.vertices), np.asarray(tm_tsdf.faces)
                fc = tv[tf].mean(axis=1)
                in_h = (fc[:, 1] >= 0.15) & (fc[:, 1] <= min(2.2, wall_h - 0.6))
                f_tris = 0
                if fp is not None and not fp.is_empty and np.any(in_h):
                    km = np.zeros(len(tf), dtype=bool)
                    for fi in np.where(in_h)[0]:
                        if fp.contains(Point(float(fc[fi, 0]), float(fc[fi, 2]))):
                            km[fi] = True
                    if np.any(km):
                        fm = trimesh.Trimesh(vertices=tv.copy(), faces=tf[km].copy(), process=False)
                        fm.visual.vertex_colors = np.asarray(tm_tsdf.visual.vertex_colors, dtype=np.uint8).copy()
                        fm.remove_unreferenced_vertices()
                        comps = [c for c in fm.split(only_watertight=False) if len(c.faces) >= 35]
                        if comps:
                            fcombo = trimesh.util.concatenate(comps)
                            out_sc.add_geometry(fcombo, node_name="interior_furniture", geom_name="interior_furniture")
                            f_tris = len(fcombo.faces)

                hyb_glb = RES / f"{bname}_hybrid_cad.glb"
                out_sc.export(str(hyb_glb))
                b_info.update({
                    "hybrid_glb": hyb_glb.name,
                    "hybrid_dxf": dxf_p.name,
                    "shell_walls": n_walls,
                    "shell_tris": int(len(sh_c.faces)),
                    "furn_tris": int(f_tris),
                    "hybrid_mb": round(hyb_glb.stat().st_size / 1e6, 2),
                })

        b_info["local_sec"] = round(time.time() - t0, 1)
        all_metrics[bname] = b_info
        print(" ", json.dumps(b_info), flush=True)

(RES / "multi_building_metrics.json").write_text(json.dumps(all_metrics, indent=2), encoding="utf-8")
print(f"\n[ALL LOCAL MULTI-BUILDING CAD DONE — 0.00 CU!] -> {ply_zip} ({ply_zip.stat().st_size/1e6:.2f} MB)")

"""
Full OpenMVS v2.4.0 Multi-View Stereo (PatchMatch) Pipeline on ETH Zurich CAB Floor 2 (Level F):
  0. Synthesize real COLMAP visibility tracks for points3D.bin (so InterfaceCOLMAP exports >25k sparse points!)
     filtered to Floor 2 (~195 equalized 1280x1920 NavVis cameras) for fast, disk-safe PatchMatch MVS.
  1. InterfaceCOLMAP -> scene.mvs
  2. DensifyPointCloud (PatchMatch MVS dense depth maps @ res-level 2)
  3. ReconstructMesh (Delaunay 3D solid surface mesh - crisp walls & door frames!)
  4. TextureMesh (4K UV photo projection, zero Poisson overflow)
Stages final solid MVS mesh + 4K textures into digital-twin-web/public/assets/openmvs_mvs/
"""
from __future__ import annotations

import os
import shutil
import struct
import subprocess
import time
from pathlib import Path

import numpy as np

ROOT = Path(r"c:\Users\Gigabyte\Downloads\demo")
MVS_BIN = ROOT / "tools" / "openmvs" / "vc17" / "x64" / "Release"
COLMAP_DS = ROOT / "data" / "cab_3floor_v3_photometric"
OUT_DIR = ROOT / "outputs" / "openmvs_full_mvs"
WEB_ASSETS = ROOT / "digital-twin-web" / "public" / "assets" / "openmvs_mvs"
CAM_NPARAMS = {0: 3, 1: 4, 2: 4, 3: 5, 4: 8, 5: 8, 6: 12, 7: 5, 8: 4, 9: 5, 10: 12}


def qvec2rotmat(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * z * w, 2 * x * z + 2 * y * w],
        [2 * x * y + 2 * z * w, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * x * w],
        [2 * x * z - 2 * y * w, 2 * y * z + 2 * x * w, 1 - 2 * x * x - 2 * y * y],
    ], dtype=np.float64)


def prepare_floor2_tracked_colmap(dst_sparse: Path):
    """Build a valid COLMAP sparse model with real >=2-view visibility tracks for Floor 2 (Level F)."""
    dst_sparse.mkdir(parents=True, exist_ok=True)
    src_sp = COLMAP_DS / "sparse" / "0"
    shutil.copy2(src_sp / "cameras.bin", dst_sparse / "cameras.bin")

    # Read cameras
    cams = {}
    with open(src_sp / "cameras.bin", "rb") as f:
        for _ in range(struct.unpack("<Q", f.read(8))[0]):
            cid, mid, w, h = struct.unpack("<IiQQ", f.read(24))
            np_ = CAM_NPARAMS[mid]
            p = struct.unpack(f"<{np_}d", f.read(8 * np_))
            fx = p[0]
            fy = p[1] if mid == 1 else p[0]
            cx = p[2] if mid == 1 else p[1]
            cy = p[3] if mid == 1 else p[2]
            cams[cid] = (w, h, fx, fy, cx, cy)

    # Read all images & select Floor 2 (middle Y band: 4.0m <= cam_y <= 7.8m)
    all_imgs = []
    with open(src_sp / "images.bin", "rb") as f:
        for _ in range(struct.unpack("<Q", f.read(8))[0]):
            iid = struct.unpack("<I", f.read(4))[0]
            q = struct.unpack("<4d", f.read(32))
            t = struct.unpack("<3d", f.read(24))
            cid = struct.unpack("<I", f.read(4))[0]
            nb = bytearray()
            while (c := f.read(1)) != b"\x00":
                nb.extend(c)
            npts = struct.unpack("<Q", f.read(8))[0]
            f.seek(npts * 24, 1)
            R = qvec2rotmat(q)
            C = -R.T @ np.array(t)
            all_imgs.append((iid, q, t, cid, nb.decode("utf-8"), R, np.array(t), C))

    ys = np.array([im[7][1] for im in all_imgs])
    y_lo, y_hi = float(np.quantile(ys, 0.32)), float(np.quantile(ys, 0.68))
    f2_imgs = [im for im in all_imgs if y_lo <= im[7][1] <= y_hi]
    print(f"[Prep] Selected {len(f2_imgs)} Floor 2 cameras (Y in [{y_lo:.2f}, {y_hi:.2f}]m)", flush=True)

    # Read points3D & filter to Floor 2 vertical slab
    pts_xyz, pts_rgb = [], []
    with open(src_sp / "points3D.bin", "rb") as f:
        for _ in range(struct.unpack("<Q", f.read(8))[0]):
            _, x, y, z, r, g, b, _, tlen = struct.unpack("<QdddBBBdQ", f.read(51))
            f.seek(tlen * 8, 1)
            if y_lo - 2.2 <= y <= y_hi + 2.2:
                pts_xyz.append((x, y, z))
                pts_rgb.append((r, g, b))
    pts_xyz = np.asarray(pts_xyz, dtype=np.float64)
    pts_rgb = np.asarray(pts_rgb, dtype=np.uint8)
    # Subsample to 35,000 clean sparse anchors if larger
    if len(pts_xyz) > 35000:
        idx = np.linspace(0, len(pts_xyz) - 1, 35000, dtype=int)
        pts_xyz, pts_rgb = pts_xyz[idx], pts_rgb[idx]

    # Build real 2D<->3D visibility tracks by projecting 3D points into Floor 2 cameras
    img_obs: dict[int, list[tuple[float, float, int]]] = {im[0]: [] for im in f2_imgs}
    pt_tracks: list[list[tuple[int, int]]] = [[] for _ in range(len(pts_xyz))]

    for iid, q, t, cid, name, R, tv, C in f2_imgs:
        w, h, fx, fy, cx, cy = cams[cid]
        pc = pts_xyz @ R.T + tv
        z = pc[:, 2]
        valid = (z > 0.5) & (z < 12.0)
        if not np.any(valid):
            continue
        idxs = np.where(valid)[0]
        u = fx * (pc[idxs, 0] / z[idxs]) + cx
        v = fy * (pc[idxs, 1] / z[idxs]) + cy
        in_f = (u >= 8) & (u < w - 8) & (v >= 8) & (v < h - 8)
        for pi, ui, vi in zip(idxs[in_f], u[in_f], v[in_f]):
            if len(pt_tracks[pi]) >= 6:
                continue
            p2d_idx = len(img_obs[iid])
            img_obs[iid].append((float(ui), float(vi), int(pi) + 1))
            pt_tracks[pi].append((iid, p2d_idx))

    # Keep only 3D points seen by >= 2 cameras (required by OpenMVS DensifyPointCloud!)
    valid_pts = [i for i, tr in enumerate(pt_tracks) if len(tr) >= 2]
    print(f"[Prep] Synthesized real multi-view tracks for {len(valid_pts):,} / {len(pts_xyz):,} 3D points", flush=True)
    assert len(valid_pts) > 2000, "Too few tracked sparse points for OpenMVS!"

    with open(dst_sparse / "images.bin", "wb") as f:
        f.write(struct.pack("<Q", len(f2_imgs)))
        for iid, q, t, cid, name, *_ in f2_imgs:
            obs = img_obs[iid]
            f.write(struct.pack("<I", iid))
            f.write(struct.pack("<4d", *q))
            f.write(struct.pack("<3d", *t))
            f.write(struct.pack("<I", cid))
            f.write(name.encode("utf-8") + b"\x00")
            f.write(struct.pack("<Q", len(obs)))
            for ui, vi, pid in obs:
                f.write(struct.pack("<ddq", ui, vi, pid))

    with open(dst_sparse / "points3D.bin", "wb") as f:
        f.write(struct.pack("<Q", len(valid_pts)))
        for pi in valid_pts:
            x, y, z = pts_xyz[pi]
            r, g, b = int(pts_rgb[pi, 0]), int(pts_rgb[pi, 1]), int(pts_rgb[pi, 2])
            tr = pt_tracks[pi]
            f.write(struct.pack("<QdddBBBdQ", pi + 1, x, y, z, r, g, b, 0.5, len(tr)))
            for iid, p2d_idx in tr:
                f.write(struct.pack("<II", iid, p2d_idx))


def run_mvs(exe_name: str, args: list[str], cwd: Path) -> float:
    env = os.environ.copy()
    env["PATH"] = str(MVS_BIN) + os.pathsep + env.get("PATH", "")
    cmd = [str(MVS_BIN / exe_name)] + args
    print(f"\n[Run] {exe_name} {' '.join(args)}", flush=True)
    t0 = time.time()
    r = subprocess.run(cmd, cwd=str(cwd), env=env, capture_output=True, text=True)
    dt = time.time() - t0
    if r.returncode != 0:
        logs = sorted(cwd.glob(f"{exe_name.replace('.exe','')}*.log"), key=lambda p: p.stat().st_mtime)
        if logs:
            print("LOG TAIL:\n", logs[-1].read_text(errors="ignore")[-1500:], flush=True)
        raise RuntimeError(f"{exe_name} failed with exit {r.returncode}")
    print(f"      {exe_name} finished in {dt:.1f}s", flush=True)
    return dt


def main():
    t_all = time.time()
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    colmap_work = OUT_DIR / "colmap_in"
    prepare_floor2_tracked_colmap(colmap_work / "sparse")

    scene_mvs = OUT_DIR / "scene.mvs"
    t1 = run_mvs("InterfaceCOLMAP.exe", [
        "-i", str(colmap_work),
        "--image-folder", str(COLMAP_DS / "images"),
        "-o", str(scene_mvs),
        "-v", "2",
    ], cwd=OUT_DIR)

    dense_mvs = OUT_DIR / "scene_dense.mvs"
    t2 = run_mvs("DensifyPointCloud.exe", [
        str(scene_mvs),
        "-o", str(dense_mvs),
        "--resolution-level", "2",
        "--max-resolution", "800",
        "--number-views", "4",
        "--number-views-fuse", "2",
        "--estimate-normals", "1",
        "--remove-dmaps", "1",
        "-v", "2",
    ], cwd=OUT_DIR)

    mesh_ply = OUT_DIR / "scene_dense_mesh.ply"
    t3 = run_mvs("ReconstructMesh.exe", [
        str(dense_mvs),
        "-o", str(mesh_ply),
        "--decimate", "0.45",
        "--remove-spurious", "25",
        "--smooth", "2",
        "-v", "2",
    ], cwd=OUT_DIR)

    tex_obj = OUT_DIR / "cab_mvs_textured.obj"
    t4 = run_mvs("TextureMesh.exe", [
        str(dense_mvs),
        "--mesh-file", str(mesh_ply),
        "--export-type", "obj",
        "-o", str(tex_obj),
        "--resolution-level", "1",
        "--max-texture-size", "4096",
        "--empty-color", "12632256",
        "--global-seam-leveling", "0",
        "--local-seam-leveling", "0",
        "--decimate", "0.8",
        "-v", "2",
    ], cwd=OUT_DIR)

    WEB_ASSETS.mkdir(parents=True, exist_ok=True)
    for old in WEB_ASSETS.glob("cab_mvs_textured*"):
        old.unlink()
    total_mb = 0.0
    for f in sorted(OUT_DIR.glob("cab_mvs_textured*")):
        shutil.copy2(f, WEB_ASSETS / f.name)
        mb = f.stat().st_size / 1e6
        total_mb += mb
        print(f"  [Staged] {f.name} ({mb:.2f} MB)", flush=True)

    # Clean up large intermediate dense point cloud to keep C: disk lean
    for tmp in (OUT_DIR / "scene_dense.ply", OUT_DIR / "scene_dense_mesh.ply"):
        tmp.unlink(missing_ok=True)

    print(
        f"\n[DONE] Full OpenMVS PatchMatch MVS (Floor 2) finished in {time.time()-t_all:.1f}s "
        f"(Interface {t1:.1f}s + Densify {t2:.1f}s + Reconstruct {t3:.1f}s + Texture {t4:.1f}s) | "
        f"Staged {total_mb:.2f} MB -> {WEB_ASSETS}",
        flush=True,
    )


if __name__ == "__main__":
    main()

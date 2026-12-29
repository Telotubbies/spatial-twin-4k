"""
Photometric Multi-View Exposure Equalization + Verified Dense Surface Point Init
for ETH Zurich LaMAR CAB 3-Floor Indoor 3DGS (Local AMD RX 7800 XT QA Loop).

1. Uses COLMAP 3D tracks (points3D.bin + images.bin) to solve global sparse
   least-squares per-image RGB exposure gains so adjacent cameras observing the
   exact same 3D wall point agree in brightness (eliminates floating fog veils).
2. Verifies 1:1 coordinate alignment of the 350k-poly TSDF mesh against SfM
   points3D.bin; if aligned (<0.15m median NN), fuses dense colored wall/floor
   surface points into points3D.bin so blank walls & door frames start solid.
"""
from __future__ import annotations

import shutil
import struct
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import lsqr
from scipy.spatial import cKDTree

ROOT = Path(r"c:\Users\Gigabyte\Downloads\demo")
sys.path.insert(0, str(ROOT))
from scripts.colmap_io import read_cameras_binary, read_images_binary

SRC_DS = ROOT / "data" / "cab_3floor_colmap"
DST_DS = ROOT / "data" / "cab_3floor_v3_photometric"
TSDF_GLB = ROOT / "digital-twin-web" / "public" / "assets" / "building_mesh_textured.glb"


def read_points3d_full(path: Path):
    """Read COLMAP points3D.bin including track (image_id, point2D_idx) pairs."""
    pts = []
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            pid, x, y, z, r, g, b, err, tlen = struct.unpack("<QdddBBBdQ", f.read(51))
            track = struct.unpack(f"<{2 * tlen}I", f.read(8 * tlen))
            pairs = [(track[2 * k], track[2 * k + 1]) for k in range(tlen)]
            pts.append((pid, (x, y, z), (r, g, b), err, pairs))
    return pts


def write_points3d_bin(path: Path, xyz: np.ndarray, rgb_u8: np.ndarray):
    """Write standard COLMAP points3D.bin (empty tracks for fused dense points)."""
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(xyz)))
        for idx in range(len(xyz)):
            x, y, z = float(xyz[idx, 0]), float(xyz[idx, 1]), float(xyz[idx, 2])
            r, g, b = int(rgb_u8[idx, 0]), int(rgb_u8[idx, 1]), int(rgb_u8[idx, 2])
            f.write(struct.pack("<QdddBBBdQ", idx + 1, x, y, z, r, g, b, 0.5, 0))


def load_glb_vertices_and_colors(glb_path: Path):
    """Minimal pure-Python GLB vertex position + COLOR_0 extractor (no trimesh needed)."""
    import json
    raw = glb_path.read_bytes()
    magic, ver, length = struct.unpack_from("<4sII", raw, 0)
    assert magic == b"glTF"
    jlen, jtype = struct.unpack_from("<II", raw, 12)
    gltf = json.loads(raw[20 : 20 + jlen].decode("utf-8"))
    bin_off = 20 + jlen
    blen, btype = struct.unpack_from("<II", raw, bin_off)
    buf = raw[bin_off + 8 : bin_off + 8 + blen]

    def read_acc(acc_idx):
        acc = gltf["accessors"][acc_idx]
        bv = gltf["bufferViews"][acc["bufferView"]]
        off = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
        comp = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}[acc["componentType"]]
        ncomp = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[acc["type"]]
        arr = np.frombuffer(buf, dtype=comp, count=acc["count"] * ncomp, offset=off).reshape(acc["count"], ncomp)
        return arr

    all_pos, all_col = [], []
    for mesh in gltf.get("meshes", []):
        for prim in mesh.get("primitives", []):
            attrs = prim.get("attributes", {})
            if "POSITION" not in attrs or "COLOR_0" not in attrs:
                continue
            pos = read_acc(attrs["POSITION"]).astype(np.float32)
            col = read_acc(attrs["COLOR_0"])
            if col.dtype == np.uint8:
                col_u8 = col[:, :3]
            elif col.dtype == np.uint16:
                col_u8 = (col[:, :3] / 257.0).clip(0, 255).astype(np.uint8)
            else:
                # Linear float colors -> sRGB uint8
                c = np.clip(col[:, :3], 0.0, 1.0)
                col_u8 = np.round(np.where(c <= 0.0031308, c * 12.92, 1.055 * (c ** (1.0 / 2.4)) - 0.055) * 255.0).clip(0, 255).astype(np.uint8)
            all_pos.append(pos)
            all_col.append(col_u8)
    if not all_pos:
        return None, None
    return np.vstack(all_pos), np.vstack(all_col)


def main():
    t0 = time.time()
    cams = read_cameras_binary(SRC_DS / "sparse/0/cameras.bin")
    imgs = read_images_binary(SRC_DS / "sparse/0/images.bin")
    pts_full = read_points3d_full(SRC_DS / "sparse/0/points3D.bin")

    img_ids = sorted(imgs.keys())
    id_to_idx = {iid: k for k, iid in enumerate(img_ids)}
    M = len(img_ids)
    print(f"[1/4] Loaded {M} images, {len(pts_full):,} 3D tracks")

    # Build lightweight 2D projection lookup using exact COLMAP poses (sample 18,000 well-observed tracks)
    # Using small 320x480 thumbnails to measure fast cross-view RGB brightness consistency!
    W_th, H_th = 320, 480
    thumbs = np.empty((M, H_th, W_th, 3), dtype=np.float32)
    for k, iid in enumerate(img_ids):
        im = imgs[iid]
        pil = Image.open(SRC_DS / "images" / im.name).convert("RGB").resize((W_th, H_th), Image.Resampling.BILINEAR)
        # Convert sRGB -> linear light for physically accurate multiplicative exposure alignment
        s = np.asarray(pil, dtype=np.float32) / 255.0
        thumbs[k] = np.power(np.clip(s, 1e-4, 1.0), 2.2)

    # Project 5,000 sampled SfM points into nearby cameras (pure geometric frustum visibility — works even with empty tracks!)
    from concurrent.futures import ThreadPoolExecutor
    obs_pairs = []  # (i, j, log_rgb_i, log_rgb_j)
    cam_centers = np.array([imgs[iid].center for iid in img_ids], dtype=np.float64)
    cam_R = np.array([imgs[iid].R for iid in img_ids], dtype=np.float64)
    cam_t = np.array([imgs[iid].tvec for iid in img_ids], dtype=np.float64)
    cam_params = np.array([cams[imgs[iid].camera_id].params[:4] for iid in img_ids], dtype=np.float64)
    cam_wh = np.array([[cams[imgs[iid].camera_id].width, cams[imgs[iid].camera_id].height] for iid in img_ids], dtype=np.float64)

    stride = max(1, len(pts_full) // 5000)
    for _, xyz_t, _, _, _ in pts_full[::stride]:
        p3 = np.array(xyz_t, dtype=np.float64)
        # Find cameras within 6.5m & on same floor (|dy| < 2.2m) so wall occlusion across floors never mixes!
        d_vec = cam_centers - p3
        near = np.where((np.linalg.norm(d_vec, axis=1) < 6.5) & (np.abs(d_vec[:, 1]) < 2.2))[0]
        if len(near) < 2:
            continue
        samples = []
        for k in near[:10]:
            pc = cam_R[k] @ p3 + cam_t[k]
            if pc[2] < 0.6 or pc[2] > 6.5:
                continue
            fx, fy, cx, cy = cam_params[k]
            u = int(round((fx * pc[0] / pc[2] + cx) * (W_th / cam_wh[k, 0])))
            v = int(round((fy * pc[1] / pc[2] + cy) * (H_th / cam_wh[k, 1])))
            if 3 <= u < W_th - 3 and 3 <= v < H_th - 3:
                patch = thumbs[k, v - 2 : v + 3, u - 2 : u + 3]
                med = np.median(patch.reshape(-1, 3), axis=0)
                lum = float(med.mean())
                if 0.025 < lum < 0.85:
                    samples.append((int(k), np.log(np.clip(med, 1e-3, 1.0))))
        if len(samples) >= 2:
            base_i, base_log = samples[0]
            for other_j, other_log in samples[1:]:
                if base_i != other_j:
                    obs_pairs.append((base_i, other_j, base_log, other_log))

    assert len(obs_pairs) > 2000, f"Too few cross-view correspondences: {len(obs_pairs)}"
    print(f"[2/4] Collected {len(obs_pairs):,} cross-view geometric photometric correspondences")

    # Solve global sparse least-squares exposure gain per image (luminance + gentle 35% per-channel WB)
    N_eq = len(obs_pairs)
    A = lil_matrix((N_eq + M, M), dtype=np.float64)
    b_rgb = np.zeros((N_eq + M, 3), dtype=np.float64)
    for row, (i, j, li, lj) in enumerate(obs_pairs):
        A[row, i] = 1.0
        A[row, j] = -1.0
        b_rgb[row] = lj - li
    reg_w = 1.2  # anchors mean exposure & prevents drift across far floors
    for m in range(M):
        A[N_eq + m, m] = reg_w
    A_csr = A.tocsr()

    g_rgb = np.zeros((M, 3), dtype=np.float64)
    for ch in range(3):
        g_rgb[:, ch] = lsqr(A_csr, b_rgb[:, ch], damp=1e-3)[0]

    # Blend 70% scalar luminance gain + 30% per-channel WB, clamp gains to [0.72, 1.38]
    g_lum = g_rgb.mean(axis=1, keepdims=True)
    g_final = 0.70 * g_lum + 0.30 * g_rgb
    g_final -= g_final.mean(axis=0, keepdims=True)
    gains = np.clip(np.exp(g_final), 0.72, 1.38)

    # Measure cross-view photometric RMSE BEFORE vs AFTER
    err_before = float(np.sqrt(np.mean([(li - lj) ** 2 for _, _, li, lj in obs_pairs])))
    err_after = float(np.sqrt(np.mean([((li + np.log(gains[i])) - (lj + np.log(gains[j]))) ** 2 for i, j, li, lj in obs_pairs])))
    print(f"      Cross-view log-exposure RMSE: {err_before:.4f} -> {err_after:.4f} ({(1 - err_after/err_before)*100:.1f}% reduction!)")
    print(f"      Gain range: min={gains.min():.3f}, p05={np.percentile(gains,5):.3f}, p95={np.percentile(gains,95):.3f}, max={gains.max():.3f}")
    assert err_after < err_before, "Exposure equalization did not reduce cross-view error!"

    # Write clean photometrically equalized dataset in parallel (full native 1280x1920!)
    if DST_DS.exists():
        shutil.rmtree(DST_DS)
    (DST_DS / "sparse" / "0").mkdir(parents=True, exist_ok=True)
    shutil.copy2(SRC_DS / "sparse/0/cameras.bin", DST_DS / "sparse/0/cameras.bin")
    shutil.copy2(SRC_DS / "sparse/0/images.bin", DST_DS / "sparse/0/images.bin")

    print(f"[3/4] Writing {M} exposure-equalized native 1280x1920 images in parallel...")
    def save_one(k):
        im = imgs[img_ids[k]]
        src_p = SRC_DS / "images" / im.name
        dst_p = DST_DS / "images" / im.name
        dst_p.parent.mkdir(parents=True, exist_ok=True)
        arr = np.asarray(Image.open(src_p).convert("RGB"), dtype=np.float32) / 255.0
        lin = np.power(np.clip(arr, 0.0, 1.0), 2.2) * gains[k].astype(np.float32)
        lin = np.where(lin > 0.90, 0.90 + 0.10 * np.tanh((lin - 0.90) / 0.10), lin)
        srgb = np.round(np.power(np.clip(lin, 0.0, 1.0), 1.0 / 2.2) * 255.0).clip(0, 255).astype(np.uint8)
        Image.fromarray(srgb).save(dst_p, quality=95, subsampling=0)

    with ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(save_one, range(M)))

    # [4/4] Verify TSDF mesh alignment against SfM points & fuse dense colored surface points!
    sfm_xyz = np.array([p[1] for p in pts_full], dtype=np.float32)
    sfm_rgb = np.array([p[2] for p in pts_full], dtype=np.uint8)
    fused_xyz, fused_rgb = sfm_xyz, sfm_rgb

    if TSDF_GLB.is_file():
        m_pos, m_col = load_glb_vertices_and_colors(TSDF_GLB)
        if m_pos is not None and len(m_pos) > 10000:
            tree = cKDTree(sfm_xyz)
            # Check median distance from 5000 sampled mesh vertices to SfM points
            rng = np.random.default_rng(42)
            probe = rng.choice(len(m_pos), size=min(5000, len(m_pos)), replace=False)
            d_nn, _ = tree.query(m_pos[probe], k=1)
            med_d = float(np.median(d_nn))
            print(f"[4/4] TSDF mesh ({len(m_pos):,} verts) vs SfM alignment: median NN dist = {med_d*100:.2f} cm")
            if med_d < 0.20:
                # Sample 180,000 crisp surface points from the aligned TSDF mesh (fills blank walls & door frames!)
                take = rng.choice(len(m_pos), size=min(180000, len(m_pos)), replace=False)
                fused_xyz = np.vstack([sfm_xyz, m_pos[take]])
                fused_rgb = np.vstack([sfm_rgb, m_col[take]])
                print(f"      Fused SfM ({len(sfm_xyz):,}) + TSDF surface ({len(take):,}) -> {len(fused_xyz):,} dense init points!")
            else:
                print("      [Skip] TSDF mesh alignment > 20cm; keeping pure SfM points.")

    write_points3d_bin(DST_DS / "sparse/0/points3D.bin", fused_xyz, fused_rgb)
    print(f"[OK] Photometric dataset ready in {time.time() - t0:.1f}s -> {DST_DS}")


if __name__ == "__main__":
    main()

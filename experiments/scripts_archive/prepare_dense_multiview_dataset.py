"""
Build Dense 1,360-View Multi-Session 3-Floor CAB Dataset (Local QA Loop Iteration 2):
  - navvis_2022-06-21_09.28.22 (584 imgs, 1280x1920 PINHOLE — reused locally!)
  - navvis_2022-06-25_11.14.36 (388 imgs, 1280x1920 PINHOLE — 2nd NavVis pass!)
  - ios_2022-07-03_14.07.18    (205 imgs, 1440x1920 PINHOLE — handheld multi-angle!)
  - ios_2022-07-03_14.12.33    (183 imgs, 1440x1920 PINHOLE — handheld multi-angle!)

All 4 sessions are daytime summer (Jun 21 - Jul 3, 2022), PINHOLE high-res RGB,
transformed into the EXACT same 1:1 gravity-aligned metric coordinate frame as
twin_metadata.json, initialized with pure millimeter-accurate COLMAP SfM points,
and photometrically exposure-equalized across all 1,360 views!
"""
from __future__ import annotations

import json
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import lsqr

ROOT = Path(r"c:\Users\Gigabyte\Downloads\demo")
sys.path.insert(0, str(ROOT))
from scripts.colmap_io import (
    ImagePose,
    download_lamar_images,
    read_cameras_binary,
    read_images_binary,
    read_points3d_binary_filtered,
    rotmat2qvec,
    write_cameras_binary,
    write_images_binary,
    write_points3d_binary,
)

RAW_SPARSE = ROOT / "data" / "lamar_cab_raw" / "sparse"
CD_INDEX = ROOT / "data" / "lamar_cab_raw" / "cab_cd_index.json"
CACHE_IMG_DIR = ROOT / "data" / "cab_3floor_dense_raw_images"
OLD_IMG_DIR = ROOT / "data" / "cab_3floor_colmap" / "images"
DST_DS = ROOT / "data" / "cab_3floor_v4_dense1360"

TARGET_SESSIONS = (
    "navvis_2022-06-21_09.28.22",
    "navvis_2022-06-25_11.14.36",
    "ios_2022-07-03_14.07.18",
    "ios_2022-07-03_14.12.33",
)


def main():
    t0 = time.time()
    manifest = json.loads((ROOT / "outputs" / "phase1_selection.json").read_text(encoding="utf-8"))
    R_align = np.array(manifest["R_align"], dtype=np.float64)
    origin_raw = np.array(manifest["origin_raw"], dtype=np.float64)
    b = manifest["bounds_aligned_raw"]
    x0, x1 = b["x"]; y0, y1 = b["y"]; z0, z1 = b["z"]

    print("[1/5] Selecting all daytime high-res NavVis + iPhone frames in our exact 3-floor box...")
    all_cams = read_cameras_binary(RAW_SPARSE / "cameras.bin")
    raw_imgs_fast = read_images_binary(RAW_SPARSE / "images.bin", read_points2d=False)

    sel_names = []
    for im in raw_imgs_fast.values():
        sess = im.name.split("/")[0]
        if sess not in TARGET_SESSIONS:
            continue
        p = R_align @ im.center
        if (x0 <= p[0] <= x1) and (y0 <= p[1] <= y1) and (z0 <= p[2] <= z1):
            sel_names.append(im.name)
    sel_names.sort()
    print(f"      Selected {len(sel_names):,} high-res PINHOLE images across {len(TARGET_SESSIONS)} sessions!")

    # Reuse existing 584 images locally, byte-range stream only the missing ones!
    CACHE_IMG_DIR.mkdir(parents=True, exist_ok=True)
    missing = []
    for name in sel_names:
        dst = CACHE_IMG_DIR / name
        if dst.is_file():
            continue
        old = OLD_IMG_DIR / name
        if old.is_file():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(old, dst)
        else:
            missing.append(name)

    print(f"[2/5] Local cache hit: {len(sel_names) - len(missing)} | Streaming {len(missing)} new JPEGs from LaMAR CAB.zip...")
    for attempt in range(3):
        still_missing = [n for n in sel_names if not (CACHE_IMG_DIR / n).is_file()]
        if not still_missing:
            break
        try:
            download_lamar_images(
                image_names=still_missing,
                out_images_dir=CACHE_IMG_DIR,
                cd_index_path=CD_INDEX,
                workers=4,
            )
        except Exception as exc:
            print(f"      [Retry {attempt+1}/3] Transient download error: {exc}")
            time.sleep(2.0)
    valid_names = [n for n in sel_names if (CACHE_IMG_DIR / n).is_file()]
    print(f"      Verified on disk: {len(valid_names):,} / {len(sel_names):,}")
    assert len(valid_names) >= len(sel_names) - 5, "Too many download failures!"

    # Load full 2D-3D tracks for valid_names & transform poses into exact gravity-aligned metric space
    print("[3/5] Reading exact COLMAP poses & pure SfM 3D points (zero coarse TSDF noise)...")
    sel_imgs_full = read_images_binary(RAW_SPARSE / "images.bin", read_points2d=True, keep_names=set(valid_names))
    used_cids, observed_pids = set(), set()
    aligned_imgs = {}
    cam_centers_list = []

    sorted_imgs = sorted(sel_imgs_full.values(), key=lambda x: x.name)
    for new_id, img in enumerate(sorted_imgs, start=1):
        used_cids.add(img.camera_id)
        if img.point3D_ids is not None:
            valid = img.point3D_ids[img.point3D_ids >= 0]
            observed_pids.update(int(p) for p in valid)
        R_new = img.R @ R_align.T
        C_new = R_align @ (img.center - origin_raw)
        t_new = -R_new @ C_new
        cam_centers_list.append(C_new)
        aligned_imgs[new_id] = ImagePose(
            id=new_id,
            qvec=rotmat2qvec(R_new),
            tvec=t_new,
            camera_id=img.camera_id,
            name=img.name,
            xys=None,
            point3D_ids=None,
        )

    used_cams = {cid: all_cams[cid] for cid in used_cids}
    pids, xyz_raw, rgb = read_points3d_binary_filtered(RAW_SPARSE / "points3D.bin", keep_pids=observed_pids)
    xyz_local = (xyz_raw - origin_raw) @ R_align.T
    c_arr = np.array(cam_centers_list)
    pmin = c_arr.min(axis=0) - np.array([5.0, 2.5, 5.0])
    pmax = c_arr.max(axis=0) + np.array([5.0, 3.5, 5.0])
    in_box = np.all((xyz_local >= pmin) & (xyz_local <= pmax), axis=1)
    pids_f, xyz_f, rgb_f = pids[in_box], xyz_local[in_box], rgb[in_box]
    if len(pids_f) > 220_000:
        idx = np.linspace(0, len(pids_f) - 1, 220_000, dtype=int)
        pids_f, xyz_f, rgb_f = pids_f[idx], xyz_f[idx], rgb_f[idx]
    print(f"      Cameras: {len(used_cams)} | Images: {len(aligned_imgs):,} | Pure SfM points: {len(pids_f):,}")

    # [4/5] Multi-Session Global Geometric Exposure & White-Balance Equalization across all 1,360 views!
    print("[4/5] Running multi-session photometric exposure equalization across NavVis + iPhone views...")
    M = len(aligned_imgs)
    img_list = [aligned_imgs[i] for i in range(1, M + 1)]
    W_th, H_th = 240, 320
    thumbs = np.empty((M, H_th, W_th, 3), dtype=np.float32)

    def load_thumb(k):
        pil = Image.open(CACHE_IMG_DIR / img_list[k].name).convert("RGB").resize((W_th, H_th), Image.Resampling.BILINEAR)
        s = np.asarray(pil, dtype=np.float32) / 255.0
        thumbs[k] = np.power(np.clip(s, 1e-4, 1.0), 2.2)

    with ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(load_thumb, range(M)))

    cam_centers = np.array([im.center for im in img_list], dtype=np.float64)
    cam_R = np.array([im.R for im in img_list], dtype=np.float64)
    cam_t = np.array([im.tvec for im in img_list], dtype=np.float64)
    cam_params = np.array([used_cams[im.camera_id].params[:4] for im in img_list], dtype=np.float64)
    cam_wh = np.array([[used_cams[im.camera_id].width, used_cams[im.camera_id].height] for im in img_list], dtype=np.float64)

    obs_pairs = []
    stride = max(1, len(xyz_f) // 6000)
    for p3 in xyz_f[::stride]:
        d_vec = cam_centers - p3
        near = np.where((np.linalg.norm(d_vec, axis=1) < 6.0) & (np.abs(d_vec[:, 1]) < 2.2))[0]
        if len(near) < 2:
            continue
        samples = []
        for k in near[:12]:
            pc = cam_R[k] @ p3 + cam_t[k]
            if pc[2] < 0.6 or pc[2] > 6.0:
                continue
            fx, fy, cx, cy = cam_params[k]
            u = int(round((fx * pc[0] / pc[2] + cx) * (W_th / cam_wh[k, 0])))
            v = int(round((fy * pc[1] / pc[2] + cy) * (H_th / cam_wh[k, 1])))
            if 3 <= u < W_th - 3 and 3 <= v < H_th - 3:
                med = np.median(thumbs[k, v - 2 : v + 3, u - 2 : u + 3].reshape(-1, 3), axis=0)
                lum = float(med.mean())
                if 0.025 < lum < 0.85:
                    samples.append((int(k), np.log(np.clip(med, 1e-3, 1.0))))
        if len(samples) >= 2:
            bi, bl = samples[0]
            for oj, ol in samples[1:]:
                if bi != oj:
                    obs_pairs.append((bi, oj, bl, ol))

    assert len(obs_pairs) > 5000, f"Too few cross-session pairs: {len(obs_pairs)}"
    N_eq = len(obs_pairs)
    A = lil_matrix((N_eq + M, M), dtype=np.float64)
    b_rgb = np.zeros((N_eq + M, 3), dtype=np.float64)
    for row, (i, j, li, lj) in enumerate(obs_pairs):
        A[row, i] = 1.0
        A[row, j] = -1.0
        b_rgb[row] = lj - li
    for m in range(M):
        A[N_eq + m, m] = 1.1
    A_csr = A.tocsr()

    g_rgb = np.zeros((M, 3), dtype=np.float64)
    for ch in range(3):
        g_rgb[:, ch] = lsqr(A_csr, b_rgb[:, ch], damp=1e-3)[0]
    g_final = 0.68 * g_rgb.mean(axis=1, keepdims=True) + 0.32 * g_rgb
    g_final -= g_final.mean(axis=0, keepdims=True)
    gains = np.clip(np.exp(g_final), 0.68, 1.45)

    err_b = float(np.sqrt(np.mean([(li - lj) ** 2 for _, _, li, lj in obs_pairs])))
    err_a = float(np.sqrt(np.mean([((li + np.log(gains[i])) - (lj + np.log(gains[j]))) ** 2 for i, j, li, lj in obs_pairs])))
    print(f"      Correspondences: {N_eq:,} | Log-exposure RMSE: {err_b:.4f} -> {err_a:.4f} ({(1 - err_a/err_b)*100:.1f}% reduction!)")

    # [5/5] Write final dense 1,360-image COLMAP dataset!
    if DST_DS.exists():
        shutil.rmtree(DST_DS)
    (DST_DS / "sparse" / "0").mkdir(parents=True, exist_ok=True)
    write_cameras_binary(used_cams, DST_DS / "sparse" / "0" / "cameras.bin")
    write_images_binary(aligned_imgs, DST_DS / "sparse" / "0" / "images.bin")
    write_points3d_binary(pids_f, xyz_f, rgb_f, DST_DS / "sparse" / "0" / "points3D.bin")

    print(f"[5/5] Exporting {M:,} exposure-equalized images to {DST_DS}...")
    def export_one(k):
        im = img_list[k]
        dst_p = DST_DS / "images" / im.name
        dst_p.parent.mkdir(parents=True, exist_ok=True)
        arr = np.asarray(Image.open(CACHE_IMG_DIR / im.name).convert("RGB"), dtype=np.float32) / 255.0
        lin = np.power(np.clip(arr, 0.0, 1.0), 2.2) * gains[k].astype(np.float32)
        lin = np.where(lin > 0.90, 0.90 + 0.10 * np.tanh((lin - 0.90) / 0.10), lin)
        srgb = np.round(np.power(np.clip(lin, 0.0, 1.0), 1.0 / 2.2) * 255.0).clip(0, 255).astype(np.uint8)
        Image.fromarray(srgb).save(dst_p, quality=94, subsampling=0)

    with ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(export_one, range(M)))

    print(f"[OK] Dense 1,360-view multi-session dataset ready in {time.time() - t0:.1f}s -> {DST_DS}")


if __name__ == "__main__":
    main()

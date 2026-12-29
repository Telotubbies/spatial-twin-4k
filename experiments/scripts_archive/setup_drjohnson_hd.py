"""
Download & Gravity-Align INRIA Deep Blending `drjohnson` (263-view static high-overlap
multi-room indoor building — 29.5+ dB PSNR / 0.90+ SSIM gold-standard 3DGS benchmark)
for razor-sharp, zero-haze Tesla FSD v15 Reality View demonstration on local RX 7800 XT!
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image
from plyfile import PlyData, PlyElement
from scipy.ndimage import uniform_filter

ROOT = Path(r"c:\Users\Gigabyte\Downloads\demo")
sys.path.insert(0, str(ROOT))
from scripts.colmap_io import (
    ImagePose,
    read_cameras_binary,
    read_images_binary,
    read_points3d_binary_filtered,
    rotmat2qvec,
    write_cameras_binary,
    write_images_binary,
    write_points3d_binary,
)

ZIP_URL = "https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/datasets/input/tandt_db.zip"
ZIP_PATH = ROOT / "data" / "tandt_db.zip"
RAW_DRJ = ROOT / "data" / "drjohnson_raw"
ALIGNED_DRJ = ROOT / "data" / "drjohnson_aligned"
OUT_DIR = ROOT / "outputs" / "qa_loop" / "drjohnson_hd"
BRUSH_EXE = ROOT / "tools" / "brush" / "brush_app.exe"
WEB_ASSETS = ROOT / "digital-twin-web" / "public" / "assets"


def download_zip():
    ZIP_PATH.parent.mkdir(parents=True, exist_ok=True)
    if ZIP_PATH.is_file() and ZIP_PATH.stat().st_size > 600_000_000:
        print(f"[1/5] Cached {ZIP_PATH.name} ({ZIP_PATH.stat().st_size/1e6:.1f} MB)")
        return
    print(f"[1/5] Downloading {ZIP_URL} (~651 MB)...")
    t0 = time.time()
    req = urllib.request.Request(ZIP_URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(ZIP_PATH, "wb") as f:
        total = int(resp.headers.get("Content-Length", 0))
        done = 0
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if done % (64 * 1024 * 1024) < 1024 * 1024:
                print(f"      {done/1e6:.0f} / {total/1e6:.0f} MB ({done/max(time.time()-t0,0.1)/1e6:.1f} MB/s)", flush=True)
    print(f"      Downloaded in {time.time()-t0:.1f}s")


def extract_drjohnson():
    if (RAW_DRJ / "sparse/0/images.bin").is_file():
        print(f"[2/5] Already extracted {RAW_DRJ}")
        return
    print("[2/5] Extracting db/drjohnson from tandt_db.zip...")
    RAW_DRJ.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        for info in zf.infolist():
            if info.filename.startswith("db/drjohnson/") and not info.is_dir():
                rel = info.filename[len("db/drjohnson/") :]
                dst = RAW_DRJ / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info) as src, open(dst, "wb") as out:
                    shutil.copyfileobj(src, out)


def gravity_align_drjohnson():
    """Align camera up-vectors to +Y UP and floor to Y=0 for seamless Three.js Reality View."""
    print("[3/5] Gravity-aligning drjohnson COLMAP (+Y UP, floor ~0m)...")
    cams = read_cameras_binary(RAW_DRJ / "sparse/0/cameras.bin")
    imgs = read_images_binary(RAW_DRJ / "sparse/0/images.bin", read_points2d=False)
    pids, xyz, rgb = read_points3d_binary_filtered(RAW_DRJ / "sparse/0/points3D.bin", keep_pids=None)

    # Estimate world UP from average camera -Y axis (in COLMAP OpenCV convention, -Y is camera UP!)
    ups = np.array([im.R.T @ np.array([0.0, -1.0, 0.0]) for im in imgs.values()])
    up_mean = ups.mean(axis=0)
    up_mean /= np.linalg.norm(up_mean)

    # Build orthonormal rotation R_align mapping up_mean -> [0, 1, 0]
    ref = np.array([1.0, 0.0, 0.0]) if abs(up_mean[0]) < 0.9 else np.array([0.0, 0.0, 1.0])
    x_axis = np.cross(up_mean, ref); x_axis /= np.linalg.norm(x_axis)
    z_axis = np.cross(x_axis, up_mean); z_axis /= np.linalg.norm(z_axis)
    R_align = np.vstack([x_axis, up_mean, z_axis])  # maps world -> (+X, +Y_up, +Z)

    centers_rot = np.array([R_align @ im.center for im in imgs.values()])
    # Normalize scale so camera height above floor is ~1.55m (metric indoor scale!)
    pts_rot = xyz @ R_align.T
    cam_y = float(np.median(centers_rot[:, 1]))
    floor_y_raw = float(np.percentile(pts_rot[:, 1], 5))
    h_raw = max(cam_y - floor_y_raw, 0.5)
    scale = 1.55 / h_raw
    origin_rot = np.array([float(np.mean(centers_rot[:, 0])), floor_y_raw, float(np.mean(centers_rot[:, 2]))])

    if ALIGNED_DRJ.exists():
        shutil.rmtree(ALIGNED_DRJ)
    (ALIGNED_DRJ / "sparse/0").mkdir(parents=True, exist_ok=True)
    shutil.copytree(RAW_DRJ / "images", ALIGNED_DRJ / "images")

    aligned_imgs = {}
    cam_poses_meta = []
    for iid, im in sorted(imgs.items()):
        R_new = im.R @ R_align.T
        C_new = (R_align @ im.center - origin_rot) * scale
        t_new = -R_new @ C_new
        aligned_imgs[iid] = ImagePose(id=iid, qvec=rotmat2qvec(R_new), tvec=t_new, camera_id=im.camera_id, name=im.name)
        cam_poses_meta.append({"pos": [round(float(x), 3) for x in C_new], "floor_index": 0})

    xyz_new = (pts_rot - origin_rot) * scale
    write_cameras_binary(cams, ALIGNED_DRJ / "sparse/0/cameras.bin")
    write_images_binary(aligned_imgs, ALIGNED_DRJ / "sparse/0/images.bin")
    write_points3d_binary(pids, xyz_new, rgb, ALIGNED_DRJ / "sparse/0/points3D.bin")

    # Generate minimap & metadata JSON for drjohnson Reality View!
    bmin = np.percentile(xyz_new, 1, axis=0)
    bmax = np.percentile(xyz_new, 99, axis=0)
    c_arr = np.array([p["pos"] for p in cam_poses_meta])
    # Pick 4 well-spaced interior waypoints along X/Z span
    order_x = np.argsort(c_arr[:, 0])
    wps = []
    labels = ["Hallway Entry", "Main Living Room", "Dining Gallery", "Back Study"]
    for idx_k, frac in enumerate([0.12, 0.38, 0.65, 0.88]):
        ci = order_x[int(frac * (len(order_x) - 1))]
        pos = c_arr[ci]
        # look toward centroid
        look = c_arr.mean(axis=0) - pos
        look[1] = 0
        look = look / max(np.linalg.norm(look), 1e-4)
        tgt = pos + look * 3.0
        wps.append({
            "id": f"drj_wp_{idx_k+1}",
            "floor_id": "floor_1",
            "label": labels[idx_k],
            "position": [round(float(x), 3) for x in pos],
            "target": [round(float(x), 3) for x in tgt],
        })

    # Render crisp top-down minimap
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x0, x1 = float(bmin[0] - 0.8), float(bmax[0] + 0.8)
    z0, z1 = float(bmin[2] - 0.8), float(bmax[2] + 0.8)
    sp = max(x1 - x0, z1 - z0)
    cx, cz = (x0 + x1) / 2, (z0 + z1) / 2
    x0, x1, z0, z1 = cx - sp / 2, cx + sp / 2, cz - sp / 2, cz + sp / 2
    fig, ax = plt.subplots(figsize=(4, 4), dpi=128)
    fig.patch.set_facecolor("#0b0e14"); ax.set_facecolor("#0b0e14")
    ax.scatter(xyz_new[::2, 0], xyz_new[::2, 2], s=0.45, c="#cbd5e1", alpha=0.4, linewidths=0)
    ax.scatter(c_arr[:, 0], c_arr[:, 2], s=8, c="#38bdf8", alpha=0.85, linewidths=0)
    ax.set_xlim(x0, x1); ax.set_ylim(z1, z0); ax.axis("off"); plt.subplots_adjust(0, 0, 1, 1)
    fig.savefig(WEB_ASSETS / "map_drjohnson.png", facecolor="#0b0e14"); plt.close(fig)

    meta = {
        "title": "HD Multi-Room Interior (drjohnson · 29+ dB 3DGS)",
        "splat_url": "/assets/drjohnson_hd.spz",
        "bounds": {"min": [round(float(x), 3) for x in bmin], "max": [round(float(x), 3) for x in bmax]},
        "dollhouse_view": {
            "position": [round(float(cx + sp * 0.75), 3), round(float(bmax[1] + sp * 0.65), 3), round(float(cz + sp * 0.75), 3)],
            "target": [round(float(cx), 3), round(float((bmin[1] + bmax[1]) * 0.45), 3), round(float(cz), 3)],
        },
        "floors": [{
            "id": "floor_1", "index": 0, "label": "Multi-Room Interior · HD",
            "floor_y": 0.0, "camera_y": 1.55,
            "slice_y_min": -0.4, "slice_y_max": round(float(bmax[1] + 0.5), 2),
            "default_view": {"position": wps[0]["position"], "target": wps[0]["target"]},
        }],
        "waypoints": wps,
        "camera_poses": cam_poses_meta,
        "minimap": {"x_min": round(x0, 3), "x_max": round(x1, 3), "z_min": round(z0, 3), "z_max": round(z1, 3), "images": {"all": "/assets/map_drjohnson.png", "floor_1": "/assets/map_drjohnson.png"}},
    }
    (WEB_ASSETS / "drjohnson_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"      Aligned {len(aligned_imgs)} images, {len(xyz_new):,} SfM points (scale={scale:.3f}, cam_y~1.55m)")


def train_and_evaluate():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    steps = 30000
    raw_ply = OUT_DIR / f"drjohnson_{steps}.ply"
    eval_dir = OUT_DIR / f"eval_{steps}"

    print(f"[4/5] Training Brush locally on AMD RX 7800 XT ({steps:,} steps @ 1600px, SH3, max=2.0M)...")
    t0 = time.time()
    cmd = [
        str(BRUSH_EXE), str(ALIGNED_DRJ),
        "--total-steps", str(steps),
        "--max-resolution", "1600",
        "--sh-degree", "3",
        "--max-splats", "2000000",
        "--refine-every", "200",
        "--growth-stop-iter", "18000",
        "--growth-grad-threshold", "0.000035",
        "--growth-select-fraction", "0.10",
        "--ssim-weight", "0.20",
        "--scale-loss-weight", "1e-8",
        "--opac-loss-weight", "1e-9",
        "--mean-noise-weight", "25",
        "--eval-split-every", "8",
        "--eval-every", str(steps),
        "--eval-save-to-disk",
        "--export-every", str(steps),
        "--export-path", str(OUT_DIR),
        "--export-name", "drjohnson_{iter}.ply",
        "--seed", "42",
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    dt = time.time() - t0
    if r.returncode != 0:
        print("STDERR:", (r.stderr or r.stdout)[-1000:])
        raise RuntimeError(f"Brush failed: {r.returncode}")
    print(f"      Trained in {dt:.1f}s ({steps/max(dt,1):.1f} it/s)")

    # Measure held-out PSNR & SSIM!
    imgs = read_images_binary(ALIGNED_DRJ / "sparse/0/images.bin")
    by_stem = {Path(im.name).stem: im for im in imgs.values()}
    psnrs, ssims = [], []
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    for p in sorted(eval_dir.glob("*.png")):
        im = by_stem.get(p.stem)
        if im is None: continue
        rn = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0
        gt = np.asarray(Image.open(ALIGNED_DRJ / "images" / im.name).convert("RGB").resize((rn.shape[1], rn.shape[0]), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        psnrs.append(-10.0 * np.log10(max(float(np.mean((rn - gt) ** 2)), 1e-10)))
        ma = uniform_filter(rn, size=(11, 11, 1)); mb = uniform_filter(gt, size=(11, 11, 1))
        sa = uniform_filter(rn*rn, size=(11,11,1)) - ma*ma; sb = uniform_filter(gt*gt, size=(11,11,1)) - mb*mb
        sab = uniform_filter(rn*gt, size=(11,11,1)) - ma*mb
        ssims.append(float(np.mean(((2*ma*mb + C1)*(2*sab + C2))/((ma*ma+mb*mb+C1)*(sa+sb+C2)+1e-8))))

    print(f"[5/5] HELD-OUT EVAL ({len(psnrs)} unseen views): PSNR = {np.mean(psnrs):.2f} dB (med {np.median(psnrs):.2f}) | SSIM = {np.mean(ssims):.4f}")

    # Light OOB/dust filter + High-Precision SPZ v3 (fractionalBits=13)
    ply = PlyData.read(str(raw_ply))
    v = ply["vertex"].data
    op = 1.0 / (1.0 + np.exp(-np.clip(v["opacity"].astype(np.float64), -20, 20)))
    sc = np.exp(np.column_stack([v["scale_0"], v["scale_1"], v["scale_2"]]).astype(np.float64))
    keep = np.all(np.isfinite(np.column_stack([v["x"], v["y"], v["z"]])), axis=1) & (op >= 0.015) & (sc.max(axis=1) <= 0.8)
    v_c = v[keep]
    clean_ply = OUT_DIR / "drjohnson_clean.ply"
    PlyData([PlyElement.describe(v_c, "vertex")], text=False).write(str(clean_ply))

    out_spz = WEB_ASSETS / "drjohnson_hd.spz"
    mjs = ROOT / "digital-twin-web" / "_drj_spz.mjs"
    mjs.write_text(
        f"import fs from 'node:fs'; import {{ transcodeSpz }} from '@sparkjsdev/spark';\n"
        f"const b = fs.readFileSync({json.dumps(str(clean_ply))});\n"
        f"const {{ fileBytes }} = await transcodeSpz({{ inputs: [{{ fileBytes: new Uint8Array(b.buffer, b.byteOffset, b.byteLength), pathOrUrl: 'm.ply' }}], maxSh: 3, fractionalBits: 13, opacityThreshold: 0.015, version: 3 }});\n"
        f"fs.writeFileSync({json.dumps(str(out_spz))}, Buffer.from(fileBytes));\n"
        f"console.log('SPZ v3:', (fileBytes.length/1e6).toFixed(2), 'MB');\n",
        encoding="utf-8",
    )
    r2 = subprocess.run(["node", str(mjs)], cwd=str(ROOT / "digital-twin-web"), capture_output=True, text=True)
    if r2.returncode != 0:
        raise RuntimeError(r2.stderr)
    print("     ", r2.stdout.strip(), f"| {len(v_c):,} splats")
    (OUT_DIR / "scorecard.json").write_text(json.dumps({
        "train_sec": round(dt, 1),
        "n_eval": len(psnrs),
        "psnr_mean": round(float(np.mean(psnrs)), 2),
        "psnr_med": round(float(np.median(psnrs)), 2),
        "ssim_mean": round(float(np.mean(ssims)), 4),
        "splat_count": int(len(v_c)),
        "spz_mb": round(out_spz.stat().st_size / 1e6, 2),
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    download_zip()
    extract_drjohnson()
    gravity_align_drjohnson()
    train_and_evaluate()

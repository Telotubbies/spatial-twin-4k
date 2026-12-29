"""
Stage 3 of Local NVIDIA Difix3D+ 3DGS Distillation (runs in .venv on AMD RX 7800 XT):
1. Builds data/cab_3floor_v5_difix_distilled/ using Windows hardlinks (zero extra disk bloat!)
   combining all 1,360 equalized real views + the 80 NVIDIA Difix3D+-restored novel corridor views.
2. Trains Brush v0.3.0 on AMD RX 7800 XT (48,000 steps @ 1600px SH3 max=2.0M).
3. Independently evaluates ONLY real camera held-out views (excluding zzz_difix_*) for 100% honest
   apples-to-apples PSNR / SSIM / Sharpness vs v4_dense1360.
4. Exports wall-preserving SPZ v3 -> digital-twin-web/public/assets/building_twin_difix3d.spz.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import struct
import subprocess
import time
from pathlib import Path

import numpy as np
from PIL import Image
from plyfile import PlyData, PlyElement

ROOT = Path(r"c:\Users\Gigabyte\Downloads\demo")
SRC_DS = ROOT / "data" / "cab_3floor_v4_dense1360"
DST_DS = ROOT / "data" / "cab_3floor_v5_difix_distilled"
DISTILL_DIR = ROOT / "outputs" / "difix3d_distill"
FIXED_DIR = DISTILL_DIR / "novel_fixed"
OUT_DIR = ROOT / "outputs" / "qa_loop" / "v5_difix3d"
BRUSH_EXE = ROOT / "tools" / "brush" / "brush_app.exe"
NODE_TRANSCODER = ROOT / "scripts" / "ply_to_spz.mjs"
WEB_ASSETS = ROOT / "digital-twin-web" / "public" / "assets"

CAM_NPARAMS = {0: 3, 1: 4, 2: 4, 3: 5, 4: 8, 5: 8, 6: 12, 7: 5, 8: 4, 9: 5, 10: 12}


def build_distilled_dataset():
    manifest = json.loads((DISTILL_DIR / "manifest.json").read_text(encoding="utf-8"))
    novels = manifest["novel_poses"]

    if DST_DS.exists():
        shutil.rmtree(DST_DS)
    (DST_DS / "images").mkdir(parents=True)
    (DST_DS / "sparse" / "0").mkdir(parents=True)

    # Hardlink all 1,360 real images (zero disk duplication!)
    linked = 0
    for p in (SRC_DS / "images").rglob("*"):
        if p.is_file():
            rel = p.relative_to(SRC_DS / "images")
            dst = DST_DS / "images" / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            os.link(p, dst)
            linked += 1

    # Copy 80 Difix3D+-restored corridor views under images/zzz_difix/
    difix_sub = DST_DS / "images" / "zzz_difix"
    difix_sub.mkdir(parents=True, exist_ok=True)
    copied = 0
    for rec in novels:
        src_fx = FIXED_DIR / rec["filename"]
        if src_fx.exists():
            shutil.copy2(src_fx, difix_sub / rec["filename"])
            copied += 1
    assert copied == len(novels), f"Missing Difix fixed images: {copied}/{len(novels)}"

    # Copy points3D.bin unchanged
    shutil.copy2(SRC_DS / "sparse" / "0" / "points3D.bin", DST_DS / "sparse" / "0" / "points3D.bin")

    # Append 1 new PINHOLE camera (512x640) to cameras.bin
    cams = []
    with open(SRC_DS / "sparse" / "0" / "cameras.bin", "rb") as f:
        nc = struct.unpack("<Q", f.read(8))[0]
        for _ in range(nc):
            cid, mid, w, h = struct.unpack("<IiQQ", f.read(24))
            np_ = CAM_NPARAMS[mid]
            params = struct.unpack(f"<{np_}d", f.read(8 * np_))
            cams.append((cid, mid, w, h, params))
    difix_cam_id = max(c[0] for c in cams) + 1
    r0 = novels[0]
    cams.append((difix_cam_id, 1, r0["width"], r0["height"], (r0["fx"], r0["fy"], r0["cx"], r0["cy"])))
    with open(DST_DS / "sparse" / "0" / "cameras.bin", "wb") as f:
        f.write(struct.pack("<Q", len(cams)))
        for cid, mid, w, h, params in cams:
            f.write(struct.pack("<IiQQ", cid, mid, w, h))
            f.write(struct.pack(f"<{len(params)}d", *params))

    # Append 80 Difix3D+ images to images.bin
    raw_imgs = []
    with open(SRC_DS / "sparse" / "0" / "images.bin", "rb") as f:
        ni = struct.unpack("<Q", f.read(8))[0]
        for _ in range(ni):
            iid = struct.unpack("<I", f.read(4))[0]
            qvec = struct.unpack("<4d", f.read(32))
            tvec = struct.unpack("<3d", f.read(24))
            cid = struct.unpack("<I", f.read(4))[0]
            nb = bytearray()
            while (c := f.read(1)) != b"\x00":
                nb.extend(c)
            npts = struct.unpack("<Q", f.read(8))[0]
            pts_bytes = f.read(npts * 24)
            raw_imgs.append((iid, qvec, tvec, cid, bytes(nb), npts, pts_bytes))

    next_id = max(r[0] for r in raw_imgs) + 1
    for rec in novels:
        rel_name = f"zzz_difix/{rec['filename']}".encode("utf-8")
        raw_imgs.append((next_id, tuple(rec["qvec"]), tuple(rec["tvec"]), difix_cam_id, rel_name, 0, b""))
        next_id += 1

    with open(DST_DS / "sparse" / "0" / "images.bin", "wb") as f:
        f.write(struct.pack("<Q", len(raw_imgs)))
        for iid, qvec, tvec, cid, name_b, npts, pts_bytes in raw_imgs:
            f.write(struct.pack("<I", iid))
            f.write(struct.pack("<4d", *qvec))
            f.write(struct.pack("<3d", *tvec))
            f.write(struct.pack("<I", cid))
            f.write(name_b + b"\x00")
            f.write(struct.pack("<Q", npts))
            if pts_bytes:
                f.write(pts_bytes)

    print(f"[Dataset] Hardlinked {linked} real images + added {copied} Difix3D+ corridor views = {len(raw_imgs)} total", flush=True)


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a - b) ** 2))
    return 100.0 if mse < 1e-12 else 10.0 * math.log10(1.0 / mse)


def ssim_patch(a: np.ndarray, b: np.ndarray) -> float:
    h, w, _ = a.shape
    h8, w8 = (h // 8) * 8, (w // 8) * 8
    x = a[:h8, :w8].reshape(h8 // 8, 8, w8 // 8, 8, 3).transpose(0, 2, 4, 1, 3).reshape(-1, 64)
    y = b[:h8, :w8].reshape(h8 // 8, 8, w8 // 8, 8, 3).transpose(0, 2, 4, 1, 3).reshape(-1, 64)
    mx, my = x.mean(axis=1), y.mean(axis=1)
    vx, vy = x.var(axis=1), y.var(axis=1)
    cov = ((x - mx[:, None]) * (y - my[:, None])).mean(axis=1)
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return float((((2 * mx * my + c1) * (2 * cov + c2)) / ((mx**2 + my**2 + c1) * (vx + vy + c2))).mean())


def lap_var(img_f: np.ndarray) -> float:
    g = 0.299 * img_f[..., 0] + 0.587 * img_f[..., 1] + 0.114 * img_f[..., 2]
    lap = -4.0 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]
    return float(np.var(lap))


def main():
    t0 = time.time()
    build_distilled_dataset()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Train Brush v0.3.0 on AMD RX 7800 XT (exact same hyperparams as v4_dense1360 for apples-to-apples!)
    print("\n[Train] Training Brush v0.3.0 on AMD RX 7800 XT (48,000 steps @ 1600px, SH3, max=2.0M)...", flush=True)
    t_tr = time.time()
    cmd = [
        str(BRUSH_EXE),
        str(DST_DS),
        "--export-path", str(OUT_DIR),
        "--export-name", "cab_v5_difix3d_{iter}.ply",
        "--total-steps", "48000",
        "--export-every", "48000",
        "--eval-every", "48000",
        "--eval-split-every", "8",
        "--eval-save-to-disk",
        "--max-resolution", "1600",
        "--sh-degree", "3",
        "--max-splats", "2000000",
        "--lpips-loss-weight", "0.0",
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    train_sec = time.time() - t_tr
    if r.returncode != 0:
        print("STDOUT:", r.stdout[-1500:])
        print("STDERR:", r.stderr[-1500:])
        raise RuntimeError(f"Brush failed with exit {r.returncode}")
    print(f"        Trained in {train_sec:.1f}s ({48000/train_sec:.1f} it/s)", flush=True)

    # Independent held-out evaluation on REAL cameras ONLY (exclude zzz_difix_*)
    eval_dir = OUT_DIR / "eval_48000"
    img_by_stem = {p.stem: p for p in (SRC_DS / "images").rglob("*") if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png")}
    psnrs, ssims, sharps = [], [], []
    for ef in sorted(eval_dir.glob("*.png")):
        if ef.stem.startswith("zzz_difix_"):
            continue
        gt_p = img_by_stem.get(ef.stem)
        if not gt_p:
            continue
        rim = Image.open(ef).convert("RGB")
        gim = Image.open(gt_p).convert("RGB").resize(rim.size, Image.Resampling.LANCZOS)
        ra = np.asarray(rim, dtype=np.float32) / 255.0
        ga = np.asarray(gim, dtype=np.float32) / 255.0
        psnrs.append(psnr(ra, ga))
        ssims.append(ssim_patch(ra, ga))
        sharps.append(100.0 * lap_var(ra) / max(lap_var(ga), 1e-8))

    # Wall-preserving surgical filter + SPZ v3 transcode
    raw_ply = OUT_DIR / "cab_v5_difix3d_48000.ply"
    clean_ply = OUT_DIR / "cab_v5_difix3d_clean.ply"
    ply = PlyData.read(str(raw_ply))
    v = ply["vertex"].data
    op = 1.0 / (1.0 + np.exp(-np.clip(v["opacity"].astype(np.float32), -20, 20)))
    sc = np.exp(np.stack([v["scale_0"], v["scale_1"], v["scale_2"]], axis=1).astype(np.float32))
    s_max = sc.max(axis=1)
    xyz = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float32)
    keep = (
        np.isfinite(xyz).all(axis=1)
        & (op >= 0.015)
        & (s_max <= 0.65)
        & (xyz[:, 0] >= -15.5) & (xyz[:, 0] <= 14.5)
        & (xyz[:, 1] >= -1.2) & (xyz[:, 1] <= 14.0)
        & (xyz[:, 2] >= -14.5) & (xyz[:, 2] <= 13.5)
    )
    PlyData([PlyElement.describe(v[keep], "vertex")], text=False).write(str(clean_ply))

    spz_out = WEB_ASSETS / "building_twin_difix3d.spz"
    subprocess.run(
        ["node", str(NODE_TRANSCODER), str(clean_ply), str(spz_out), "3", "13", "0.015"],
        check=True,
    )
    # Remove giant raw PLY to protect C: disk space (keep clean_ply? no, SPZ is final!)
    raw_ply.unlink(missing_ok=True)
    clean_ply.unlink(missing_ok=True)

    scorecard = {
        "model": "CAB 3DGS + NVIDIA Difix3D+ Distilled (v5)",
        "train_views_real": 1360,
        "train_views_difix_novel": 80,
        "train_sec": round(train_sec, 1),
        "heldout_real_views": len(psnrs),
        "mean_psnr_db": round(float(np.mean(psnrs)), 2),
        "median_psnr_db": round(float(np.median(psnrs)), 2),
        "mean_ssim": round(float(np.mean(ssims)), 4),
        "mean_sharpness_pct": round(float(np.mean(sharps)), 1),
        "splats_final": int(keep.sum()),
        "spz_mb": round(spz_out.stat().st_size / 1e6, 2),
        "total_sec": round(time.time() - t0, 1),
    }
    (OUT_DIR / "scorecard.json").write_text(json.dumps(scorecard, indent=2), encoding="utf-8")
    print("\n[Stage 3 DONE] SCORECARD:", json.dumps(scorecard, indent=2), flush=True)


if __name__ == "__main__":
    main()

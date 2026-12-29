"""
Feed-Forward 3D Foundation Model Benchmark: VGGT-1B (CVPR 2025 Best Paper, Oxford VGG + Meta AI)
Runs on 8 consecutive CAB Floor 2 corridor photos with ZERO COLMAP / ZERO poses / ZERO optimization:
  - Predicts camera poses + intrinsics + dense depth maps + dense 3D point clouds in 1 forward pass
  - Measures Sim(3) camera pose error against true COLMAP poses
  - Exports labeled visual report (input corridor | predicted depth | dense 3D point cloud render)
    to artifacts/vggt_cab_corridor_result.png + metrics JSON.
"""
from __future__ import annotations

import json
import struct
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch

ROOT = Path(r"c:\Users\Gigabyte\Downloads\demo")
sys.path.insert(0, str(ROOT / "tools" / "vggt"))
from vggt.models.vggt import VGGT  # noqa: E402
from vggt.utils.load_fn import load_and_preprocess_images  # noqa: E402
from vggt.utils.pose_enc import pose_encoding_to_extri_intri  # noqa: E402

DATA_DIR = ROOT / "data" / "cab_3floor_v3_photometric"
OUT_DIR = ROOT / "outputs" / "vggt_benchmark"
ART_DIR = Path(r"C:\Users\Gigabyte\.gemini\antigravity\brain\43c540a5-aa76-44d0-b77b-3e77188c7c4e")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def qvec2rotmat(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * z * w, 2 * x * z + 2 * y * w],
        [2 * x * y + 2 * z * w, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * x * w],
        [2 * x * z - 2 * y * w, 2 * y * z + 2 * x * w, 1 - 2 * x * x - 2 * y * y],
    ], dtype=np.float64)


def pick_corridor_sequence(n_frames: int = 8):
    # Pick 8 spatially sequential Floor 2 corridor cameras looking along the hallway (cam0)
    cams = []
    with open(DATA_DIR / "sparse/0/images.bin", "rb") as f:
        for _ in range(struct.unpack("<Q", f.read(8))[0]):
            iid = struct.unpack("<I", f.read(4))[0]
            q = struct.unpack("<4d", f.read(32))
            t = struct.unpack("<3d", f.read(24))
            cid = struct.unpack("<I", f.read(4))[0]
            nb = bytearray()
            while (c := f.read(1)) != b"\x00":
                nb.extend(c)
            name = nb.decode("utf-8")
            npts = struct.unpack("<Q", f.read(8))[0]
            f.seek(npts * 24, 1)
            R = qvec2rotmat(q)
            C = -R.T @ np.array(t)
            cams.append((name, C, R))

    # Filter Floor 2 cam0 sequence
    f2_cam0 = [c for c in cams if "cam0" in c[0] and 4.5 <= c[1][1] <= 7.0]
    f2_cam0.sort(key=lambda c: c[0])
    start = len(f2_cam0) // 3
    seq = f2_cam0[start : start + n_frames]
    paths = [str(DATA_DIR / "images" / c[0]) for c in seq]
    gt_C = np.array([c[1] for c in seq], dtype=np.float64)
    return seq, paths, gt_C


def umeyama_align(src: np.ndarray, dst: np.ndarray):
    """Sim(3) alignment of predicted camera centers (src) to ground truth metric centers (dst)."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    cs, cd = src - mu_s, dst - mu_d
    cov = (cd.T @ cs) / len(src)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    var_s = float((cs ** 2).sum() / len(src))
    scale = float(np.trace(np.diag(D) @ S) / max(var_s, 1e-12))
    t = mu_d - scale * (R @ mu_s)
    aligned = (scale * (src @ R.T)) + t
    errs_m = np.linalg.norm(aligned - dst, axis=1)
    return aligned, errs_m, scale


def render_pointcloud_view(pts: np.ndarray, rgb: np.ndarray, w: int = 720, h: int = 480) -> Image.Image:
    """Fast orthographic/perspective 3D software scatter of VGGT dense 3D point cloud."""
    # Center & orient looking slightly down along corridor
    c = np.median(pts, axis=0)
    p = pts - c
    # Rotate 28 deg pitch down + 25 deg yaw for clear 3/4 architectural view
    ya, pa = np.radians(25.0), np.radians(-28.0)
    Ry = np.array([[np.cos(ya), 0, np.sin(ya)], [0, 1, 0], [-np.sin(ya), 0, np.cos(ya)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(pa), -np.sin(pa)], [0, np.sin(pa), np.cos(pa)]])
    pr = p @ Ry.T @ Rx.T
    # Shift camera back along +Z
    span = float(np.percentile(np.linalg.norm(pr, axis=1), 92)) + 1e-4
    z = pr[:, 2] + span * 2.2
    ok = z > 0.1
    pr, col, z = pr[ok], rgb[ok], z[ok]
    f = min(w, h) * 1.15
    u = (f * pr[:, 0] / z + w * 0.5).astype(np.int32)
    v = (f * pr[:, 1] / z + h * 0.5).astype(np.int32)
    in_b = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    u, v, z, col = u[in_b], v[in_b], z[in_b], col[in_b]
    order = np.argsort(-z)  # painter's algorithm far->near
    canvas = np.full((h, w, 3), 16, dtype=np.uint8)
    for du in (0, 1):
        for dv in (0, 1):
            uu = np.clip(u[order] + du, 0, w - 1)
            vv = np.clip(v[order] + dv, 0, h - 1)
            canvas[vv, uu] = col[order]
    return Image.fromarray(canvas)


def main():
    t0 = time.time()
    seq, img_paths, gt_C = pick_corridor_sequence(n_frames=8)
    print(f"[VGGT] Selected {len(img_paths)} consecutive CAB Floor 2 corridor photos (ZERO COLMAP input)", flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[VGGT] Loading facebook/VGGT-1B on {device}...", flush=True)
    model = VGGT.from_pretrained("facebook/VGGT-1B").to(device).eval()
    t_load = time.time() - t0
    print(f"       Loaded in {t_load:.1f}s", flush=True)

    images = load_and_preprocess_images(img_paths).to(device)
    t_inf0 = time.time()
    with torch.no_grad():
        preds = model(images)
    t_inf = time.time() - t_inf0

    extri, intri = pose_encoding_to_extri_intri(preds["pose_enc"], images.shape[-2:])
    extri_np = extri[0].cpu().numpy()  # (S, 3, 4) world->cam
    pred_C = np.array([-e[:, :3].T @ e[:, 3] for e in extri_np], dtype=np.float64)
    _, pose_errs_m, sim3_scale = umeyama_align(pred_C, gt_C)

    # Extract confident 3D point map + RGB colors
    pts_map = preds["world_points"][0].cpu().numpy()       # (S, H, W, 3)
    conf_map = preds["world_points_conf"][0].cpu().numpy() # (S, H, W)
    depth_map = preds["depth"][0].cpu().numpy()[..., 0]    # (S, H, W)
    img_rgb = (images.permute(0, 2, 3, 1).cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)

    thresh = float(np.percentile(conf_map, 45))
    mask = conf_map >= thresh
    pts_flat = pts_map[mask]
    rgb_flat = img_rgb[mask]
    if len(pts_flat) > 350_000:
        idx = np.linspace(0, len(pts_flat) - 1, 350_000, dtype=int)
        pts_flat, rgb_flat = pts_flat[idx], rgb_flat[idx]

    # Build visual report: [Input Frame 0 | Predicted Depth | VGGT 3D Dense Point Cloud]
    im0 = Image.fromarray(img_rgb[0]).resize((360, 480), Image.Resampling.LANCZOS)
    d0 = depth_map[0]
    d_norm = (d0 - np.percentile(d0, 2)) / max(np.percentile(d0, 98) - np.percentile(d0, 2), 1e-5)
    d_vis = (np.clip(1.0 - d_norm, 0, 1) * 255).astype(np.uint8)
    d_rgb = np.stack([d_vis, (d_vis * 0.75).astype(np.uint8), (255 - d_vis // 2).astype(np.uint8)], axis=-1)
    im_depth = Image.fromarray(d_rgb).resize((360, 480), Image.Resampling.LANCZOS)
    im_pc = render_pointcloud_view(pts_flat, rgb_flat, 720, 480)

    hdr = 36
    panel = Image.new("RGB", (360 + 360 + 720 + 12, 480 + hdr), (14, 17, 23))
    draw = ImageDraw.Draw(panel)
    panel.paste(im0, (0, hdr))
    panel.paste(im_depth, (366, hdr))
    panel.paste(im_pc, (732, hdr))
    draw.text((10, 10), "Raw CAB Floor 2 Input (1 of 8, No COLMAP)", fill=(190, 220, 255))
    draw.text((376, 10), "VGGT-1B Predicted Depth (1 Forward Pass)", fill=(255, 200, 130))
    draw.text((742, 10), f"VGGT-1B Dense 3D Point Cloud ({len(pts_flat):,} pts) | Pose Med Err {np.median(pose_errs_m)*100:.1f} cm", fill=(110, 245, 175))
    out_img = ART_DIR / "vggt_cab_corridor_result.png"
    panel.save(out_img)

    res = {
        "model": "facebook/VGGT-1B (CVPR 2025 Best Paper)",
        "device": device,
        "num_frames": len(img_paths),
        "load_sec": round(t_load, 1),
        "infer_sec": round(t_inf, 1),
        "points_confident": int(len(pts_flat)),
        "sim3_pose_err_median_cm": round(float(np.median(pose_errs_m) * 100.0), 2),
        "sim3_pose_err_mean_cm": round(float(np.mean(pose_errs_m) * 100.0), 2),
        "panel": str(out_img),
    }
    (OUT_DIR / "vggt_benchmark.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("\n[VGGT DONE]", json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()

"""
Real NVIDIA Difix3D+ (CVPR 2025 Oral, nvidia/difix_ref) benchmark on our 3-floor CAB 3DGS renders.
Pairs held-out 3DGS renders from v4_dense1360/eval_48000 with their nearest real training NavVis photo
as ref_image, runs 1-step diffusion restoration (timesteps=[199]), measures PSNR / SSIM / Laplacian
Sharpness vs real Ground Truth, and exports a side-by-side visual comparison (3DGS | Difix3D+ | Real GT).
"""
from __future__ import annotations

import json
import math
import struct
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch

ROOT = Path(r"c:\Users\Gigabyte\Downloads\demo")
sys.path.insert(0, str(ROOT / "tools" / "Difix3D" / "src"))
from pipeline_difix import DifixPipeline  # noqa: E402

DATA_DIR = ROOT / "data" / "cab_3floor_v4_dense1360"
EVAL_DIR = ROOT / "outputs" / "qa_loop" / "v4_dense1360" / "eval_48000"
OUT_DIR = ROOT / "outputs" / "difix3d_benchmark"
ART_DIR = Path(r"C:\Users\Gigabyte\.gemini\antigravity\brain\43c540a5-aa76-44d0-b77b-3e77188c7c4e")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def qvec2rotmat(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * z * w, 2 * x * z + 2 * y * w],
        [2 * x * y + 2 * z * w, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * x * w],
        [2 * x * z - 2 * y * w, 2 * y * z + 2 * x * w, 1 - 2 * x * x - 2 * y * y],
    ], dtype=np.float64)


def read_colmap_images(path: Path):
    poses = {}
    with open(path, "rb") as f:
        num = struct.unpack("<Q", f.read(8))[0]
        for _ in range(num):
            img_id = struct.unpack("<I", f.read(4))[0]
            qvec = struct.unpack("<4d", f.read(32))
            tvec = struct.unpack("<3d", f.read(24))
            cam_id = struct.unpack("<I", f.read(4))[0]
            name_b = bytearray()
            while True:
                c = f.read(1)
                if c == b"\x00":
                    break
                name_b.extend(c)
            name = name_b.decode("utf-8")
            npts = struct.unpack("<Q", f.read(8))[0]
            f.seek(npts * 24, 1)
            R = qvec2rotmat(qvec)
            t = np.array(tvec, dtype=np.float64)
            C = -R.T @ t
            fwd = R[2, :]  # camera look direction in world
            poses[name] = (C, fwd)
    return poses


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a - b) ** 2))
    return 100.0 if mse < 1e-12 else 10.0 * math.log10(1.0 / mse)


def ssim_simple(a: np.ndarray, b: np.ndarray) -> float:
    # Fast global+patch SSIM (8x8 non-overlapping blocks)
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
    gray = 0.299 * img_f[..., 0] + 0.587 * img_f[..., 1] + 0.114 * img_f[..., 2]
    lap = (
        -4.0 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1] + gray[2:, 1:-1]
        + gray[1:-1, :-2] + gray[1:-1, 2:]
    )
    return float(np.var(lap))


def build_image_index(img_root: Path) -> dict[str, Path]:
    idx: dict[str, Path] = {}
    for p in img_root.rglob("*"):
        if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png"):
            idx[p.stem] = p
    return idx


def main():
    t0 = time.time()
    poses = read_colmap_images(DATA_DIR / "sparse" / "0" / "images.bin")
    pose_by_stem = {Path(k).stem: (k, v[0], v[1]) for k, v in poses.items()}
    img_by_stem = build_image_index(DATA_DIR / "images")
    eval_files = sorted(EVAL_DIR.glob("*.png"))
    eval_stems = {p.stem for p in eval_files}

    # Build lookup of training cameras only (strictly exclude eval views!)
    train_items = []
    for stem, (name, C, fwd) in pose_by_stem.items():
        if stem not in eval_stems and stem in img_by_stem:
            train_items.append((name, C, fwd, img_by_stem[stem]))

    # Pick 3 representative hazy / challenging held-out views (low-to-mid PSNR where 3DGS is visibly soft!)
    scored = []
    for ef in eval_files:
        gt_p = img_by_stem.get(ef.stem)
        if not gt_p or ef.stem not in pose_by_stem:
            continue
        r_im = Image.open(ef).convert("RGB")
        g_im = Image.open(gt_p).convert("RGB").resize(r_im.size, Image.Resampling.LANCZOS)
        ra = np.asarray(r_im, dtype=np.float32) / 255.0
        ga = np.asarray(g_im, dtype=np.float32) / 255.0
        p_val = psnr(ra, ga)
        if 14.0 <= p_val <= 22.5:  # visibly soft/hazy corridor views (not black/outlier)
            scored.append((p_val, ef, gt_p))
    scored.sort(key=lambda x: x[0])
    assert len(scored) >= 3, f"Expected >=3 eval candidates, got {len(scored)} (eval_files={len(eval_files)}, img_by_stem={len(img_by_stem)})"
    # Pick 3 spread across the hazy range (hard, medium, near-median)
    picks = [scored[len(scored) // 5], scored[len(scored) // 2], scored[(4 * len(scored)) // 5]]
    print(f"Selected 3 hazy CAB held-out views from {len(scored)} candidates:", flush=True)
    for pv, ef, gt_p in picks:
        print(f"  - {ef.name} (raw 3DGS PSNR={pv:.2f} dB)", flush=True)

    # Load NVIDIA Difix3D+ (nvidia/difix_ref)
    print("\nLoading nvidia/difix_ref (CVPR 2025 Oral single-step diffusion)...", flush=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    pipe = DifixPipeline.from_pretrained("nvidia/difix_ref", trust_remote_code=True, torch_dtype=dtype)
    pipe.set_progress_bar_config(disable=True)
    pipe.to(device)
    print(f"Loaded on {device} ({dtype}) in {time.time() - t0:.1f}s", flush=True)

    results = []
    panels = []

    for idx, (raw_psnr, ef, gt_p) in enumerate(picks):
        _, C_q, fwd_q = pose_by_stem[ef.stem]
        # Find nearest real training photo by position + view direction
        best_score, best_ref = 1e9, None
        for tname, C_t, fwd_t, tp in train_items:
            dist = float(np.linalg.norm(C_q - C_t))
            ang = float(1.0 - np.clip(np.dot(fwd_q, fwd_t), -1.0, 1.0))
            sc = dist + 3.0 * ang
            if sc < best_score:
                best_score, best_ref = sc, (tname, dist, ang, tp)

        # Resize to SD-friendly multiple of 8 (576x864 or 864x576 preserving aspect ratio)
        r_im = Image.open(ef).convert("RGB")
        w, h = r_im.size
        scale = 768.0 / max(w, h)
        tw = max(256, int(round(w * scale / 8) * 8))
        th = max(256, int(round(h * scale / 8) * 8))

        in_im = r_im.resize((tw, th), Image.Resampling.LANCZOS)
        gt_im = Image.open(gt_p).convert("RGB").resize((tw, th), Image.Resampling.LANCZOS)
        ref_im = Image.open(best_ref[3]).convert("RGB").resize((tw, th), Image.Resampling.LANCZOS)

        t1 = time.time()
        with torch.no_grad():
            fixed_im = pipe(
                prompt="remove degradation",
                image=in_im,
                ref_image=ref_im,
                num_inference_steps=1,
                timesteps=[199],
                guidance_scale=0.0,
                height=th,
                width=tw,
            ).images[0]
        dt = time.time() - t1

        a_in = np.asarray(in_im, dtype=np.float32) / 255.0
        a_fx = np.asarray(fixed_im, dtype=np.float32) / 255.0
        a_gt = np.asarray(gt_im, dtype=np.float32) / 255.0

        p_in, p_fx = psnr(a_in, a_gt), psnr(a_fx, a_gt)
        s_in, s_fx = ssim_simple(a_in, a_gt), ssim_simple(a_fx, a_gt)
        lv_gt = max(lap_var(a_gt), 1e-8)
        sh_in, sh_fx = 100.0 * lap_var(a_in) / lv_gt, 100.0 * lap_var(a_fx) / lv_gt

        rec = {
            "view": ef.name,
            "size": [tw, th],
            "ref_view": best_ref[0],
            "ref_dist_m": round(best_ref[1], 3),
            "infer_sec": round(dt, 2),
            "psnr_3dgs": round(p_in, 2),
            "psnr_difix": round(p_fx, 2),
            "psnr_delta": round(p_fx - p_in, 2),
            "ssim_3dgs": round(s_in, 4),
            "ssim_difix": round(s_fx, 4),
            "sharpness_pct_3dgs": round(sh_in, 1),
            "sharpness_pct_difix": round(sh_fx, 1),
        }
        results.append(rec)
        print(
            f"[{idx+1}/3] {ef.name} ({tw}x{th}) | {dt:.1f}s | "
            f"PSNR {p_in:.2f} -> {p_fx:.2f} ({p_fx-p_in:+.2f} dB) | "
            f"SSIM {s_in:.3f} -> {s_fx:.3f} | "
            f"Sharp {sh_in:.1f}% -> {sh_fx:.1f}%",
            flush=True,
        )

        # Build labeled 3-column comparison strip: [3DGS Raw | Difix3D+ Restored | Real GT Photo]
        hdr = 34
        strip = Image.new("RGB", (tw * 3 + 12, th + hdr), (16, 18, 24))
        draw = ImageDraw.Draw(strip)
        strip.paste(in_im, (0, hdr))
        strip.paste(fixed_im, (tw + 6, hdr))
        strip.paste(gt_im, (tw * 2 + 12, hdr))
        draw.text((8, 9), f"CAB 3DGS Raw | PSNR {p_in:.2f} dB | Sharp {sh_in:.0f}%", fill=(255, 190, 120))
        draw.text((tw + 14, 9), f"NVIDIA Difix3D+ (1-step) | PSNR {p_fx:.2f} dB ({p_fx-p_in:+.2f}) | Sharp {sh_fx:.0f}%", fill=(110, 245, 175))
        draw.text((tw * 2 + 20, 9), f"Real Camera GT ({ef.stem})", fill=(180, 215, 255))
        out_p = ART_DIR / f"difix3d_cab_cmp_{idx+1}.png"
        strip.save(out_p)
        fixed_im.save(OUT_DIR / f"fixed_{idx+1}_{ef.name}")
        panels.append(str(out_p))

    summary = {
        "device": device,
        "mean_psnr_3dgs": round(float(np.mean([r["psnr_3dgs"] for r in results])), 2),
        "mean_psnr_difix": round(float(np.mean([r["psnr_difix"] for r in results])), 2),
        "mean_ssim_3dgs": round(float(np.mean([r["ssim_3dgs"] for r in results])), 4),
        "mean_ssim_difix": round(float(np.mean([r["ssim_difix"] for r in results])), 4),
        "mean_sharp_3dgs": round(float(np.mean([r["sharpness_pct_3dgs"] for r in results])), 1),
        "mean_sharp_difix": round(float(np.mean([r["sharpness_pct_difix"] for r in results])), 1),
        "views": results,
        "panels": panels,
    }
    (OUT_DIR / "difix3d_benchmark.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nSUMMARY:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

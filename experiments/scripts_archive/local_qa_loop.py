"""
Closed-Loop Local 3DGS Quality Assurance Runner + Independent Judge (AMD RX 7800 XT)

Plan -> Build -> Independent Deterministic Judge:
  1. Trains Brush locally at native 1920px with clean paper-calibrated hyperparameters.
  2. Independently measures held-out 30-view PSNR, SSIM, Sharpness Ratio vs BOTH
     equalized GT and raw original GT (anti-Goodhart reconciliation).
  3. Measures & surgically prunes 1D needle streaks (s_max/s_mid) & transparent fog
     while preserving flat 2D wall surfels.
  4. Transcodes high-precision SPZ v3 (fractionalBits=13), mounts into live viewer,
     and captures 3 fixed Chrome WebGL2 QA screenshots with 0-error check.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
from plyfile import PlyData, PlyElement
from scipy.ndimage import uniform_filter

ROOT = Path(r"c:\Users\Gigabyte\Downloads\demo")
sys.path.insert(0, str(ROOT))
from scripts.colmap_io import read_images_binary

BRUSH_EXE = ROOT / "tools" / "brush" / "brush_app.exe"
RAW_DS = ROOT / "data" / "cab_3floor_colmap"
WEB_ASSETS = ROOT / "digital-twin-web" / "public" / "assets"
ART_DIR = Path(r"C:\Users\Gigabyte\.gemini\antigravity\brain\43c540a5-aa76-44d0-b77b-3e77188c7c4e")

V2_BASELINE = {
    "psnr_raw_db": 17.53,
    "ssim_raw": 0.7402,
    "sharpness_pct": 16.9,
    "needle_1d_pct": 38.6,
    "giant_blob_pct": 5.72,
    "fog_pct": 57.8,
}


def ssim_np(a: np.ndarray, b: np.ndarray) -> float:
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    mu_a = uniform_filter(a, size=(11, 11, 1))
    mu_b = uniform_filter(b, size=(11, 11, 1))
    sa = uniform_filter(a * a, size=(11, 11, 1)) - mu_a * mu_a
    sb = uniform_filter(b * b, size=(11, 11, 1)) - mu_b * mu_b
    sab = uniform_filter(a * b, size=(11, 11, 1)) - mu_a * mu_b
    return float(np.mean(((2 * mu_a * mu_b + C1) * (2 * sab + C2)) / ((mu_a ** 2 + mu_b ** 2 + C1) * (sa + sb + C2) + 1e-8)))


def lap_var(rgb: np.ndarray) -> float:
    g = rgb.mean(axis=2) * 255.0
    return float(np.var(g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:] - 4.0 * g[1:-1, 1:-1]))


def eval_renders(eval_dir: Path, ds_dir: Path) -> dict:
    imgs = read_images_binary(ds_dir / "sparse/0/images.bin")
    by_stem = {Path(im.name).stem: im for im in imgs.values()}
    psnrs, ssims, laps_rn, laps_gt = [], [], [], []
    for p in sorted(eval_dir.glob("*.png")):
        im = by_stem.get(p.stem)
        if im is None:
            continue
        gt_p = ds_dir / "images" / im.name
        if not gt_p.is_file():
            continue
        rn = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0
        gt = np.asarray(
            Image.open(gt_p).convert("RGB").resize((rn.shape[1], rn.shape[0]), Image.Resampling.BILINEAR),
            dtype=np.float32,
        ) / 255.0
        mse = float(np.mean((rn - gt) ** 2))
        psnrs.append(-10.0 * math.log10(max(mse, 1e-10)))
        ssims.append(ssim_np(rn, gt))
        laps_rn.append(lap_var(rn))
        laps_gt.append(lap_var(gt))
    return {
        "n_views": len(psnrs),
        "psnr_mean": round(float(np.mean(psnrs)), 2),
        "psnr_med": round(float(np.median(psnrs)), 2),
        "psnr_min": round(float(np.min(psnrs)), 2),
        "psnr_max": round(float(np.max(psnrs)), 2),
        "ssim_mean": round(float(np.mean(ssims)), 4),
        "sharpness_pct": round(float(np.mean(laps_rn) / max(np.mean(laps_gt), 1e-6) * 100.0), 1),
    }


def geometry_stats(v) -> dict:
    op = 1.0 / (1.0 + np.exp(-np.clip(v["opacity"].astype(np.float64), -20, 20)))
    sc = np.sort(np.exp(np.column_stack([v["scale_0"], v["scale_1"], v["scale_2"]]).astype(np.float64)), axis=1)
    s_mid, s_max = sc[:, 1], sc[:, 2]
    elong_1d = s_max / np.maximum(s_mid, 1e-6)
    return {
        "count": int(len(v)),
        "op_med": round(float(np.median(op)), 3),
        "smax_p95_cm": round(float(np.percentile(s_max, 95) * 100.0), 1),
        "needle_1d_pct": round(float((elong_1d > 6.0).mean() * 100.0), 1),
        "giant_blob_pct": round(float((s_max > 0.25).mean() * 100.0), 2),
        "fog_pct": round(float((op < 0.05).mean() * 100.0), 1),
    }


def surgical_prune(raw_ply: Path, clean_ply: Path, ds_dir: Path, min_op: float, max_smax: float, max_1d_elong: float) -> tuple[dict, dict]:
    ply = PlyData.read(str(raw_ply))
    v = ply["vertex"].data
    before = geometry_stats(v)

    imgs = read_images_binary(ds_dir / "sparse/0/images.bin")
    cam_centers = np.array([im.center for im in imgs.values()], dtype=np.float64)
    bmin = cam_centers.min(axis=0) - np.array([5.0, 2.0, 5.0])
    bmax = cam_centers.max(axis=0) + np.array([5.0, 3.5, 5.0])

    xyz = np.column_stack([v["x"], v["y"], v["z"]]).astype(np.float64)
    op = 1.0 / (1.0 + np.exp(-np.clip(v["opacity"].astype(np.float64), -20, 20)))
    sc = np.sort(np.exp(np.column_stack([v["scale_0"], v["scale_1"], v["scale_2"]]).astype(np.float64)), axis=1)
    s_mid, s_max = sc[:, 1], sc[:, 2]
    elong_1d = s_max / np.maximum(s_mid, 1e-6)

    # Preserve flat 2D wall surfels; surgically remove 1D needles, giant clouds, & transparent floating fog!
    is_needle = (elong_1d > max_1d_elong) & (s_max > 0.08)
    is_fog = op < min_op
    is_giant = s_max > max_smax
    is_oob = ~np.all((xyz >= bmin) & (xyz <= bmax), axis=1)
    is_nan = ~np.all(np.isfinite(xyz), axis=1)

    keep = ~(is_needle | is_fog | is_giant | is_oob | is_nan)
    v_clean = v[keep]
    PlyData([PlyElement.describe(v_clean, "vertex")], text=False).write(str(clean_ply))
    after = geometry_stats(v_clean)
    return before, after


def transcode_spz(clean_ply: Path, out_spz: Path, max_sh: int, op_thresh: float):
    mjs = ROOT / "digital-twin-web" / "_qa_transcode.mjs"
    mjs.write_text(
        f"import fs from 'node:fs';\n"
        f"import {{ transcodeSpz }} from '@sparkjsdev/spark';\n"
        f"const b = fs.readFileSync({json.dumps(str(clean_ply))});\n"
        f"const {{ fileBytes }} = await transcodeSpz({{\n"
        f"  inputs: [{{ fileBytes: new Uint8Array(b.buffer, b.byteOffset, b.byteLength), pathOrUrl: 'm.ply' }}],\n"
        f"  maxSh: {max_sh}, fractionalBits: 13, opacityThreshold: {op_thresh}, version: 3,\n"
        f"}});\n"
        f"fs.writeFileSync({json.dumps(str(out_spz))}, Buffer.from(fileBytes));\n"
        f"console.log('SPZ v3:', (fileBytes.length/1e6).toFixed(2), 'MB');\n",
        encoding="utf-8",
    )
    r = subprocess.run(["node", str(mjs)], cwd=str(ROOT / "digital-twin-web"), capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"SPZ transcode failed: {r.stderr}")
    print(" ", r.stdout.strip())


def capture_qa_views(tag: str) -> list[str]:
    from playwright.sync_api import sync_playwright

    errs, page_errs, saved = [], [], []
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=True, args=["--enable-webgl", "--ignore-gpu-blocklist"])
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        page.on("console", lambda m: errs.append(m.text) if m.type == "error" else None)
        page.on("pageerror", lambda e: page_errs.append(str(e)))

        page.goto("http://localhost:5173/", wait_until="domcontentloaded")
        page.wait_for_function("() => document.getElementById('loading-overlay').classList.contains('fade-out')", timeout=60000)
        page.wait_for_timeout(1400)

        # Shot 1: Reality View 2F Red-Door Left Turn (exact benchmark shot!)
        p1 = ART_DIR / f"qa_{tag}_01_turn.png"
        page.screenshot(path=str(p1))
        saved.append(str(p1))

        # Shot 2: Advance into 2F Long Window Corridor
        page.click("#btn-speed")
        page.wait_for_timeout(2400)
        p2 = ART_DIR / f"qa_{tag}_02_corridor.png"
        page.screenshot(path=str(p2))
        saved.append(str(p2))

        # Shot 3: Free 3D Floor 1 Grand Staircase Atrium (pure unobstructed map sharpness check!)
        page.click('button[data-floor="floor_1"]')
        page.wait_for_timeout(1400)
        p3 = ART_DIR / f"qa_{tag}_03_atrium_1f.png"
        page.screenshot(path=str(p3))
        saved.append(str(p3))

        browser.close()

    if errs or page_errs:
        raise RuntimeError(f"Playwright runtime errors: {errs + page_errs}")
    return saved


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--dataset", default=str(ROOT / "data" / "cab_3floor_v3_photometric"))
    ap.add_argument("--steps", type=int, default=42000)
    ap.add_argument("--max-res", type=int, default=1920)
    ap.add_argument("--sh-degree", type=int, default=2)
    ap.add_argument("--max-splats", type=int, default=2400000)
    ap.add_argument("--refine-every", type=int, default=400)
    ap.add_argument("--growth-stop", type=int, default=28000)
    ap.add_argument("--growth-thresh", type=float, default=0.000038)
    ap.add_argument("--growth-frac", type=float, default=0.10)
    ap.add_argument("--ssim-weight", type=float, default=0.25)
    ap.add_argument("--scale-loss", type=float, default=3e-8)
    ap.add_argument("--opac-loss", type=float, default=3e-9)
    ap.add_argument("--noise", type=float, default=20.0)
    ap.add_argument("--min-op", type=float, default=0.045)
    ap.add_argument("--max-smax", type=float, default=0.28)
    ap.add_argument("--max-1d-elong", type=float, default=7.5)
    ap.add_argument("--skip-train", action="store_true")
    args = ap.parse_args()

    ds_dir = Path(args.dataset)
    out_dir = ROOT / "outputs" / "qa_loop" / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_ply = out_dir / f"cab_{args.tag}_{args.steps}.ply"
    eval_dir = out_dir / f"eval_{args.steps}"

    train_sec = 0.0
    if not args.skip_train:
        cmd = [
            str(BRUSH_EXE), str(ds_dir),
            "--total-steps", str(args.steps),
            "--max-resolution", str(args.max_res),
            "--sh-degree", str(args.sh_degree),
            "--max-splats", str(args.max_splats),
            "--refine-every", str(args.refine_every),
            "--growth-stop-iter", str(args.growth_stop),
            "--growth-grad-threshold", str(args.growth_thresh),
            "--growth-select-fraction", str(args.growth_frac),
            "--ssim-weight", str(args.ssim_weight),
            "--scale-loss-weight", str(args.scale_loss),
            "--opac-loss-weight", str(args.opac_loss),
            "--mean-noise-weight", str(args.noise),
            "--lr-mean", "2e-5",
            "--lr-mean-end", "5e-7",
            "--lr-scale-end", "3e-3",
            "--eval-split-every", "20",
            "--eval-every", str(args.steps),
            "--eval-save-to-disk",
            "--export-every", str(args.steps),
            "--export-path", str(out_dir),
            "--export-name", f"cab_{args.tag}_{{iter}}.ply",
            "--seed", "42",
        ]
        print(f"[Train] Running Brush ({args.tag}: {args.steps:,} steps @ {args.max_res}px, SH{args.sh_degree}, max={args.max_splats:,})...")
        t0 = time.time()
        r = subprocess.run(cmd, capture_output=True, text=True)
        train_sec = time.time() - t0
        if r.returncode != 0:
            print("STDERR:", (r.stderr or r.stdout)[-1200:])
            raise RuntimeError(f"Brush exited with {r.returncode}")
        print(f"[Train] Finished in {train_sec:.1f}s ({args.steps/max(train_sec,1):.1f} it/s)")

    assert raw_ply.is_file(), f"Expected exported PLY not found: {raw_ply}"

    # Independent Deterministic Judge (reconcile vs BOTH equalized GT and raw original GT!)
    eval_eq = eval_renders(eval_dir, ds_dir)
    eval_raw = eval_renders(eval_dir, RAW_DS)

    clean_ply = out_dir / f"cab_{args.tag}_clean.ply"
    geo_before, geo_after = surgical_prune(raw_ply, clean_ply, ds_dir, args.min_op, args.max_smax, args.max_1d_elong)

    out_spz = out_dir / f"cab_{args.tag}.spz"
    transcode_spz(clean_ply, out_spz, max_sh=args.sh_degree, op_thresh=args.min_op)
    spz_mb = round(out_spz.stat().st_size / 1e6, 2)

    # Backup original v2 baseline once, then mount candidate live for Playwright visual QA!
    v2_bak = WEB_ASSETS / "building_twin_v2_baseline.spz"
    live_spz = WEB_ASSETS / "building_twin_v2.spz"
    if not v2_bak.exists() and live_spz.exists():
        shutil.copy2(live_spz, v2_bak)
    shutil.copy2(out_spz, live_spz)

    shots = capture_qa_views(args.tag)

    scorecard = {
        "tag": args.tag,
        "train_sec": round(train_sec, 1),
        "spz_mb": spz_mb,
        "eval_vs_equalized_gt": eval_eq,
        "eval_vs_raw_gt": eval_raw,
        "geometry_before_prune": geo_before,
        "geometry_after_prune": geo_after,
        "delta_vs_v2_baseline": {
            "psnr_eq_db": round(eval_eq["psnr_mean"] - V2_BASELINE["psnr_raw_db"], 2),
            "psnr_raw_db": round(eval_raw["psnr_mean"] - V2_BASELINE["psnr_raw_db"], 2),
            "ssim_eq": round(eval_eq["ssim_mean"] - V2_BASELINE["ssim_raw"], 4),
            "sharpness_pct": round(eval_eq["sharpness_pct"] - V2_BASELINE["sharpness_pct"], 1),
            "needle_1d_pct": round(geo_after["needle_1d_pct"] - V2_BASELINE["needle_1d_pct"], 1),
            "fog_pct": round(geo_after["fog_pct"] - V2_BASELINE["fog_pct"], 1),
        },
        "screenshots": shots,
    }
    (out_dir / "scorecard.json").write_text(json.dumps(scorecard, indent=2), encoding="utf-8")

    print("\n" + "=" * 78)
    print(f"  QA JUDGE SCORECARD [{args.tag}] ({train_sec:.0f}s | SPZ {spz_mb} MB | {geo_after['count']:,} splats)")
    print(f"  Eval (Eq GT) : PSNR {eval_eq['psnr_mean']:.2f} dB (med {eval_eq['psnr_med']:.2f}) | SSIM {eval_eq['ssim_mean']:.4f} | Sharp {eval_eq['sharpness_pct']:.1f}%")
    print(f"  Eval (Raw GT): PSNR {eval_raw['psnr_mean']:.2f} dB (med {eval_raw['psnr_med']:.2f}) | SSIM {eval_raw['ssim_mean']:.4f} | Sharp {eval_raw['sharpness_pct']:.1f}%")
    print(f"  Geometry     : 1D Needles {geo_before['needle_1d_pct']}% -> {geo_after['needle_1d_pct']}% (v2: 38.6%) | Fog {geo_before['fog_pct']}% -> {geo_after['fog_pct']}% (v2: 57.8%) | OpMed {geo_after['op_med']}")
    print("=" * 78)


if __name__ == "__main__":
    main()

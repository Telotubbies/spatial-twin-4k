"""
End-to-End 1-Command 2D Smartphone Photos / Video -> Architectural CAD (.glb + .dxf) Pipeline!

Usage:
  # From a folder of 2D smartphone photos OR a walkthrough .mp4 video:
  python scripts/phone_2d_to_cad.py --input path/to/photos_or_video.mp4 --name my_house

  # Re-compile locally from existing VGGT + SpatialLM outputs at 0.00 CU:
  python scripts/phone_2d_to_cad.py --skip-colab --name cad_2d_house

Pipeline (100% Free Open-Source, Protected by 150 CU Safety Guard & Guaranteed GPU Stop):
  1. Extract 24 clean upright landscape 2D frames (EXIF-corrected, 640px)
  2. Shot A (Colab T4): facebook/VGGT-1B -> globally aligned metric poses + depth (vggt_bundle.npz)
  3. Local (0.00 CU): UniformTSDF + Manhattan Cell-Complex CAD + M6 Hybrid CAD + 3D Furniture
  4. Shot B (Colab T4): manycore-research/SpatialLM1.1-Qwen-0.5B (Zero-Compile Pure-PyTorch CUDA) -> CAD script
  5. Local (0.00 CU): Compile SpatialLM CAD (.glb + .dxf) & publish ready-to-view web assets!
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "outputs" / "cad_benchmark_t4"
RES = BENCH / "extracted"
WEB_BUILDINGS = ROOT / "digital-twin-web" / "public" / "assets" / "buildings"


def extract_24_frames(src: Path, out_zip: Path, n_frames: int = 24) -> int:
    BENCH.mkdir(parents=True, exist_ok=True)
    tmp_dir = BENCH / "_tmp_frames"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True)

    saved: list[Path] = []
    if src.is_file() and src.suffix.lower() in {".mp4", ".mov", ".avi", ".mkv"}:
        cap = cv2.VideoCapture(str(src))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        assert total >= 4, f"Video has too few frames ({total}): {src}"
        idxs = np.linspace(0, total - 1, min(n_frames, total)).round().astype(int)
        for k, fi in enumerate(idxs):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
            ok, bgr = cap.read()
            if not ok:
                continue
            h, w = bgr.shape[:2]
            nh = int(round(h * (640 / w)))
            bgr = cv2.resize(bgr, (640, nh), interpolation=cv2.INTER_AREA)
            p = tmp_dir / f"frame_{k:03d}.jpg"
            cv2.imwrite(str(p), bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
            saved.append(p)
        cap.release()
    elif src.is_dir():
        imgs = sorted([p for p in src.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}])
        upright = []
        for p in imgs:
            im = ImageOps.exif_transpose(Image.open(p))
            if im.width >= im.height:
                upright.append(p)
        pool = upright if len(upright) >= 4 else imgs
        assert len(pool) >= 4, f"Need at least 4 images in {src}"
        idxs = np.linspace(0, len(pool) - 1, min(n_frames, len(pool))).round().astype(int)
        for k, idx in enumerate(idxs):
            im = ImageOps.exif_transpose(Image.open(pool[idx])).convert("RGB")
            nh = int(round(im.height * (640 / im.width)))
            im = im.resize((640, nh), Image.LANCZOS)
            p = tmp_dir / f"frame_{k:03d}.jpg"
            im.save(p, "JPEG", quality=92)
            saved.append(p)
    else:
        raise ValueError(f"Input must be an image directory or video file: {src}")

    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in saved:
            zf.write(p, f"frames/{p.name}")
    shutil.rmtree(tmp_dir)
    print(f"[1/5] Packaged {len(saved)} raw 2D frames -> {out_zip} ({out_zip.stat().st_size/1e6:.2f} MB)")
    return len(saved)


def run_wsl_bash(rel_script: str) -> None:
    wsl_p = f"/mnt/c/Users/Gigabyte/Downloads/demo/{rel_script}"
    cmd = ["wsl", "-d", "Ubuntu-24.04", "--", "bash", "-c", f"sed -i 's/\\r$//' {wsl_p} && bash {wsl_p}"]
    subprocess.run(cmd, check=True)


def publish_cad_to_web(site_id: str) -> None:
    dst = WEB_BUILDINGS / site_id
    dst.mkdir(parents=True, exist_ok=True)
    # Publish BOTH SpatialLM AI CAD and Hybrid CAD + 3D Furniture + AutoCAD DXF!
    for fname in [
        "m3_spatiallm_cad.glb",
        "m3_spatiallm_cad.dxf",
        "m3_spatiallm_layout.txt",
        "m6_hybrid_cad.glb",
        "m4_manhattan_cad.dxf",
        "m5_planar_opt_mesh.glb",
        "benchmark_metrics.json",
    ]:
        src = RES / fname
        if src.is_file():
            shutil.copy2(src, dst / fname)

    met = json.loads((RES / "benchmark_metrics.json").read_text(encoding="utf-8")) if (RES / "benchmark_metrics.json").is_file() else {}
    slm = met.get("methods", {}).get("m3_spatiallm_cad", {})
    hyb = met.get("methods", {}).get("m6_hybrid_cad", {})

    # Render clean 2D floor plan thumbnail from DXF wall segments for the minimap popover
    import trimesh
    scene = trimesh.load(str(dst / "m6_hybrid_cad.glb"), force="scene")
    combo = trimesh.util.concatenate(list(scene.geometry.values()))
    vmin, vmax = combo.vertices.min(axis=0), combo.vertices.max(axis=0)
    span_x = max(float(vmax[0] - vmin[0]), 2.0)
    span_z = max(float(vmax[2] - vmin[2]), 2.0)
    pad = 0.8
    xmin, xmax = float(vmin[0]) - pad, float(vmax[0]) + pad
    zmin, zmax = float(vmin[2]) - pad, float(vmax[2]) + pad

    # Draw crisp dark architectural floor plan PNG from CAD shell wireframe!
    mm_w, mm_h = 512, 512
    canvas = np.full((mm_h, mm_w, 3), (13, 14, 17), dtype=np.uint8)
    for gname, g in scene.geometry.items():
        if "furniture" in gname.lower():
            continue
        for f in g.faces:
            pts = g.vertices[f]
            if abs(pts[:, 1].max() - pts[:, 1].min()) < 0.05:
                continue  # skip horizontal caps
            p2 = []
            for v in pts:
                px = int(np.clip((v[0] - xmin) / (xmax - xmin) * (mm_w - 1), 0, mm_w - 1))
                pz = int(np.clip((v[2] - zmin) / (zmax - zmin) * (mm_h - 1), 0, mm_h - 1))
                p2.append((px, pz))
            cv2.line(canvas, p2[0], p2[1], (125, 211, 252), 2, cv2.LINE_AA)
            cv2.line(canvas, p2[1], p2[2], (125, 211, 252), 2, cv2.LINE_AA)
    cv2.imwrite(str(dst / "map_floor_1.png"), canvas)

    twin_meta = {
        "building_id": site_id,
        "name": "2D-to-CAD House (VGGT + SpatialLM)",
        "cad_mode": True,
        "cad_glb_url": f"/assets/buildings/{site_id}/m6_hybrid_cad.glb",
        "cad_ai_glb_url": f"/assets/buildings/{site_id}/m3_spatiallm_cad.glb",
        "dxf_url": f"/assets/buildings/{site_id}/m4_manhattan_cad.dxf",
        "ai_dxf_url": f"/assets/buildings/{site_id}/m3_spatiallm_cad.dxf",
        "cad_stats": {
            "hybrid_triangles": hyb.get("triangles", 0),
            "ai_walls": slm.get("walls", 0),
            "ai_openings": slm.get("doors_windows", 0),
            "ai_furniture": slm.get("furniture_boxes", 0),
            "wall_planarity_cm": 0.0,
        },
        "floors": [
            {
                "id": "floor_1",
                "label": "Floor 1 (CAD)",
                "camera_y": 1.45,
                "default_view": {"position": [0.0, 1.45, 0.0], "station_id": 0},
            }
        ],
        "rooms": [],
        "minimap": {
            "x_min": round(xmin, 3),
            "x_max": round(xmax, 3),
            "z_min": round(zmin, 3),
            "z_max": round(zmax, 3),
            "images": {"floor_1": f"/assets/buildings/{site_id}/map_floor_1.png"},
        },
    }
    (dst / "twin_metadata.json").write_text(json.dumps(twin_meta, indent=2), encoding="utf-8")
    print(f"[5/5] Published clean CAD web bundle -> {dst}")


def main():
    ap = argparse.ArgumentParser(description="Free 2D Phone Photos/Video -> CAD (.glb + .dxf) Pipeline")
    ap.add_argument("--input", type=Path, help="Folder of 2D photos or .mp4 walkthrough video")
    ap.add_argument("--name", default="cad_2d_house", help="Target building ID under digital-twin-web/public/assets/buildings/")
    ap.add_argument("--skip-colab", action="store_true", help="Reuse existing outputs/cad_benchmark_t4/ outputs (0.00 CU)")
    args = ap.parse_args()

    if not args.skip_colab:
        assert args.input is not None, "Provide --input <photos_dir_or_video.mp4> or use --skip-colab"
        extract_24_frames(args.input, BENCH / "input_2d_photos.zip")
        print("[2/5] Running Shot A (VGGT-1B) on Colab T4...")
        run_wsl_bash("scripts/run_t4_shot_a.sh")

    print("[3/5] Running local TSDF + Manhattan CAD + Hybrid CAD (0.00 CU)...")
    subprocess.run([sys.executable, str(ROOT / "scripts" / "run_local_cad_methods.py")], check=True)
    subprocess.run([sys.executable, str(ROOT / "scripts" / "build_hybrid_cad_furniture.py")], check=True)

    if not args.skip_colab:
        print("[4/5] Running Shot B (SpatialLM1.1-Qwen-0.5B) on Colab T4...")
        run_wsl_bash("scripts/run_t4_shot_b.sh")

    if (RES / "m3_spatiallm_layout.txt").is_file():
        subprocess.run([sys.executable, str(ROOT / "scripts" / "compile_spatiallm_cad_local.py")], check=True)

    publish_cad_to_web(args.name)


if __name__ == "__main__":
    main()

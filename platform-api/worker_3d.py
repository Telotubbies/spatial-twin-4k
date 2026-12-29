"""
Background 3D Processing Worker for Multi-User Mobile Captures:
  - Prepares merged multi-user dataset (keyframes + optional ARCore/ARKit VIO poses + AprilTag anchors)
  - Supports 2 real execution modes:
      1) 'brush_local': Runs local AMD RX 7800 XT Brush v0.3.0 -> wall-preserving SPZ v3 (0 cloud cost)
      2) 'colab_v7_bundle': Packages a 1-click merged dataset zip ready for Colab v7 (gsplat VisibleAdam + NVIDIA Difix3D+)
Updates SQLite build status & progress live so mobile/web clients can poll GET /api/v1/builds/{id}.
"""
from __future__ import annotations

import json
import shutil
import sqlite3
import subprocess
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(r"c:\Users\Gigabyte\Downloads\demo")
BRUSH_EXE = ROOT / "tools" / "brush" / "brush_app.exe"
NODE_TRANSCODER = ROOT / "scripts" / "ply_to_spz.mjs"


def _update_build(db_path: Path, build_id: str, **fields):
    cols = ", ".join(f"{k} = ?" for k in fields)
    vals = list(fields.values()) + [build_id]
    with sqlite3.connect(db_path) as con:
        con.execute(f"UPDATE builds SET {cols} WHERE id = ?", vals)
        con.commit()


def run_build_job(db_path: Path, storage_root: Path, site_id: str, build_id: str, engine: str, capture_rows: list[dict]):
    t0 = time.time()
    build_dir = storage_root / "sites" / site_id / "builds" / build_id
    build_dir.mkdir(parents=True, exist_ok=True)
    merged_frames = build_dir / "merged_frames"
    merged_frames.mkdir(parents=True, exist_ok=True)

    try:
        _update_build(db_path, build_id, status="merging_captures", progress_pct=15, log_tail="Collecting passed captures from all team members...")
        total_frames = 0
        contributors = set()
        floors_covered = set()
        tags_seen = set()

        for cap in capture_rows:
            fdir = Path(cap["frames_dir"])
            if not fdir.is_dir():
                continue
            contributors.add(cap["uploader_name"])
            floors_covered.add(int(cap["floor_index"]))
            qa = json.loads(cap["qa_json"] or "{}")
            for tid in qa.get("apriltags_detected", []):
                tags_seen.add(tid)
            dst_sub = merged_frames / f"f{cap['floor_index']}_{cap['id'][:8]}"
            dst_sub.mkdir(parents=True, exist_ok=True)
            for img in sorted(fdir.glob("frame_*")):
                shutil.copy2(img, dst_sub / img.name)
                total_frames += 1
            if (fdir / "poses.json").is_file():
                shutil.copy2(fdir / "poses.json", dst_sub / "poses.json")

        # Package merged multi-user bundle (usable by GLOMAP/COLMAP or Colab v7 gsplat+Difix3D+)
        _update_build(
            db_path, build_id,
            status="packaging_dataset",
            progress_pct=45,
            log_tail=f"Merged {total_frames} sharp keyframes from {len(contributors)} uploader(s) across {len(floors_covered)} floor(s)...",
        )
        bundle_zip = build_dir / f"{site_id}_{build_id}_merged_bundle.zip"
        with zipfile.ZipFile(bundle_zip, "w", compression=zipfile.ZIP_STORED) as zf:
            for p in sorted(merged_frames.rglob("*")):
                if p.is_file():
                    zf.write(p, p.relative_to(merged_frames))

        # Check if merged dataset already has COLMAP sparse/0 (e.g. from mobile VIO converter or existing site)
        has_sparse = (build_dir / "colmap" / "sparse" / "0" / "images.bin").is_file()
        spz_url = f"/api/v1/sites/{site_id}/builds/{build_id}/bundle.zip"
        note = ""

        if engine == "brush_local" and has_sparse and BRUSH_EXE.is_file():
            _update_build(db_path, build_id, status="training_3dgs", progress_pct=65, log_tail="Running local RX 7800 XT Brush v0.3.0 3DGS training...")
            ply_dir = build_dir / "brush_out"
            ply_dir.mkdir(exist_ok=True)
            subprocess.run([
                str(BRUSH_EXE), str(build_dir / "colmap"),
                "--export-path", str(ply_dir), "--export-name", "model_{iter}.ply",
                "--total-steps", "30000", "--export-every", "30000",
                "--max-resolution", "1600", "--sh-degree", "3", "--max-splats", "1800000",
                "--lpips-loss-weight", "0.0",
            ], check=True)
            spz_path = build_dir / "twin.spz"
            subprocess.run(["node", str(NODE_TRANSCODER), str(ply_dir / "model_30000.ply"), str(spz_path), "3", "13", "0.015"], check=True)
            spz_url = f"/api/v1/sites/{site_id}/builds/{build_id}/twin.spz"
            note = "Trained local 3DGS + SPZ v3 complete."
        else:
            note = (
                f"Multi-user capture bundle ready ({total_frames} frames, {bundle_zip.stat().st_size/1e6:.2f} MB). "
                "Feed bundle into COLMAP/GLOMAP or Colab v7 (gsplat VisibleAdam + NVIDIA Difix3D+) to emit SPZ v3."
            )

        quality = {
            "engine": engine,
            "frames_merged": total_frames,
            "contributors": sorted(contributors),
            "floors_covered": sorted(floors_covered),
            "apriltags_anchors": sorted(tags_seen),
            "bundle_mb": round(bundle_zip.stat().st_size / 1e6, 2),
            "elapsed_sec": round(time.time() - t0, 1),
            "note": note,
        }
        _update_build(
            db_path, build_id,
            status="ready",
            progress_pct=100,
            spz_url=spz_url,
            quality_json=json.dumps(quality),
            log_tail=note,
            completed_at=datetime.now(timezone.utc).isoformat(),
        )
    except Exception as exc:
        _update_build(
            db_path, build_id,
            status="failed",
            log_tail=f"{type(exc).__name__}: {exc}",
            completed_at=datetime.now(timezone.utc).isoformat(),
        )

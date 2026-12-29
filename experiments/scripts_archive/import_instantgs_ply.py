"""
Import a trained InstantGS point_cloud.ply into the live Three.js Digital Twin viewer.

Usage:
  .venv\\Scripts\\python.exe scripts\\import_instantgs_ply.py outputs\\instantgs_run\\point_cloud.ply
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement

ROOT = Path(r"c:\Users\Gigabyte\Downloads\demo")
ASSETS_DIR = ROOT / "digital-twin-web" / "public" / "assets"
META_PATH = ASSETS_DIR / "twin_metadata.json"
TRANSCODER = ROOT / "scripts" / "ply_to_spz.mjs"


def prune_extreme_outliers(in_ply: Path, out_ply: Path) -> dict:
    """Keep all real architectural walls solid; remove only extreme NaN/far-sky outliers."""
    ply = PlyData.read(str(in_ply))
    v = ply["vertex"].data
    n_raw = len(v)

    x, y, z = v["x"], v["y"], v["z"]
    finite = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)

    # Opacity in InstantGS PLY is raw logit
    op = 1.0 / (1.0 + np.exp(-np.clip(v["opacity"], -20, 20)))
    # Scales in InstantGS PLY are log-scales
    smax = np.exp(np.maximum.reduce([v["scale_0"], v["scale_1"], v["scale_2"]]))

    # Keep tight around CAB 3-floor bounding box (with generous 2.5m margin)
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    bmin = np.array(meta["bounds"]["min"]) - 2.5
    bmax = np.array(meta["bounds"]["max"]) + 2.5
    in_box = (
        (x >= bmin[0]) & (x <= bmax[0])
        & (y >= bmin[1]) & (y <= bmax[1])
        & (z >= bmin[2]) & (z <= bmax[2])
    )

    keep = finite & in_box & (op >= 0.015) & (smax <= 2.2)
    kept = v[keep]
    out_ply.parent.mkdir(parents=True, exist_ok=True)
    PlyData([PlyElement.describe(kept, "vertex")], text=False).write(str(out_ply))
    return {"raw_splats": int(n_raw), "kept_splats": int(len(kept))}


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("Usage: import_instantgs_ply.py <path/to/point_cloud.ply>")
    in_ply = Path(sys.argv[1]).resolve()
    if not in_ply.is_file():
        raise FileNotFoundError(f"PLY not found: {in_ply}")

    clean_ply = ROOT / "outputs" / "instantgs_run" / "cab_3floor_instantgs_clean.ply"
    out_spz = ASSETS_DIR / "building_twin_instantgs.spz"

    stats = prune_extreme_outliers(in_ply, clean_ply)
    print(f"[OK] Pruned InstantGS PLY: {stats['raw_splats']:,} -> {stats['kept_splats']:,} solid splats")

    subprocess.run(["node", str(TRANSCODER), str(clean_ply), str(out_spz)], check=True)
    spz_mb = out_spz.stat().st_size / 1e6
    print(f"[OK] Transcoded SPZ v3: {out_spz} ({spz_mb:.2f} MB)")

    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    meta.setdefault("splat_brush_url", meta.get("splat_url", "/assets/building_twin_v2.spz"))
    meta["splat_instantgs_url"] = "/assets/building_twin_instantgs.spz"
    meta["splat_url"] = "/assets/building_twin_instantgs.spz"
    meta["trainer"] = "InstantGS (Quality · Cloud NVIDIA GPU)"
    meta["splat_count"] = stats["kept_splats"]
    META_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[OK] Updated {META_PATH} -> active splat_url is now InstantGS!")
    print("     Refresh http://localhost:5173/ to view your InstantGS 3-Floor Digital Twin.")


if __name__ == "__main__":
    main()

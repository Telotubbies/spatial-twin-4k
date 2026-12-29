"""
Stage 1 of Local NVIDIA Difix3D+ 3DGS Distillation (runs in .venv):
Renders 80 novel shifted/yawed corridor views across all 3 floors of CAB + 3 wide Reality View
Chase-Cam views from building_twin_v2.spz via headless Chrome WebGL2 SparkJS (exact COLMAP math!).
Pairs each novel view with its nearest REAL training photo (strictly excluding held-out eval views).
"""
from __future__ import annotations

import json
import math
import struct
import time
from pathlib import Path

import numpy as np
from playwright.sync_api import sync_playwright

ROOT = Path(r"c:\Users\Gigabyte\Downloads\demo")
DATA_DIR = ROOT / "data" / "cab_3floor_v4_dense1360"
EVAL_DIR = ROOT / "outputs" / "qa_loop" / "v4_dense1360" / "eval_48000"
OUT_DIR = ROOT / "outputs" / "difix3d_distill"
RAW_DIR = OUT_DIR / "novel_raw"
CHASE_DIR = OUT_DIR / "chase_raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)
CHASE_DIR.mkdir(parents=True, exist_ok=True)

NOVEL_W, NOVEL_H = 512, 640
NOVEL_FY = 540.0  # ~61 deg vertical FOV (matches NavVis/iOS indoor corridor views)
NOVEL_FX = NOVEL_FY
NUM_NOVEL = 80


def qvec2rotmat(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * z * w, 2 * x * z + 2 * y * w],
        [2 * x * y + 2 * z * w, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * x * w],
        [2 * x * z - 2 * y * w, 2 * y * z + 2 * x * w, 1 - 2 * x * x - 2 * y * y],
    ], dtype=np.float64)


def rotmat2qvec(R):
    # Shepperd's method -> COLMAP (qw, qx, qy, qz)
    Rxx, Ryx, Rzx, Rxy, Ryy, Rzy, Rxz, Ryz, Rzz = R.flat
    K = np.array([
        [Rxx - Ryy - Rzz, 0, 0, 0],
        [Ryx + Rxy, Ryy - Rxx - Rzz, 0, 0],
        [Rzx + Rxz, Rzy + Ryz, Rzz - Rxx - Ryy, 0],
        [Ryz - Rzy, Rzx - Rxz, Rxy - Ryx, Rxx + Ryy + Rzz],
    ]) / 3.0
    eigvals, eigvecs = np.linalg.eigh(K)
    q = eigvecs[[3, 0, 1, 2], np.argmax(eigvals)]
    if q[0] < 0:
        q = -q
    return (q / np.linalg.norm(q)).tolist()


def yaw_matrix(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)


def read_colmap_images(path: Path):
    items = []
    with open(path, "rb") as f:
        for _ in range(struct.unpack("<Q", f.read(8))[0]):
            iid = struct.unpack("<I", f.read(4))[0]
            qvec = struct.unpack("<4d", f.read(32))
            tvec = struct.unpack("<3d", f.read(24))
            cid = struct.unpack("<I", f.read(4))[0]
            nb = bytearray()
            while (c := f.read(1)) != b"\x00":
                nb.extend(c)
            name = nb.decode("utf-8")
            npts = struct.unpack("<Q", f.read(8))[0]
            f.seek(npts * 24, 1)
            R = qvec2rotmat(qvec)
            t = np.array(tvec, dtype=np.float64)
            C = -R.T @ t
            fwd = R[2, :]
            right = R[0, :]
            items.append({"id": iid, "name": name, "R": R, "t": t, "C": C, "fwd": fwd, "right": right})
    return items


def main():
    t0 = time.time()
    all_cams = read_colmap_images(DATA_DIR / "sparse" / "0" / "images.bin")
    eval_stems = {p.stem for p in EVAL_DIR.glob("*.png")}
    img_by_stem = {p.stem: p for p in (DATA_DIR / "images").rglob("*") if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png")}

    # Strictly use ONLY training cameras (zero test-set leakage!)
    train_cams = [c for c in all_cams if Path(c["name"]).stem not in eval_stems and Path(c["name"]).stem in img_by_stem]
    # Prefer high-res NavVis cameras as anchors for balanced 3-floor corridor coverage
    navvis_train = [c for c in train_cams if "navvis_" in c["name"]]
    print(f"Loaded {len(all_cams)} COLMAP cams | {len(train_cams)} train cams | {len(navvis_train)} NavVis train cams", flush=True)

    # Stratify evenly across all 3 floors by camera Y height
    ys = np.array([c["C"][1] for c in navvis_train])
    y_edges = np.quantile(ys, [0.0, 0.333, 0.666, 1.0])
    y_edges[-1] += 1e-3
    rng = np.random.default_rng(2026)

    novel_poses = []
    per_floor = [NUM_NOVEL // 3, NUM_NOVEL // 3, NUM_NOVEL - 2 * (NUM_NOVEL // 3)]
    for fl_idx in range(3):
        cands = [c for c in navvis_train if y_edges[fl_idx] <= c["C"][1] < y_edges[fl_idx + 1]]
        pick_idx = np.linspace(0, len(cands) - 1, per_floor[fl_idx], dtype=int)
        for k, ci in enumerate(pick_idx):
            base = cands[ci]
            # Difix3D+ progressive pose perturbation: lateral/forward shift ±0.35m + yaw ±16 deg
            lat = float(rng.uniform(-0.35, 0.35))
            fwd_s = float(rng.uniform(-0.25, 0.35))
            dy = float(rng.uniform(-0.12, 0.12))
            yaw_deg = float(rng.uniform(-16.0, 16.0))
            if abs(yaw_deg) < 5.0:
                yaw_deg = 10.0 if (k % 2 == 0) else -10.0

            C_new = base["C"] + base["right"] * lat + base["fwd"] * fwd_s + np.array([0.0, dy, 0.0])
            # Rotate camera around world +Y axis
            R_new = base["R"] @ yaw_matrix(math.radians(yaw_deg)).T
            t_new = -R_new @ C_new
            fwd_new = R_new[2, :]

            # Nearest real training photo as ref_image for Difix3D+
            best_sc, best_ref = 1e9, None
            for tc in train_cams:
                d = float(np.linalg.norm(C_new - tc["C"]))
                ang = float(1.0 - np.clip(np.dot(fwd_new, tc["fwd"]), -1.0, 1.0))
                sc = d + 2.5 * ang
                if sc < best_sc:
                    best_sc, best_ref = sc, tc

            idx_num = len(novel_poses)
            novel_poses.append({
                "idx": idx_num,
                "floor": fl_idx + 1,
                "filename": f"zzz_difix_{idx_num:04d}.png",
                "raw_path": str(RAW_DIR / f"zzz_difix_{idx_num:04d}.png"),
                "ref_path": str(img_by_stem[Path(best_ref["name"]).stem]),
                "ref_dist_m": round(float(np.linalg.norm(C_new - best_ref["C"])), 3),
                "width": NOVEL_W,
                "height": NOVEL_H,
                "fx": NOVEL_FX,
                "fy": NOVEL_FY,
                "cx": NOVEL_W / 2.0,
                "cy": NOVEL_H / 2.0,
                "R": R_new.tolist(),
                "qvec": rotmat2qvec(R_new),
                "tvec": t_new.tolist(),
                "C": C_new.tolist(),
            })

    # Render all 80 novel corridor poses + 3 Reality View Chase-Cam views in one fast Chrome WebGL2 session!
    chase_records = []
    with sync_playwright() as p:
        b = p.chromium.launch(channel="chrome", headless=True, args=["--enable-webgl", "--ignore-gpu-blocklist"])
        # 1. Capture 3 clean HUD-free Reality View Chase-Cam frames (896x512)
        pg_c = b.new_page(viewport={"width": 896, "height": 512})
        pg_c.goto("http://localhost:5173/", wait_until="domcontentloaded")
        pg_c.wait_for_selector("#loading-overlay.fade-out", state="attached", timeout=45000)
        pg_c.wait_for_timeout(1500)
        chase_specs = [
            ("chase_01_2f_turn", None, 1200),
            ("chase_02_1f_north", 0, 2200),
            ("chase_03_3f_gallery", 2, 2200),
        ]
        for tag, dest_idx, wait_ms in chase_specs:
            if dest_idx is not None:
                pg_c.evaluate("() => window.__setCleanCapture(false)")
                pg_c.wait_for_timeout(200)
                pg_c.locator("#dest-buttons button").nth(dest_idx).click()
                pg_c.wait_for_timeout(wait_ms)
            cam_info = pg_c.evaluate("() => window.__getRealityCam()")
            pg_c.evaluate("() => window.__setCleanCapture(true)")
            pg_c.wait_for_timeout(350)
            out_p = CHASE_DIR / f"{tag}.png"
            pg_c.screenshot(path=str(out_p))
            # Find nearest real train photo to chase cam position
            C_ch = np.array(cam_info["pos"], dtype=np.float64)
            best_ref = min(train_cams, key=lambda tc: float(np.linalg.norm(C_ch - tc["C"])))
            chase_records.append({
                "tag": tag,
                "raw_path": str(out_p),
                "ref_path": str(img_by_stem[Path(best_ref["name"]).stem]),
                "pos": cam_info["pos"],
            })
        pg_c.close()

        # 2. Capture all 80 exact-COLMAP novel corridor views at 512x640
        pg = b.new_page(viewport={"width": NOVEL_W, "height": NOVEL_H})
        pg.goto("http://localhost:5173/", wait_until="domcontentloaded")
        pg.wait_for_selector("#loading-overlay.fade-out", state="attached", timeout=45000)
        pg.wait_for_timeout(1200)
        pg.evaluate("() => window.__setCleanCapture(true)")
        pg.wait_for_timeout(300)

        for rec in novel_poses:
            pg.evaluate(
                "([R, t, fy, w, h]) => window.__setColmapPose(R, t, fy, w, h)",
                [rec["R"], rec["tvec"], rec["fy"], rec["width"], rec["height"]],
            )
            pg.wait_for_timeout(140)
            pg.screenshot(path=rec["raw_path"])
            if (rec["idx"] + 1) % 20 == 0:
                print(f"  Rendered {rec['idx']+1}/{len(novel_poses)} novel views ({time.time()-t0:.1f}s)", flush=True)
        b.close()

    manifest = {"novel_poses": novel_poses, "chase_views": chase_records}
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[Stage 1 DONE] Rendered {len(novel_poses)} novel views + {len(chase_records)} chase views in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

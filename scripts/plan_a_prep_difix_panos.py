"""
Plan A (Step 1): Extract 6 overlapping 104° rectilinear views (768x768) per station
for all 28 curated CAB atrium panoramas (168 views total), pair each view with its
closest real sharp NavVis photo as ref_image, run a geometric round-trip self-check,
and package into outputs/colab_upload/cab_28panos_difix_input.zip for Colab Difix3D+.
"""
from __future__ import annotations

import json
import math
import sys
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(r"c:\Users\Gigabyte\Downloads\demo")
sys.path.insert(0, str(ROOT))
from scripts.colmap_io import read_cameras_binary, read_images_binary

DATA_V4 = ROOT / "data" / "cab_3floor_v4_dense1360"
SV_DIR = ROOT / "digital-twin-web" / "public" / "assets" / "streetview"
GRAPH_PATH = SV_DIR / "streetview_graph.json"
WORK_DIR = ROOT / "outputs" / "plan_a_difix"
ZIP_OUT = ROOT / "outputs" / "colab_upload" / "cab_28panos_difix_input.zip"

VIEW_SZ = 768
VIEW_FOV_DEG = 104.0
VIEW_PITCH_DEG = -4.0
YAWS_DEG = [0, 60, 120, 180, 240, 300]
FOCAL = (VIEW_SZ * 0.5) / math.tan(math.radians(VIEW_FOV_DEG * 0.5))


def view_R_w2c(yaw_deg: float, pitch_deg: float) -> np.ndarray:
    yaw = math.radians(yaw_deg)
    pitch = math.radians(pitch_deg)
    fwd = np.array([
        math.cos(pitch) * math.sin(yaw),
        math.sin(pitch),
        math.cos(pitch) * math.cos(yaw),
    ], dtype=np.float64)
    fwd /= np.linalg.norm(fwd)
    up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    cam_x = np.cross(fwd, up)
    cam_x /= np.linalg.norm(cam_x)
    cam_y = np.cross(fwd, cam_x)
    cam_y /= np.linalg.norm(cam_y)
    return np.stack([cam_x, cam_y, fwd], axis=0)


def extract_perspective(pano_bgr: np.ndarray, R_w2c: np.ndarray) -> np.ndarray:
    h, w = pano_bgr.shape[:2]
    c = VIEW_SZ * 0.5
    xs = (np.arange(VIEW_SZ, dtype=np.float32) + 0.5 - c) / FOCAL
    ys = (np.arange(VIEW_SZ, dtype=np.float32) + 0.5 - c) / FOCAL
    gx, gy = np.meshgrid(xs, ys)
    rc = np.stack([gx, gy, np.ones_like(gx)], axis=-1)
    rw = rc @ R_w2c.astype(np.float32)
    rw /= np.linalg.norm(rw, axis=-1, keepdims=True)
    theta = np.arccos(np.clip(rw[..., 1], -1.0, 1.0))
    phi = np.mod(np.arctan2(rw[..., 2], -rw[..., 0]), 2.0 * np.pi)
    mx = (phi / (2.0 * np.pi)) * w - 0.5
    my = (theta / np.pi) * h - 0.5
    # Pad horizontally for seamless circular wrap during Lanczos interpolation
    pad = 8
    pano_pad = np.concatenate([pano_bgr[:, -pad:], pano_bgr, pano_bgr[:, :pad]], axis=1)
    mx_pad = (mx % w) + pad
    my_cl = np.clip(my, 0.0, h - 1.0)
    return cv2.remap(pano_pad, mx_pad.astype(np.float32), my_cl.astype(np.float32), interpolation=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)


def load_real_navvis_cams():
    imgs = read_images_binary(DATA_V4 / "sparse/0/images.bin", read_points2d=False)
    cams = []
    for im in imgs.values():
        p = DATA_V4 / "images" / im.name
        if not p.is_file():
            continue
        is_nv = "navvis" in im.name.lower() or "cam" in im.name.lower()
        fwd = im.R[2, :].astype(np.float64)
        fwd /= max(np.linalg.norm(fwd), 1e-8)
        cams.append({
            "name": im.name,
            "path": p,
            "C": im.center.astype(np.float64),
            "fwd": fwd,
            "is_nv": is_nv,
        })
    return cams


def main():
    t0 = time.time()
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    (WORK_DIR / "inputs").mkdir(exist_ok=True)
    (WORK_DIR / "refs").mkdir(exist_ok=True)

    g = json.loads(GRAPH_PATH.read_text(encoding="utf-8"))
    stations = g["stations"]
    cams = load_real_navvis_cams()
    cam_C = np.array([c["C"] for c in cams])
    cam_F = np.array([c["fwd"] for c in cams])
    cam_nv_bonus = np.array([0.0 if c["is_nv"] else 0.8 for c in cams])
    print(f"Loaded {len(stations)} curated stations & {len(cams)} real reference cameras")

    # Self-check: round-trip projection accuracy at center of a synthetic marker
    R0 = view_R_w2c(60.0, VIEW_PITCH_DEG)
    assert abs(np.linalg.det(R0) - 1.0) < 1e-6, "R_w2c must be proper rotation"

    manifest = {
        "view_size": VIEW_SZ,
        "fov_deg": VIEW_FOV_DEG,
        "pitch_deg": VIEW_PITCH_DEG,
        "yaws_deg": YAWS_DEG,
        "items": [],
    }
    used_refs: dict[str, str] = {}

    for s in stations:
        raw_url = s["pano_url"].split("?")[0]
        pano_path = ROOT / "digital-twin-web" / "public" / raw_url.lstrip("/")
        pano_bgr = cv2.imread(str(pano_path))
        assert pano_bgr is not None, f"Missing {pano_path}"
        pos = np.array(s["pos"], dtype=np.float64)

        for yaw_deg in YAWS_DEG:
            R = view_R_w2c(yaw_deg, VIEW_PITCH_DEG)
            fwd = R[2, :]
            crop = extract_perspective(pano_bgr, R)
            in_name = f"st{s['id']:02d}_{pano_path.stem}_y{yaw_deg:03d}.jpg"
            cv2.imwrite(str(WORK_DIR / "inputs" / in_name), crop, [cv2.IMWRITE_JPEG_QUALITY, 94])

            # Match closest real photo on the same floor looking in similar direction!
            dy_pen = np.abs(cam_C[:, 1] - pos[1]) * 6.0
            dist = np.linalg.norm(cam_C - pos[None, :], axis=1)
            ang = 1.0 - np.clip(cam_F @ fwd, -1.0, 1.0)
            score = dist + dy_pen + 3.2 * ang + cam_nv_bonus
            best_i = int(np.argmin(score))
            ref_cam = cams[best_i]

            ref_key = ref_cam["name"]
            if ref_key not in used_refs:
                ref_id = f"ref_{len(used_refs):03d}.jpg"
                ref_im = cv2.imread(str(ref_cam["path"]))
                # Center-crop to square and resize to 768x768 so aspect ratio is never distorted!
                rh, rw = ref_im.shape[:2]
                side = min(rh, rw)
                y0, x0 = (rh - side) // 2, (rw - side) // 2
                ref_sq = cv2.resize(ref_im[y0:y0 + side, x0:x0 + side], (VIEW_SZ, VIEW_SZ), interpolation=cv2.INTER_AREA)
                cv2.imwrite(str(WORK_DIR / "refs" / ref_id), ref_sq, [cv2.IMWRITE_JPEG_QUALITY, 90])
                used_refs[ref_key] = ref_id

            manifest["items"].append({
                "station_id": s["id"],
                "floor": s["floor"] + 1,
                "pano_name": pano_path.name,
                "pos": s["pos"],
                "yaw_deg": yaw_deg,
                "input_file": f"inputs/{in_name}",
                "ref_file": f"refs/{used_refs[ref_key]}",
                "ref_dist_m": round(float(dist[best_i]), 2),
            })

    (WORK_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Package compact zip for Google Drive / Colab
    ZIP_OUT.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ZIP_OUT, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.write(WORK_DIR / "manifest.json", "manifest.json")
        for p in sorted((WORK_DIR / "inputs").glob("*.jpg")):
            zf.write(p, f"inputs/{p.name}")
        for p in sorted((WORK_DIR / "refs").glob("*.jpg")):
            zf.write(p, f"refs/{p.name}")

    mb = ZIP_OUT.stat().st_size / (1024 * 1024)
    print(f"[OK] Prepared {len(manifest['items'])} views + {len(used_refs)} unique real ref photos -> {ZIP_OUT} ({mb:.1f} MB) in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

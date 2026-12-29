"""
Zero-Seam True-4K (4096x2048) CAB 3-Floor Street View Builder:
  - Fixes white dashed cubemap edge seams permanently by rendering 6 cubemap faces at FOV=108°
    (18° overlap across every cube edge) at high resolution (CUBE_SZ=896) with precomputed LUTs!
  - Color-matches 3DGS cubemap base brightness to the 4 real 1280x1920 NavVis photos per station
  - Projects the 4 real 2.46 MP NavVis photos directly onto 4096x2048 via Lanczos-4 ROI remap
"""
from __future__ import annotations

import json
import math
import struct
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from playwright.sync_api import sync_playwright

ROOT = Path(r"c:\Users\Gigabyte\Downloads\demo")
DATA_V3 = ROOT / "data" / "cab_3floor_v3_photometric"
SV_DIR = ROOT / "digital-twin-web" / "public" / "assets" / "streetview"
GRAPH_PATH = SV_DIR / "streetview_graph.json"

CAM_NPARAMS = {0: 3, 1: 4, 2: 4, 3: 5, 4: 8, 5: 8, 6: 12}
PANO_W, PANO_H = 4096, 2048
CUBE_SZ = 896
CUBE_FOV_DEG = 108.0  # 18° overlap across every cube edge -> 0.00% seam lines!
CUBE_FY = (CUBE_SZ * 0.5) / math.tan(math.radians(CUBE_FOV_DEG * 0.5))

CUBE_ROTATIONS = [
    ("px", np.array([[0, 0, 1], [0, -1, 0], [1, 0, 0]], dtype=np.float64)),
    ("nx", np.array([[0, 0, -1], [0, -1, 0], [-1, 0, 0]], dtype=np.float64)),
    ("py", np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float64)),
    ("ny", np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=np.float64)),
    ("pz", np.array([[-1, 0, 0], [0, -1, 0], [0, 0, 1]], dtype=np.float64)),
    ("nz", np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=np.float64)),
]


def qvec2rotmat(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * z * w, 2 * x * z + 2 * y * w],
        [2 * x * y + 2 * z * w, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * x * w],
        [2 * x * z - 2 * y * w, 2 * y * z + 2 * x * w, 1 - 2 * x * x - 2 * y * y],
    ], dtype=np.float64)


def load_station_cams():
    cams = {}
    with open(DATA_V3 / "sparse/0/cameras.bin", "rb") as f:
        for _ in range(struct.unpack("<Q", f.read(8))[0]):
            cid, mid, w, h = struct.unpack("<IiQQ", f.read(24))
            np_ = CAM_NPARAMS[mid]
            p = struct.unpack(f"<{np_}d", f.read(8 * np_))
            fx, fy = p[0], (p[1] if mid == 1 else p[0])
            cx, cy = (p[2] if mid == 1 else p[1]), (p[3] if mid == 1 else p[2])
            cams[cid] = (w, h, fx, fy, cx, cy)

    groups = defaultdict(list)
    with open(DATA_V3 / "sparse/0/images.bin", "rb") as f:
        for _ in range(struct.unpack("<Q", f.read(8))[0]):
            _ = struct.unpack("<I", f.read(4))[0]
            q = struct.unpack("<4d", f.read(32))
            t = np.array(struct.unpack("<3d", f.read(24)), dtype=np.float64)
            cid = struct.unpack("<I", f.read(4))[0]
            nb = bytearray()
            while (c := f.read(1)) != b"\x00":
                nb.extend(c)
            npts = struct.unpack("<Q", f.read(8))[0]
            f.seek(npts * 24, 1)
            R = qvec2rotmat(q)
            name = nb.decode("utf-8")
            prefix = Path(name).stem.split("-")[0]
            groups[prefix].append({
                "path": DATA_V3 / "images" / name,
                "R": R,
                "cam": cams[cid],
            })
    return groups


def make_sphere_rays(w: int, h: int) -> np.ndarray:
    u = (np.arange(w, dtype=np.float32) + 0.5) / w
    v = (np.arange(h, dtype=np.float32) + 0.5) / h
    uu, vv = np.meshgrid(u, v)
    phi = uu * (2.0 * np.pi)
    theta = vv * np.pi
    dx = -np.cos(phi) * np.sin(theta)
    dy = np.cos(theta)
    dz = np.sin(phi) * np.sin(theta)
    return np.stack([dx, dy, dz], axis=-1)


def precompute_cube_luts(rays: np.ndarray):
    """Precompute exact 108°-overlap LUTs + normalized blend weights once for all 6 cube faces!"""
    luts = []
    w_sum = np.zeros((PANO_H, PANO_W), dtype=np.float32)
    c = CUBE_SZ * 0.5
    edge = 0.12 * CUBE_SZ  # smooth feather across the 18° overlap zone

    for name, R in CUBE_ROTATIONS:
        rc = np.einsum("hwj,ij->hwi", rays, R.astype(np.float32))
        z = rc[..., 2]
        front = z > 0.15
        inv_z = np.where(front, 1.0 / np.maximum(z, 1e-4), 0.0)
        mx = (CUBE_FY * rc[..., 0] * inv_z + c).astype(np.float32)
        my = (CUBE_FY * rc[..., 1] * inv_z + c).astype(np.float32)
        inside = front & (mx >= 1.0) & (mx < CUBE_SZ - 2.0) & (my >= 1.0) & (my < CUBE_SZ - 2.0)
        dx = np.minimum(mx, (CUBE_SZ - 1) - mx) / edge
        dy = np.minimum(my, (CUBE_SZ - 1) - my) / edge
        w = np.where(inside, np.clip(np.minimum(dx, dy), 0.0, 1.0) ** 1.5, 0.0).astype(np.float32)
        w_sum += w
        luts.append((name, R, mx, my, w))

    # Sanity check: ZERO uncovered seam pixels anywhere on the 4096x2048 sphere!
    min_w = float(w_sum.min())
    assert min_w > 0.05, f"Cubemap gap detected! min_w={min_w}"
    print(f"Precomputed 6x {CUBE_SZ}px (FOV={CUBE_FOV_DEG}°) cube LUTs | min_coverage_w={min_w:.3f} (0 seam pixels!)", flush=True)
    # Normalize weights so weighted sum is exact 1.0 everywhere
    norm_luts = [(name, R, mx, my, (w / w_sum).astype(np.float32)) for (name, R, mx, my, w) in luts]
    return norm_luts


def project_navvis_roi(rays: np.ndarray, img_bgr: np.ndarray, R_w2c: np.ndarray, cam_tuple: tuple, edge_frac: float = 0.035):
    """Fast ROI-only Lanczos-4 projection onto 4096x2048 sphere."""
    cw, ch, fx, fy, cx, cy = cam_tuple
    ih, iw = img_bgr.shape[:2]
    sx, sy = iw / float(cw), ih / float(ch)
    fx, fy, cx, cy = fx * sx, fy * sy, cx * sx, cy * sy

    rc = np.einsum("hwj,ij->hwi", rays, R_w2c.astype(np.float32))
    z = rc[..., 2]
    front = z > 0.1
    inv_z = np.where(front, 1.0 / np.maximum(z, 1e-4), 0.0)
    mx = (fx * rc[..., 0] * inv_z + cx).astype(np.float32)
    my = (fy * rc[..., 1] * inv_z + cy).astype(np.float32)
    inside = front & (mx >= 1.0) & (mx < iw - 2.0) & (my >= 1.0) & (my < ih - 2.0)

    ys, xs = np.where(inside)
    if len(ys) == 0:
        return None
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1

    mx_r = mx[y0:y1, x0:x1]
    my_r = my[y0:y1, x0:x1]
    ins_r = inside[y0:y1, x0:x1]
    sampled = cv2.remap(img_bgr, mx_r, my_r, interpolation=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    dx = np.minimum(mx_r, (iw - 1) - mx_r) / (edge_frac * iw)
    dy = np.minimum(my_r, (ih - 1) - my_r) / (edge_frac * ih)
    w = np.where(ins_r, np.clip(np.minimum(dx, dy), 0.0, 1.0) ** 1.3, 0.0).astype(np.float32)
    return y0, y1, x0, x1, sampled.astype(np.float32), w


def main():
    t0 = time.time()
    graph = json.loads(GRAPH_PATH.read_text(encoding="utf-8"))
    stations = graph["stations"]
    groups = load_station_cams()
    rays = make_sphere_rays(PANO_W, PANO_H)
    cube_luts = precompute_cube_luts(rays)

    with sync_playwright() as p:
        browser = p.chromium.launch(
            channel="chrome",
            headless=False,
            args=["--use-gl=angle", "--enable-webgl", "--ignore-gpu-blocklist"],
        )
        pg = browser.new_page(viewport={"width": CUBE_SZ, "height": CUBE_SZ})
        pg.goto("http://localhost:5173/", wait_until="domcontentloaded", timeout=30000)
        pg.wait_for_function("() => document.getElementById('loading-overlay')?.classList.contains('fade-out')", timeout=30000)
        pg.evaluate("async () => { await window.__prepareCleanSplatCapture(); }")
        pg.wait_for_timeout(1200)

        total_bytes = 0
        for idx, st in enumerate(stations):
            center = np.array(st["pos"], dtype=np.float64)
            base_acc = np.zeros((PANO_H, PANO_W, 3), dtype=np.float32)

            for _, R, mx, my, wn in cube_luts:
                t = (-R @ center).tolist()
                pg.evaluate(
                    "async ([R, t, fy, sz]) => { window.__setColmapPose(R, t, fy, sz, sz); await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(() => setTimeout(r, 55)))); }",
                    [R.tolist(), t, CUBE_FY, CUBE_SZ],
                )
                jpg_bytes = pg.screenshot(type="jpeg", quality=92)
                face_bgr = cv2.imdecode(np.frombuffer(jpg_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
                remapped = cv2.remap(face_bgr, mx, my, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
                base_acc += remapped.astype(np.float32) * wn[..., None]

            # Project 4 real 1280x1920 NavVis photos cleanly on top at full 4K!
            p_rgb = np.zeros((PANO_H, PANO_W, 3), dtype=np.float32)
            p_w = np.zeros((PANO_H, PANO_W), dtype=np.float32)
            for cam in groups.get(st["key"], []):
                im = cv2.imread(str(cam["path"]))
                if im is None:
                    continue
                blur = cv2.GaussianBlur(im, (0, 0), 0.9)
                im_sharp = cv2.addWeighted(im, 1.28, blur, -0.28, 0)
                res = project_navvis_roi(rays, im_sharp, cam["R"], cam["cam"], edge_frac=0.045)
                if res is None:
                    continue
                y0, y1, x0, x1, rgb, w = res
                p_rgb[y0:y1, x0:x1] += rgb * w[..., None]
                p_w[y0:y1, x0:x1] += w

            # Per-channel gain match on 3DGS base so seam between real photo & 3DGS floor/ceiling is invisible!
            overlap = p_w > 0.6
            if overlap.sum() > 2000:
                photo_mean = (p_rgb[overlap] / p_w[overlap, None]).mean(axis=0)
                base_mean = base_acc[overlap].mean(axis=0)
                gain = np.clip(photo_mean / np.maximum(base_mean, 8.0), 0.78, 1.28)
                base_acc = np.clip(base_acc * gain[None, None, :], 0.0, 255.0)

            alpha = np.clip(p_w, 0.0, 1.0)[..., None]
            photo_avg = np.where(p_w[..., None] > 1e-4, p_rgb / np.maximum(p_w[..., None], 1e-4), 0.0)
            out = np.clip(np.round(photo_avg * alpha + base_acc * (1.0 - alpha)), 0, 255).astype(np.uint8)

            raw_url = st["pano_url"].split("?")[0]
            jpg_path = ROOT / "digital-twin-web" / "public" / raw_url.lstrip("/")
            cv2.imwrite(str(jpg_path), out, [cv2.IMWRITE_JPEG_QUALITY, 92, cv2.IMWRITE_JPEG_OPTIMIZE, 1])
            total_bytes += jpg_path.stat().st_size
            st["pano_url"] = f"{raw_url}?v=4k2"

            if (idx + 1) % 10 == 0 or idx + 1 == len(stations):
                print(f"  [{idx+1:2d}/{len(stations)}] {jpg_path.name} ({jpg_path.stat().st_size/1024:.0f} KB) | {time.time()-t0:.1f}s", flush=True)

        browser.close()

    graph["resolution"] = [PANO_W, PANO_H]
    graph["cube_fov_deg"] = CUBE_FOV_DEG
    GRAPH_PATH.write_text(json.dumps(graph, indent=2), encoding="utf-8")
    print(f"SEAMLESS 4K COMPLETE: {len(stations)} stations ({total_bytes/1e6:.1f} MB) in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

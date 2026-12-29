"""
Upgrade all 62 CAB 3-Floor Street View panoramas from 2048x1024 -> TRUE 4K (4096x2048)
using the original full-resolution 1280x1920 (2.46 MP) real NavVis photographs with
Lanczos-4 resampling, tight 3% seam feathering, and subtle optical unsharp masking.
"""
from __future__ import annotations

import json
import struct
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(r"c:\Users\Gigabyte\Downloads\demo")
DATA_V3 = ROOT / "data" / "cab_3floor_v3_photometric"
SV_DIR = ROOT / "digital-twin-web" / "public" / "assets" / "streetview"
GRAPH_PATH = SV_DIR / "streetview_graph.json"

CAM_NPARAMS = {0: 3, 1: 4, 2: 4, 3: 5, 4: 8, 5: 8, 6: 12}
PANO_W, PANO_H = 4096, 2048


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


def project_lanczos(rays: np.ndarray, img_bgr: np.ndarray, R_w2c: np.ndarray, cam_tuple: tuple, edge_frac: float = 0.03):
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
    sampled = cv2.remap(img_bgr, mx, my, interpolation=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    dx = np.minimum(mx, (iw - 1) - mx) / (edge_frac * iw)
    dy = np.minimum(my, (ih - 1) - my) / (edge_frac * ih)
    w = np.where(inside, np.clip(np.minimum(dx, dy), 0.0, 1.0) ** 1.2, 0.0).astype(np.float32)
    return sampled.astype(np.float32), w


def main():
    t0 = time.time()
    graph = json.loads(GRAPH_PATH.read_text(encoding="utf-8"))
    groups = load_station_cams()
    rays = make_sphere_rays(PANO_W, PANO_H)
    stations = graph["stations"]
    print(f"Upgrading {len(stations)} CAB 3-Floor stations to TRUE 4K ({PANO_W}x{PANO_H}) Lanczos-4...", flush=True)

    total_bytes = 0
    for idx, st in enumerate(stations):
        key = st["key"]
        raw_url = st["pano_url"].split("?")[0]
        jpg_path = ROOT / "digital-twin-web" / "public" / raw_url.lstrip("/")
        prev_bgr = cv2.imread(str(jpg_path))
        if prev_bgr is None:
            continue
        base_4k = cv2.resize(prev_bgr, (PANO_W, PANO_H), interpolation=cv2.INTER_CUBIC).astype(np.float32)

        p_rgb = np.zeros((PANO_H, PANO_W, 3), dtype=np.float32)
        p_w = np.zeros((PANO_H, PANO_W), dtype=np.float32)
        for cam in groups.get(key, []):
            im = cv2.imread(str(cam["path"]))
            if im is None:
                continue
            # Mild optical sharpening on real camera source before spherical projection
            blur = cv2.GaussianBlur(im, (0, 0), 1.0)
            im_sharp = cv2.addWeighted(im, 1.32, blur, -0.32, 0)
            rgb, w = project_lanczos(rays, im_sharp, cam["R"], cam["cam"], edge_frac=0.03)
            p_rgb += rgb * w[..., None]
            p_w += w

        alpha = np.clip(p_w, 0.0, 1.0)[..., None]
        photo_avg = np.where(p_w[..., None] > 1e-4, p_rgb / np.maximum(p_w[..., None], 1e-4), 0.0)
        out = np.clip(np.round(photo_avg * alpha + base_4k * (1.0 - alpha)), 0, 255).astype(np.uint8)

        cv2.imwrite(
            str(jpg_path),
            out,
            [cv2.IMWRITE_JPEG_QUALITY, 92, cv2.IMWRITE_JPEG_OPTIMIZE, 1],
        )
        total_bytes += jpg_path.stat().st_size
        st["pano_url"] = f"{raw_url}?v=4k"
        if (idx + 1) % 15 == 0 or idx + 1 == len(stations):
            print(f"  [{idx+1:2d}/{len(stations)}] {jpg_path.name} ({jpg_path.stat().st_size/1024:.0f} KB) | {time.time()-t0:.1f}s", flush=True)

    graph["resolution"] = [PANO_W, PANO_H]
    GRAPH_PATH.write_text(json.dumps(graph, indent=2), encoding="utf-8")
    print(f"DONE: {len(stations)} true-4K panos ({total_bytes/1e6:.1f} MB total) in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

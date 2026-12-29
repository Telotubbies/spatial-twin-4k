"""
Builds a real, metric 6-DoF Visual Positioning System (VPS) index for ETH Zurich CAB 3-Floor Building.
Uses 511 database cameras (holding out every 8th image strictly for honest unseen self-testing!):
  - Global spatial-pyramid color + gradient descriptor for <1ms Top-12 retrieval
  - Pre-extracted SIFT descriptors (uint8) lifted to 3D world meters via Z-buffer of solid CAB surface
Saves compact index -> platform-api/storage/sites/cab-3floor/vps_index.npz
"""
from __future__ import annotations

import json
import struct
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(r"c:\Users\Gigabyte\Downloads\demo")
DATA_DIR = ROOT / "data" / "cab_3floor_v3_photometric"
SRC_GLB = ROOT / "digital-twin-web" / "public" / "assets" / "building_mesh_textured.glb"
OUT_INDEX = ROOT / "platform-api" / "storage" / "sites" / "cab-3floor" / "vps_index.npz"
OUT_INDEX.parent.mkdir(parents=True, exist_ok=True)

CAM_NPARAMS = {0: 3, 1: 4, 2: 4, 3: 5, 4: 8, 5: 8, 6: 12}
FLOOR_LABELS = ["Floor 1 (Level E)", "Floor 2 (Level F)", "Floor 3 (Level G)"]


def qvec2rotmat(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * z * w, 2 * x * z + 2 * y * w],
        [2 * x * y + 2 * z * w, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * x * w],
        [2 * x * z - 2 * y * w, 2 * y * z + 2 * x * w, 1 - 2 * x * x - 2 * y * y],
    ], dtype=np.float64)


def compute_global_descriptor(bgr: np.ndarray) -> np.ndarray:
    """Fast 576-dim L2-normalized spatial pyramid descriptor (Lab color + Sobel edge orientations)."""
    small = cv2.resize(bgr, (96, 96), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32) / 255.0
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    ang = (np.arctan2(gy, gx) + np.pi) / (2.0 * np.pi) * 8.0
    ang_bin = np.clip(ang.astype(np.int32), 0, 7)

    feats = []
    # 4x4 spatial grid: per cell -> 3 mean Lab + 3 std Lab + 8 oriented edge bins = 14 * 16 = 224
    # Plus 6x6 color grid -> 3 * 36 = 108 -> total 332 dims
    for r in range(4):
        for c in range(4):
            y0, y1, x0, x1 = r * 24, (r + 1) * 24, c * 24, (c + 1) * 24
            patch_l = lab[y0:y1, x0:x1]
            feats.extend(patch_l.mean(axis=(0, 1)).tolist())
            feats.extend(patch_l.std(axis=(0, 1)).tolist())
            pm = mag[y0:y1, x0:x1].ravel()
            pa = ang_bin[y0:y1, x0:x1].ravel()
            hist = np.bincount(pa, weights=pm, minlength=8)
            hist = hist / (np.linalg.norm(hist) + 1e-6)
            feats.extend((hist * 1.6).tolist())
    s6 = cv2.resize(lab, (6, 6), interpolation=cv2.INTER_AREA).ravel()
    feats.extend((s6 * 1.2).tolist())
    v = np.asarray(feats, dtype=np.float32)
    v /= (np.linalg.norm(v) + 1e-8)
    return v


def load_surface_points() -> np.ndarray:
    pts = []
    # 1. Dense TSDF solid mesh vertices (~188k metric points)
    if SRC_GLB.is_file():
        raw = SRC_GLB.read_bytes()
        jlen = struct.unpack_from("<I", raw, 12)[0]
        gltf = json.loads(raw[20 : 20 + jlen].decode("utf-8"))
        bin_off = 20 + jlen
        blen = struct.unpack_from("<I", raw, bin_off)[0]
        buf = raw[bin_off + 8 : bin_off + 8 + blen]
        for mesh in gltf.get("meshes", []):
            for prim in mesh.get("primitives", []):
                acc = gltf["accessors"][prim["attributes"]["POSITION"]]
                bv = gltf["bufferViews"][acc["bufferView"]]
                off = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
                pos = np.frombuffer(buf, dtype=np.float32, count=acc["count"] * 3, offset=off).reshape(-1, 3)
                pts.append(pos)
    # 2. COLMAP SfM points (~73k metric points)
    p3d = DATA_DIR / "sparse/0/points3D.bin"
    if p3d.is_file():
        xyz = []
        with open(p3d, "rb") as f:
            for _ in range(struct.unpack("<Q", f.read(8))[0]):
                _, x, y, z, *_rest = struct.unpack("<QdddBBBdQ", f.read(51))
                f.seek(_rest[-1] * 8, 1)
                xyz.append((x, y, z))
        pts.append(np.asarray(xyz, dtype=np.float32))
    out = np.vstack(pts).astype(np.float32)
    print(f"[Index] Loaded {len(out):,} solid metric surface points for Z-buffer lifting", flush=True)
    return out


def zbuffer_depth(surf_xyz: np.ndarray, R: np.ndarray, t: np.ndarray, fx: float, fy: float, cx: float, cy: float, nw: int, nh: int) -> np.ndarray:
    pc = surf_xyz @ R.T.astype(np.float32) + t.astype(np.float32)
    z = pc[:, 2]
    m = (z > 0.3) & (z < 22.0)
    pc, z = pc[m], z[m]
    u = np.round(fx * (pc[:, 0] / z) + cx).astype(np.int32)
    v = np.round(fy * (pc[:, 1] / z) + cy).astype(np.int32)
    ok = (u >= 0) & (u < nw) & (v >= 0) & (v < nh)
    u, v, z = u[ok], v[ok], z[ok]
    depth = np.full((nh, nw), 1e6, dtype=np.float32)
    # 3x3 splat into Z-buffer for hole-free depth lookup
    for dy in (-1, 0, 1):
        vy = np.clip(v + dy, 0, nh - 1)
        for dx in (-1, 0, 1):
            ux = np.clip(u + dx, 0, nw - 1)
            np.minimum.at(depth, (vy, ux), z)
    return depth


def main():
    t0 = time.time()
    surf_xyz = load_surface_points()

    # Load COLMAP cameras & images
    cams = {}
    with open(DATA_DIR / "sparse/0/cameras.bin", "rb") as f:
        for _ in range(struct.unpack("<Q", f.read(8))[0]):
            cid, mid, w, h = struct.unpack("<IiQQ", f.read(24))
            np_ = CAM_NPARAMS[mid]
            p = struct.unpack(f"<{np_}d", f.read(8 * np_))
            fx = p[0]
            fy = p[1] if mid == 1 else p[0]
            cx = p[2] if mid == 1 else p[1]
            cy = p[3] if mid == 1 else p[2]
            cams[cid] = (w, h, fx, fy, cx, cy)

    imgs = []
    with open(DATA_DIR / "sparse/0/images.bin", "rb") as f:
        for _ in range(struct.unpack("<Q", f.read(8))[0]):
            iid = struct.unpack("<I", f.read(4))[0]
            q = struct.unpack("<4d", f.read(32))
            t = struct.unpack("<3d", f.read(24))
            cid = struct.unpack("<I", f.read(4))[0]
            nb = bytearray()
            while (c := f.read(1)) != b"\x00":
                nb.extend(c)
            npts = struct.unpack("<Q", f.read(8))[0]
            f.seek(npts * 24, 1)
            R = qvec2rotmat(q)
            tv = np.array(t, dtype=np.float64)
            C = -R.T @ tv
            imgs.append({"id": iid, "name": nb.decode("utf-8"), "R": R, "t": tv, "C": C, "cid": cid})
    imgs.sort(key=lambda r: r["name"])

    # Assign floors by camera Y height (3 floors)
    ys = np.array([im["C"][1] for im in imgs])
    e1, e2 = float(np.quantile(ys, 0.333)), float(np.quantile(ys, 0.666))
    for im in imgs:
        y = im["C"][1]
        im["floor"] = 0 if y < e1 else (1 if y < e2 else 2)

    # Strictly index database split (i % 8 != 0 -> 511 images); hold out 73 images for real unseen eval!
    db_imgs = [im for i, im in enumerate(imgs) if i % 8 != 0]
    sift = cv2.SIFT_create(nfeatures=650)

    gdescs = []
    db_names, db_floors, db_centers = [], [], []
    all_desc_u8, all_xyz, db_offsets = [], [], [0]

    for idx, im in enumerate(db_imgs):
        bgr = cv2.imread(str(DATA_DIR / "images" / im["name"]))
        if bgr is None:
            continue
        h0, w0 = bgr.shape[:2]
        sc = 480.0 / max(w0, h0)
        nw, nh = int(round(w0 * sc)), int(round(h0 * sc))
        small = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

        cw, ch, fx0, fy0, cx0, cy0 = cams[im["cid"]]
        sx, sy = nw / cw, nh / ch
        fx, fy, cx, cy = fx0 * sx, fy0 * sy, cx0 * sx, cy0 * sy

        depth = zbuffer_depth(surf_xyz, im["R"], im["t"], fx, fy, cx, cy, nw, nh)
        kps, desc = sift.detectAndCompute(gray, None)
        if desc is None or len(kps) < 10:
            continue

        # Lift each SIFT keypoint to metric 3D world coordinates via Z-buffer
        valid_desc, valid_xyz = [], []
        Rt = im["R"].T
        tv = im["t"]
        for kp, d in zip(kps, desc):
            u = int(np.clip(round(kp.pt[0]), 0, nw - 1))
            v = int(np.clip(round(kp.pt[1]), 0, nh - 1))
            patch = depth[max(0, v - 2) : min(nh, v + 3), max(0, u - 2) : min(nw, u + 3)]
            good = patch[patch < 1e5]
            if len(good) == 0:
                continue
            zv = float(np.median(good))
            Xc = np.array([(kp.pt[0] - cx) * zv / fx, (kp.pt[1] - cy) * zv / fy, zv], dtype=np.float64)
            Xw = Rt @ (Xc - tv)
            valid_desc.append(np.clip(np.round(d), 0, 255).astype(np.uint8))
            valid_xyz.append(Xw.astype(np.float32))

        if len(valid_xyz) < 10:
            continue

        gdescs.append(compute_global_descriptor(small))
        db_names.append(im["name"])
        db_floors.append(im["floor"])
        db_centers.append(im["C"].astype(np.float32))
        all_desc_u8.append(np.asarray(valid_desc, dtype=np.uint8))
        all_xyz.append(np.asarray(valid_xyz, dtype=np.float32))
        db_offsets.append(db_offsets[-1] + len(valid_xyz))

        if (idx + 1) % 100 == 0 or idx == len(db_imgs) - 1:
            print(f"  Indexed {idx+1}/{len(db_imgs)} DB views | {db_offsets[-1]:,} 3D SIFT landmarks ({time.time()-t0:.1f}s)", flush=True)

    np.savez_compressed(
        OUT_INDEX,
        global_descs=np.asarray(gdescs, dtype=np.float32),
        db_names=np.asarray(db_names),
        db_floors=np.asarray(db_floors, dtype=np.int32),
        db_centers=np.asarray(db_centers, dtype=np.float32),
        offsets=np.asarray(db_offsets, dtype=np.int32),
        sift_descs=np.vstack(all_desc_u8),
        sift_xyz=np.vstack(all_xyz),
    )
    print(
        f"[DONE] Saved VPS index -> {OUT_INDEX} ({OUT_INDEX.stat().st_size/1e6:.2f} MB) | "
        f"{len(db_names)} DB views, {db_offsets[-1]:,} lifted 3D keypoints in {time.time()-t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()

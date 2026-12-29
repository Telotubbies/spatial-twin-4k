"""
COLMAP binary I/O, LaMAR selective ZIP64 fetcher, and 3DGS PLY utilities
for the Multi-Floor Building Digital Twin pipeline.
"""
from __future__ import annotations

import json
import os
import struct
import subprocess
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

# COLMAP camera model id -> (name, num_params)
CAMERA_MODEL_IDS = {
    0: ("SIMPLE_PINHOLE", 3),
    1: ("PINHOLE", 4),
    2: ("SIMPLE_RADIAL", 4),
    3: ("RADIAL", 5),
    4: ("OPENCV", 8),
    5: ("OPENCV_FISHEYE", 8),
    6: ("FULL_OPENCV", 12),
    7: ("FOV", 5),
    8: ("SIMPLE_RADIAL_FISHEYE", 4),
    9: ("RADIAL_FISHEYE", 5),
    10: ("THIN_PRISM_FISHEYE", 12),
}


@dataclass
class Camera:
    id: int
    model_id: int
    model_name: str
    width: int
    height: int
    params: np.ndarray


@dataclass
class ImagePose:
    id: int
    qvec: np.ndarray  # (4,) w, x, y, z
    tvec: np.ndarray  # (3,)
    camera_id: int
    name: str
    # Optional 2D points (skipped during fast pose scan)
    xys: Optional[np.ndarray] = None
    point3D_ids: Optional[np.ndarray] = None

    @property
    def R(self) -> np.ndarray:
        return qvec2rotmat(self.qvec)

    @property
    def center(self) -> np.ndarray:
        return -self.R.T @ self.tvec

    @property
    def forward(self) -> np.ndarray:
        return self.R.T @ np.array([0.0, 0.0, 1.0])

    @property
    def up(self) -> np.ndarray:
        # In COLMAP camera coords, +Y is down, so -Y is up
        return self.R.T @ np.array([0.0, -1.0, 0.0])


def qvec2rotmat(qvec: np.ndarray) -> np.ndarray:
    w, x, y, z = qvec
    return np.array(
        [
            [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * z * w, 2 * x * z + 2 * y * w],
            [2 * x * y + 2 * z * w, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * x * w],
            [2 * x * z - 2 * y * w, 2 * y * z + 2 * x * w, 1 - 2 * x * x - 2 * y * y],
        ],
        dtype=np.float64,
    )


def rotmat2qvec(R: np.ndarray) -> np.ndarray:
    Rxx, Ryx, Rzx, Rxy, Ryy, Rzy, Rxz, Ryz, Rzz = R.flat
    K = (
        np.array(
            [
                [Rxx - Ryy - Rzz, 0, 0, 0],
                [Ryx + Rxy, Ryy - Rxx - Rzz, 0, 0],
                [Rzx + Rxz, Rzy + Ryz, Rzz - Rxx - Ryy, 0],
                [Ryz - Rzy, Rzx - Rxz, Rxy - Ryx, Rxx + Ryy + Rzz],
            ]
        )
        / 3.0
    )
    eigvals, eigvecs = np.linalg.eigh(K)
    qvec = eigvecs[[3, 0, 1, 2], np.argmax(eigvals)]
    if qvec[0] < 0:
        qvec *= -1
    return qvec


def read_cameras_binary(path: str | Path) -> Dict[int, Camera]:
    cameras: Dict[int, Camera] = {}
    with open(path, "rb") as f:
        num_cams = struct.unpack("<Q", f.read(8))[0]
        for _ in range(num_cams):
            cid, mid, w, h = struct.unpack("<IiQQ", f.read(24))
            mname, nparams = CAMERA_MODEL_IDS[mid]
            params = np.array(struct.unpack(f"<{nparams}d", f.read(8 * nparams)), dtype=np.float64)
            cameras[cid] = Camera(cid, mid, mname, w, h, params)
    return cameras


def write_cameras_binary(cameras: Dict[int, Camera], path: str | Path) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(cameras)))
        for cam in cameras.values():
            f.write(struct.pack("<IiQQ", cam.id, cam.model_id, cam.width, cam.height))
            f.write(struct.pack(f"<{len(cam.params)}d", *cam.params.tolist()))


def read_images_binary(path: str | Path, read_points2d: bool = False, keep_names: Optional[set] = None) -> Dict[int, ImagePose]:
    images: Dict[int, ImagePose] = {}
    with open(path, "rb") as f:
        num_imgs = struct.unpack("<Q", f.read(8))[0]
        for _ in range(num_imgs):
            iid = struct.unpack("<I", f.read(4))[0]
            qvec = np.array(struct.unpack("<4d", f.read(32)), dtype=np.float64)
            tvec = np.array(struct.unpack("<3d", f.read(24)), dtype=np.float64)
            cid = struct.unpack("<I", f.read(4))[0]
            name_bytes = bytearray()
            while True:
                ch = f.read(1)
                if ch == b"\x00":
                    break
                name_bytes.extend(ch)
            name = name_bytes.decode("utf-8")
            num_pts2d = struct.unpack("<Q", f.read(8))[0]
            if keep_names is not None and name not in keep_names:
                f.seek(num_pts2d * 24, 1)
                continue
            if read_points2d and num_pts2d > 0:
                raw = f.read(num_pts2d * 24)
                arr = np.frombuffer(raw, dtype=np.dtype([("x", "<f8"), ("y", "<f8"), ("pid", "<i8")]))
                xys = np.column_stack([arr["x"], arr["y"]])
                pids = arr["pid"].copy()
            else:
                f.seek(num_pts2d * 24, 1)
                xys, pids = None, None
            images[iid] = ImagePose(iid, qvec, tvec, cid, name, xys, pids)
    return images


def write_images_binary(images: Dict[int, ImagePose], path: str | Path) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(images)))
        for img in images.values():
            f.write(struct.pack("<I", img.id))
            f.write(struct.pack("<4d", *img.qvec.tolist()))
            f.write(struct.pack("<3d", *img.tvec.tolist()))
            f.write(struct.pack("<I", img.camera_id))
            f.write(img.name.encode("utf-8") + b"\x00")
            if img.xys is not None and img.point3D_ids is not None:
                n = len(img.point3D_ids)
                f.write(struct.pack("<Q", n))
                if n > 0:
                    rec = np.empty(n, dtype=np.dtype([("x", "<f8"), ("y", "<f8"), ("pid", "<i8")]))
                    rec["x"] = img.xys[:, 0]
                    rec["y"] = img.xys[:, 1]
                    rec["pid"] = img.point3D_ids
                    f.write(rec.tobytes())
            else:
                f.write(struct.pack("<Q", 0))


def read_points3d_binary_filtered(
    path: str | Path,
    keep_pids: Optional[set] = None,
    bbox_min: Optional[np.ndarray] = None,
    bbox_max: Optional[np.ndarray] = None,
    max_points: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fast streaming reader for COLMAP points3D.bin returning (pids, xyz, rgb)."""
    pids_list: List[int] = []
    xyz_list: List[Tuple[float, float, float]] = []
    rgb_list: List[Tuple[int, int, int]] = []
    with open(path, "rb") as f:
        num_pts = struct.unpack("<Q", f.read(8))[0]
        for _ in range(num_pts):
            pid, x, y, z, r, g, b, err, tlen = struct.unpack("<QdddBBBdQ", f.read(51))
            f.seek(tlen * 8, 1)
            if keep_pids is not None and pid not in keep_pids:
                continue
            if bbox_min is not None:
                if x < bbox_min[0] or y < bbox_min[1] or z < bbox_min[2]:
                    continue
            if bbox_max is not None:
                if x > bbox_max[0] or y > bbox_max[1] or z > bbox_max[2]:
                    continue
            pids_list.append(pid)
            xyz_list.append((x, y, z))
            rgb_list.append((r, g, b))
    pids = np.array(pids_list, dtype=np.uint64)
    xyz = np.array(xyz_list, dtype=np.float64) if xyz_list else np.zeros((0, 3), dtype=np.float64)
    rgb = np.array(rgb_list, dtype=np.uint8) if rgb_list else np.zeros((0, 3), dtype=np.uint8)
    if max_points is not None and len(pids) > max_points:
        idx = np.linspace(0, len(pids) - 1, max_points, dtype=int)
        pids, xyz, rgb = pids[idx], xyz[idx], rgb[idx]
    return pids, xyz, rgb


def write_points3d_binary(pids: np.ndarray, xyz: np.ndarray, rgb: np.ndarray, path: str | Path) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(pids)))
        for pid, (x, y, z), (r, g, b) in zip(pids, xyz, rgb):
            f.write(struct.pack("<QdddBBBdQ", int(pid), float(x), float(y), float(z), int(r), int(g), int(b), 0.5, 0))


def compute_gravity_alignment(up_vectors: np.ndarray) -> np.ndarray:
    """
    Compute 3x3 rotation matrix R_align that maps world points so that
    mean gravity UP vector aligns with Three.js +Y = [0, 1, 0].
    """
    up = np.mean(up_vectors, axis=0)
    up = up / np.linalg.norm(up)
    target = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    v = np.cross(up, target)
    s = np.linalg.norm(v)
    c = float(np.dot(up, target))
    if s < 1e-8:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]], dtype=np.float64)
    R = np.eye(3) + vx + (vx @ vx) * ((1.0 - c) / (s * s))
    return R


def download_lamar_images(
    image_names: List[str],
    out_images_dir: str | Path,
    cd_index_path: str | Path = "data/lamar_cab_raw/cab_cd_index.json",
    url: str = "https://cvg-data.inf.ethz.ch/lamar/colmap/CAB.zip",
    workers: int = 4,
    zip_prefix: str = "CAB/images/",
) -> List[str]:
    """Selectively download only the requested files from LaMAR CAB.zip via HTTP Range."""
    with open(cd_index_path, "r") as f:
        index = json.load(f)

    os.makedirs(out_images_dir, exist_ok=True)
    tasks = []
    skipped = 0
    for rel_name in image_names:
        zip_key = f"{zip_prefix}{rel_name}"
        out_path = os.path.join(out_images_dir, rel_name)
        if zip_key not in index:
            continue
        method, comp_sz, uncomp_sz, lho, fname_len = index[zip_key]
        if os.path.exists(out_path) and os.path.getsize(out_path) == uncomp_sz:
            skipped += 1
            continue
        tasks.append((rel_name, out_path, method, comp_sz, uncomp_sz, lho, fname_len))

    print(f"[download_lamar_images] total={len(image_names)}, cached={skipped}, to_download={len(tasks)}", flush=True)
    if not tasks:
        return image_names

    import threading
    import requests

    t0 = time.time()
    done = [0]
    total_bytes = [0]
    lock = threading.Lock()
    tls = threading.local()

    def _get_session():
        s = getattr(tls, "session", None)
        if s is None:
            s = requests.Session()
            s.headers.update({"User-Agent": "antigravity-3dgs/1.0"})
            tls.session = s
        return s

    def _fetch_one(item):
        rel_name, out_path, method, comp_sz, uncomp_sz, lho, fname_len = item
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        end_byte = lho + 30 + fname_len + 256 + comp_sz - 1
        for attempt in range(6):
            try:
                sess = _get_session()
                r = sess.get(url, headers={"Range": f"bytes={lho}-{end_byte}"}, timeout=(10, 25))
                if r.status_code in (200, 206) and len(r.content) >= 30 + comp_sz:
                    buf = r.content
                    lf_len, le_len = struct.unpack("<HH", buf[26:30])
                    payload = buf[30 + lf_len + le_len : 30 + lf_len + le_len + comp_sz]
                    data = zlib.decompress(payload, -15) if method == 8 else payload
                    with open(out_path, "wb") as f:
                        f.write(data)
                    with lock:
                        done[0] += 1
                        total_bytes[0] += len(data)
                        if done[0] % 40 == 0 or done[0] == len(tasks):
                            dt = max(time.time() - t0, 0.1)
                            print(
                                f"  downloaded {done[0]}/{len(tasks)} ({total_bytes[0]/1e6:.1f} MB, {total_bytes[0]/1e6/dt:.2f} MB/s)",
                                flush=True,
                            )
                    return rel_name
            except Exception:
                # Reset connection on timeout/stall
                try:
                    _get_session().close()
                except Exception:
                    pass
                tls.session = None
            time.sleep(0.8 * (attempt + 1))
        raise RuntimeError(f"Failed downloading {rel_name}")

    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(_fetch_one, tasks))
    return image_names

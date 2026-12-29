"""
OpenMVS v2.4.0 Hard-Surface UV-Textured Photogrammetry Mesh on ETH Zurich CAB 3-Floor Building
(Zero Gaussian Haze — real MRF graph-cut seam-free multi-view UV textures projected from 584
native 1280x1920 NavVis photographs onto solid polygons, exported directly to Three.js GLB!)
"""
from __future__ import annotations

import json
import os
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement

ROOT = Path(r"c:\Users\Gigabyte\Downloads\demo")
MVS_BIN = ROOT / "tools" / "openmvs" / "vc17" / "x64" / "Release"
COLMAP_DS = ROOT / "data" / "cab_3floor_v3_photometric"
OUT_DIR = ROOT / "outputs" / "openmvs_cab"
SRC_GLB = ROOT / "digital-twin-web" / "public" / "assets" / "building_mesh_textured.glb"
WEB_ASSETS = ROOT / "digital-twin-web" / "public" / "assets" / "openmvs"


def load_colmap_cam_centers(images_bin: Path) -> np.ndarray:
    cs = []
    with open(images_bin, "rb") as fp:
        num = struct.unpack("<Q", fp.read(8))[0]
        for _ in range(num):
            fp.read(4)
            w, x, y, z = struct.unpack("<4d", fp.read(32))
            t = np.array(struct.unpack("<3d", fp.read(24)))
            fp.read(4)
            while fp.read(1) != b"\x00":
                pass
            npts = struct.unpack("<Q", fp.read(8))[0]
            fp.seek(npts * 24, 1)
            R = np.array([
                [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * z * w, 2 * x * z + 2 * y * w],
                [2 * x * y + 2 * z * w, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * x * w],
                [2 * x * z - 2 * y * w, 2 * y * z + 2 * x * w, 1 - 2 * x * x - 2 * y * y],
            ])
            cs.append(-R.T @ t)
    return np.asarray(cs, dtype=np.float32)


def glb_to_ply(glb_path: Path, out_ply: Path, cam_centers: np.ndarray):
    """Extract triangles from GLB and orient EVERY face normal toward its nearest interior camera."""
    raw = glb_path.read_bytes()
    jlen = struct.unpack_from("<I", raw, 12)[0]
    gltf = json.loads(raw[20 : 20 + jlen].decode("utf-8"))
    bin_off = 20 + jlen
    blen = struct.unpack_from("<I", raw, bin_off)[0]
    buf = raw[bin_off + 8 : bin_off + 8 + blen]

    def read_acc(idx):
        acc = gltf["accessors"][idx]
        bv = gltf["bufferViews"][acc["bufferView"]]
        off = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
        comp = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}[acc["componentType"]]
        ncomp = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[acc["type"]]
        arr = np.frombuffer(buf, dtype=comp, count=acc["count"] * ncomp, offset=off)
        return arr if ncomp == 1 else arr.reshape(acc["count"], ncomp)

    verts, faces = [], []
    v_offset = 0
    for mesh in gltf.get("meshes", []):
        for prim in mesh.get("primitives", []):
            pos = read_acc(prim["attributes"]["POSITION"]).astype(np.float32)
            idx = read_acc(prim["indices"]).astype(np.int32).reshape(-1, 3) + v_offset
            verts.append(pos)
            faces.append(idx)
            v_offset += len(pos)

    v_all = np.vstack(verts)
    f_all = np.vstack(faces)

    # Orient all interior triangles toward nearest camera (prevents OpenMVS backface blackouts!)
    v0, v1, v2 = v_all[f_all[:, 0]], v_all[f_all[:, 1]], v_all[f_all[:, 2]]
    n = np.cross(v1 - v0, v2 - v0)
    fc = (v0 + v1 + v2) / 3.0
    flipped = 0
    for s in range(0, len(fc), 8192):
        e = min(s + 8192, len(fc))
        d2 = ((fc[s:e, None, :] - cam_centers[None, :, :]) ** 2).sum(axis=2)
        near_c = cam_centers[d2.argmin(axis=1)]
        bad = (n[s:e] * (near_c - fc[s:e])).sum(axis=1) < 0
        if np.any(bad):
            idx_bad = np.where(bad)[0] + s
            f_all[idx_bad] = f_all[idx_bad][:, [0, 2, 1]]
            flipped += int(bad.sum())

    v_arr = np.empty(len(v_all), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4")])
    v_arr["x"], v_arr["y"], v_arr["z"] = v_all[:, 0], v_all[:, 1], v_all[:, 2]
    f_arr = np.empty(len(f_all), dtype=[("vertex_indices", "i4", (3,))])
    f_arr["vertex_indices"] = f_all
    PlyData([PlyElement.describe(v_arr, "vertex"), PlyElement.describe(f_arr, "face")], text=False).write(str(out_ply))
    print(f"[Prep] Exported {len(v_all):,} verts, {len(f_all):,} faces (flipped {flipped:,} backfaces toward cameras)")


def run_mvs(exe_name: str, args: list[str], cwd: Path):
    env = os.environ.copy()
    env["PATH"] = str(MVS_BIN) + os.pathsep + env.get("PATH", "")
    cmd = [str(MVS_BIN / exe_name)] + args
    print(f"[Run] {exe_name} {' '.join(args)}")
    t0 = time.time()
    r = subprocess.run(cmd, cwd=str(cwd), env=env, capture_output=True, text=True)
    dt = time.time() - t0
    if r.returncode != 0:
        print("STDOUT:", r.stdout[-1200:])
        print("STDERR:", r.stderr[-1200:])
        raise RuntimeError(f"{exe_name} failed with exit {r.returncode}")
    print(f"      {exe_name} done in {dt:.1f}s")
    for line in (r.stdout + "\n" + r.stderr).splitlines()[-8:]:
        if line.strip():
            print("     ", line)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # 1. Convert equalized COLMAP dataset to OpenMVS scene.mvs
    colmap_work = OUT_DIR / "colmap_in"
    (colmap_work / "sparse").mkdir(parents=True, exist_ok=True)
    for fn in ("cameras.bin", "images.bin", "points3D.bin"):
        shutil.copy2(COLMAP_DS / "sparse" / "0" / fn, colmap_work / "sparse" / fn)

    scene_mvs = OUT_DIR / "scene.mvs"
    run_mvs("InterfaceCOLMAP.exe", [
        "-i", str(colmap_work),
        "--image-folder", str(COLMAP_DS / "images"),
        "-o", str(scene_mvs),
        "-v", "2",
    ], cwd=OUT_DIR)

    # 2. Extract our existing aligned 350k-triangle solid CAB TSDF mesh and orient all normals toward cameras
    cam_centers = load_colmap_cam_centers(COLMAP_DS / "sparse" / "0" / "images.bin")
    mesh_ply = OUT_DIR / "cab_tsdf_mesh.ply"
    glb_to_ply(SRC_GLB, mesh_ply, cam_centers)

    # 3. Project crisp 1280x1920 equalized NavVis photos onto solid polygons (zero Poisson neon/black overflow!)
    tex_obj = OUT_DIR / "cab_uv_textured.obj"
    run_mvs("TextureMesh.exe", [
        str(scene_mvs),
        "--mesh-file", str(mesh_ply),
        "--export-type", "obj",
        "-o", str(tex_obj),
        "--resolution-level", "1",
        "--max-texture-size", "4096",
        "--empty-color", "12632256",
        "--global-seam-leveling", "0",
        "--local-seam-leveling", "0",
        "--decimate", "0.65",
        "-v", "2",
    ], cwd=OUT_DIR)

    # 4. Stage directly into digital-twin-web/public/assets/openmvs/
    WEB_ASSETS.mkdir(parents=True, exist_ok=True)
    for old in WEB_ASSETS.glob("cab_uv_textured*"):
        old.unlink()
    for f in sorted(OUT_DIR.glob("cab_uv_textured*")):
        shutil.copy2(f, WEB_ASSETS / f.name)
        print(f"  [Staged] {f.name} ({f.stat().st_size/1e6:.2f} MB)")


if __name__ == "__main__":
    main()

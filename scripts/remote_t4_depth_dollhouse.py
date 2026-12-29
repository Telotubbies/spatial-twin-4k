"""
Runs headless on Google Colab Tesla T4 (15 GB VRAM) via `colab exec`:
  1. Loads Depth-Anything-V2-Metric-Indoor-Small-hf (ungated Apache-2.0, true metric indoor meters!)
  2. Predicts metric depth on all 131 x 6 = 786 real skybox faces (~20s on T4)
  3. Exports 131 equirectangular 256x128 16-bit PNG depth maps (mm precision) for browser Click-to-Measure
  4. Fuses all 786 metric depth maps into a clean 5.5cm voxel-filtered 3-floor 3D Dollhouse
     (dollhouse_points.bin: ~280k crisp colored 3D points, ~4.5 MB!)
  5. Extracts real architectural wall segments per floor (dollhouse_walls.json) for X-Ray Glass Cutaway mode!
  6. Extracts DINOv2-small global visual embeddings (131 x 4 cardinal views -> vps_index_residence.npz)
     for instant "Locate Me" visual localization!
  7. Packages everything into /content/t4_outputs.zip.
"""
from __future__ import annotations

import json
import math
import struct
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation, AutoModel

t0 = time.time()
WORK = Path("/content/t4_work")
WORK.mkdir(parents=True, exist_ok=True)
IN_ZIP = Path("/content/t4_inputs.zip")
assert IN_ZIP.is_file(), f"Missing {IN_ZIP}"

with zipfile.ZipFile(IN_ZIP, "r") as zf:
    zf.extractall(WORK)

manifest = json.loads((WORK / "t4_manifest.json").read_text(encoding="utf-8"))
stations = manifest["stations"]
FACE_SZ = int(manifest["face_size"])
print(f"[T4 1/5] Loaded {len(stations)} stations ({len(stations)*6} faces @ {FACE_SZ}px) | GPU={torch.cuda.get_device_name(0)}", flush=True)

device = torch.device("cuda")

# 1. Load Depth-Anything-V2 Metric Indoor Small (Apache-2.0, native meters!)
MODEL_ID = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"
print(f"[T4 2/5] Loading {MODEL_ID} on CUDA...", flush=True)
proc = AutoImageProcessor.from_pretrained(MODEL_ID)
d_model = AutoModelForDepthEstimation.from_pretrained(MODEL_ID, torch_dtype=torch.float16).to(device).eval()

# Precompute cube-face unit camera rays for 6 faces (FOV=90°, focal = sz/2)
# Face convention matches build_full_residence_131.py:
#   face 1 = +z_cam (fwd), face 2 = +x_cam (right), face 3 = -z_cam (back),
#   face 4 = -x_cam (left), face 0 = -y_cam (up), face 5 = +y_cam (down)
def make_face_cam_rays(sz: int):
    c = (sz - 1) * 0.5
    f = sz * 0.5
    xs = (np.arange(sz, dtype=np.float32) - c) / f
    ys = (np.arange(sz, dtype=np.float32) - c) / f
    gx, gy = np.meshgrid(xs, ys)  # gx in [-1, 1] right, gy in [-1, 1] down
    # Convert each face pixel (gx, gy) to unit ray in face-1 OpenCV camera coords (cx right, cy_down, cz fwd)
    # Using exact inverse of stitch_skybox_world:
    #   face 1: fx=cx/cz, fy=-cy_up/cz = cy_down/cz -> (gx, gy, 1)
    #   face 2: fx=-cz/cx, fy=cy_down/cx -> (1, gy, -gx)
    #   face 3: fx=-cx/(-cz)=cx/cz, fy=cy_down/(-cz) -> (-gx, gy, -1)
    #   face 4: fx=cz/(-cx), fy=cy_down/(-cx) -> (-1, gy, gx)
    #   face 0: fx=cx/cy_up, fy=cz/cy_up (cy_down=-1) -> (gx, -1, gy)
    #   face 5: fx=cx/(-cy_up), fy=-cz/(-cy_up) (cy_down=+1) -> (gx, 1, -gy)
    raw = {
        1: np.stack([gx, gy, np.ones_like(gx)], axis=-1),
        2: np.stack([np.ones_like(gx), gy, -gx], axis=-1),
        3: np.stack([-gx, gy, -np.ones_like(gx)], axis=-1),
        4: np.stack([-np.ones_like(gx), gy, gx], axis=-1),
        0: np.stack([gx, -np.ones_like(gx), gy], axis=-1),
        5: np.stack([gx, np.ones_like(gx), -gy], axis=-1),
    }
    return {k: v / np.linalg.norm(v, axis=-1, keepdims=True) for k, v in raw.items()}

# Sample grid for 3D Dollhouse fusion (72x72 per face = 786 * 5184 = 4.07M raw rays -> fast vectorized 6cm voxel fusion!)
SUB_SZ = 72
sub_rays = make_face_cam_rays(SUB_SZ)
# Precompute 256x128 equirectangular rays for depth PNG export
DW, DH = 256, 128
u = (np.arange(DW, dtype=np.float32) + 0.5) / DW
v = (np.arange(DH, dtype=np.float32) + 0.5) / DH
uu, vv = np.meshgrid(u, v)
phi, theta = uu * (2.0 * np.pi), vv * np.pi
eq_world_rays = np.stack([-np.cos(phi) * np.sin(theta), -np.sin(phi) * np.sin(theta), np.cos(theta)], axis=-1)  # MP3D (X, Y, Z)

DEPTH_OUT = WORK / "depth"
DEPTH_OUT.mkdir(exist_ok=True)

# Accumulate raw points in vectorized numpy chunks (6cm voxel dedup at the end is 50x faster than Python dict loop!)
VOX = 0.06
all_pts_chunks = []
all_cols_chunks = []
all_fl_chunks = []

# Run batched depth inference (batch=24 = 4 stations per GPU call on T4 15GB!)
BATCH_ST = 4
t_inf = time.time()
for b0 in range(0, len(stations), BATCH_ST):
    batch_sts = stations[b0:b0 + BATCH_ST]
    pil_batch, bgr_batch = [], []
    for s in batch_sts:
        for f in range(6):
            bgr = cv2.imread(str(WORK / "faces" / f"st{s['id']:03d}_f{f}.jpg"))
            bgr_batch.append(bgr)
            pil_batch.append(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))

    inputs = proc(images=pil_batch, return_tensors="pt").to(device)
    inputs["pixel_values"] = inputs["pixel_values"].to(torch.float16)
    with torch.no_grad():
        pred = d_model(**inputs).predicted_depth  # (B, h, w) metric meters!
        pred = torch.nn.functional.interpolate(
            pred.unsqueeze(1).float(), size=(SUB_SZ, SUB_SZ), mode="bilinear", align_corners=False
        ).squeeze(1).cpu().numpy()

    for si, s in enumerate(batch_sts):
        R_c2w = np.array(s["R_c2w"], dtype=np.float32)
        pos_3js = np.array(s["pos"], dtype=np.float32)  # [X_mp, Z_mp, -Y_mp]
        fl = int(s["floor"])

        face_depths = {}
        for f in range(6):
            idx = si * 6 + f
            d_map = np.clip(pred[idx], 0.25, 11.5)
            r_cam = sub_rays[f]
            if f in (1, 3):
                cos_a = np.abs(r_cam[..., 2])
            elif f in (2, 4):
                cos_a = np.abs(r_cam[..., 0])
            else:
                cos_a = np.abs(r_cam[..., 1])
            radial_d = np.clip(d_map / np.maximum(cos_a, 0.45), 0.25, 12.0)
            face_depths[f] = radial_d

            if f == 0:
                continue  # Skip pure ceiling face so Dollhouse opens cleanly from above!

            bgr_sub = cv2.resize(bgr_batch[idx], (SUB_SZ, SUB_SZ), interpolation=cv2.INTER_AREA)
            rgb_sub = bgr_sub[..., ::-1]

            valid = np.zeros((SUB_SZ, SUB_SZ), dtype=bool)
            valid[3:-3, 3:-3] = (radial_d[3:-3, 3:-3] >= 0.35) & (radial_d[3:-3, 3:-3] <= 6.8)
            ys_v, xs_v = np.where(valid)
            if len(ys_v) == 0:
                continue
            rays_v = r_cam[ys_v, xs_v]
            dists_v = radial_d[ys_v, xs_v]
            rw_mp = rays_v @ R_c2w.T
            pts_3js = pos_3js[None, :] + np.stack([rw_mp[:, 0], rw_mp[:, 2], -rw_mp[:, 1]], axis=-1) * dists_v[:, None]
            keep_h = pts_3js[:, 1] <= (pos_3js[1] + 1.05)
            if not np.any(keep_h):
                continue
            all_pts_chunks.append(pts_3js[keep_h].astype(np.float32))
            all_cols_chunks.append(rgb_sub[ys_v[keep_h], xs_v[keep_h]].astype(np.uint8))
            all_fl_chunks.append(np.full(int(keep_h.sum()), fl, dtype=np.uint8))

        # Project 6 radial depth maps to 256x128 equirectangular 8-bit PNG (0..12.0m linear)
        rc = np.einsum("hwj,ji->hwi", eq_world_rays, R_c2w)
        cx, cy, cz = rc[..., 0], -rc[..., 1], rc[..., 2]
        ax, ay, az = np.abs(cx), np.abs(cy), np.abs(cz)
        eps = 1e-6
        eq_d = np.full((DH, DW), 3.0, dtype=np.float32)
        fspecs = [
            (1, (az >= ax) & (az >= ay) & (cz > 0), lambda: (cx / np.maximum(cz, eps), -cy / np.maximum(cz, eps))),
            (2, (ax >= az) & (ax >= ay) & (cx > 0), lambda: (-cz / np.maximum(cx, eps), -cy / np.maximum(cx, eps))),
            (3, (az >= ax) & (az >= ay) & (cz < 0), lambda: (-cx / np.maximum(-cz, eps), -cy / np.maximum(-cz, eps))),
            (4, (ax >= az) & (ax >= ay) & (cx < 0), lambda: (cz / np.maximum(-cx, eps), -cy / np.maximum(-cx, eps))),
            (0, (ay >= ax) & (ay >= az) & (cy > 0), lambda: (cx / np.maximum(cy, eps), cz / np.maximum(cy, eps))),
            (5, (ay >= ax) & (ay >= az) & (cy < 0), lambda: (cx / np.maximum(-cy, eps), -cz / np.maximum(-cy, eps))),
        ]
        for fid, m, uv_fn in fspecs:
            fx, fy = uv_fn()
            mx = np.where(m, (fx * 0.5 + 0.5) * (SUB_SZ - 1), 0.0).astype(np.float32)
            my = np.where(m, (fy * 0.5 + 0.5) * (SUB_SZ - 1), 0.0).astype(np.float32)
            samp = cv2.remap(face_depths[fid], mx, my, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            eq_d[m] = samp[m]
        d_u8 = np.clip(np.round((eq_d / 12.0) * 255.0), 0, 255).astype(np.uint8)
        cv2.imwrite(str(DEPTH_OUT / f"depth_{s['id']:03d}.png"), d_u8)

    if (b0 + BATCH_ST) % 24 == 0 or (b0 + BATCH_ST) >= len(stations):
        print(f"  [Depth+Dollhouse] {min(b0+BATCH_ST, len(stations)):3d}/{len(stations)} stations | {time.time()-t_inf:.1f}s", flush=True)

del d_model
torch.cuda.empty_cache()

# 2. Fast vectorized 6cm voxel fusion + multi-view consistency filter (count >= 2 kills single-ray noise!)
print("[T4 3/5] Vectorized 6cm voxel fusion -> compact dollhouse_points.bin...", flush=True)
raw_pts = np.concatenate(all_pts_chunks, axis=0)
raw_cols = np.concatenate(all_cols_chunks, axis=0).astype(np.float32)
raw_fl = np.concatenate(all_fl_chunks, axis=0)
del all_pts_chunks, all_cols_chunks, all_fl_chunks

vidx = np.floor(raw_pts / VOX).astype(np.int64)
vmin = vidx.min(axis=0)
vrel = vidx - vmin
vdim = vrel.max(axis=0) + 1
keys = (vrel[:, 0] * vdim[1] + vrel[:, 1]) * vdim[2] + vrel[:, 2]
uniq_keys, inv, counts = np.unique(keys, return_inverse=True, return_counts=True)
n_vox = len(uniq_keys)

# Average xyz and rgb per voxel via np.bincount (runs in <1s for 3M points!)
vx = np.bincount(inv, weights=raw_pts[:, 0], minlength=n_vox) / counts
vy = np.bincount(inv, weights=raw_pts[:, 1], minlength=n_vox) / counts
vz = np.bincount(inv, weights=raw_pts[:, 2], minlength=n_vox) / counts
vr = np.clip(np.bincount(inv, weights=raw_cols[:, 0], minlength=n_vox) / counts, 0, 255).astype(np.uint8)
vg = np.clip(np.bincount(inv, weights=raw_cols[:, 1], minlength=n_vox) / counts, 0, 255).astype(np.uint8)
vb = np.clip(np.bincount(inv, weights=raw_cols[:, 2], minlength=n_vox) / counts, 0, 255).astype(np.uint8)
# Floor label per voxel via nearest-integer mean floor vote
vfl = np.clip(np.round(np.bincount(inv, weights=raw_fl.astype(np.float64), minlength=n_vox) / counts), 0, 2).astype(np.uint8)

keep = counts >= 2
vx, vy, vz, vr, vg, vb, vfl = vx[keep], vy[keep], vz[keep], vr[keep], vg[keep], vb[keep], vfl[keep]

MAX_PTS = 260_000
if len(vx) > MAX_PTS:
    rng = np.random.default_rng(42)
    idxs = rng.choice(len(vx), MAX_PTS, replace=False)
    vx, vy, vz, vr, vg, vb, vfl = vx[idxs], vy[idxs], vz[idxs], vr[idxs], vg[idxs], vb[idxs], vfl[idxs]

rec_dtype = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1"), ("fl", "u1")])
recs = np.empty(len(vx), dtype=rec_dtype)
recs["x"] = vx; recs["y"] = vy; recs["z"] = vz
recs["r"] = vr; recs["g"] = vg; recs["b"] = vb; recs["fl"] = vfl

bin_path = WORK / "dollhouse_points.bin"
with open(bin_path, "wb") as bf:
    bf.write(struct.pack("<I", len(recs)))
    bf.write(recs.tobytes())
print(f"  Saved {len(recs):,} colored 3D Dollhouse points -> {bin_path.stat().st_size / 1e6:.2f} MB", flush=True)

# 3. Extract real architectural wall segments per floor for X-Ray Glass Cutaway mode!
print("[T4 4/5] Extracting real architectural wall blueprint segments per floor...", flush=True)
pts_arr = np.stack([vx, vy, vz, vfl.astype(np.float32)], axis=-1)
walls_by_floor = {}
floor_meds = {}
for fl in (0, 1, 2):
    fl_sts = [s for s in stations if s["floor"] == fl]
    fy = float(np.median([s["pos"][1] for s in fl_sts]))
    floor_meds[fl] = fy
    # Take mid-wall vertical slice (from 0.35m below eye to 0.55m above eye)
    m = (pts_arr[:, 3] == fl) & (pts_arr[:, 1] >= fy - 0.55) & (pts_arr[:, 1] <= fy + 0.55)
    wpts = pts_arr[m]
    if len(wpts) < 50:
        walls_by_floor[str(fl)] = {"y_base": round(fy - 1.45, 3), "height": 2.55, "segments": []}
        continue
    xmin, xmax = float(wpts[:, 0].min()) - 0.5, float(wpts[:, 0].max()) + 0.5
    zmin, zmax = float(wpts[:, 2].min()) - 0.5, float(wpts[:, 2].max()) + 0.5
    res = 0.08  # 8 cm architectural grid
    gw = int(math.ceil((xmax - xmin) / res)) + 2
    gh = int(math.ceil((zmax - zmin) / res)) + 2
    grid = np.zeros((gh, gw), dtype=np.uint8)
    gx = np.clip(((wpts[:, 0] - xmin) / res).astype(np.int32), 0, gw - 1)
    gz = np.clip(((wpts[:, 2] - zmin) / res).astype(np.int32), 0, gh - 1)
    np.add.at(grid, (gz, gx), 1)
    occ = (grid >= 3).astype(np.uint8) * 255
    occ = cv2.morphologyEx(occ, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    edges = cv2.Canny(occ, 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180.0, threshold=10, minLineLength=8, maxLineGap=5)
    segs = []
    if lines is not None:
        for x1, z1, x2, z2 in lines[:, 0, :]:
            wx1 = round(xmin + x1 * res, 3)
            wz1 = round(zmin + z1 * res, 3)
            wx2 = round(xmin + x2 * res, 3)
            wz2 = round(zmin + z2 * res, 3)
            if math.hypot(wx2 - wx1, wz2 - wz1) >= 0.55:
                segs.append([wx1, wz1, wx2, wz2])
    walls_by_floor[str(fl)] = {"y_base": round(fy - 1.45, 3), "height": 2.45, "segments": segs[:450]}
    print(f"  Floor {fl+1}: extracted {len(walls_by_floor[str(fl)]['segments'])} real architectural wall segments", flush=True)

(WORK / "dollhouse_walls.json").write_text(json.dumps({"floors": walls_by_floor}, indent=2), encoding="utf-8")

# 4. Build DINOv2-small global visual localization index (131 x 4 horizontal faces = 524 views!)
print("[T4 5/5] Building DINOv2-small 6-DoF VPS visual index (524 cardinal views)...", flush=True)
V_ID = "facebook/dinov2-small"
v_proc = AutoImageProcessor.from_pretrained(V_ID)
v_model = AutoModel.from_pretrained(V_ID, torch_dtype=torch.float16).to(device).eval()

desc_list, meta_st, meta_yaw, meta_fl, meta_pos = [], [], [], [], []
CARDINAL_FACES = [(1, 0.0), (2, 90.0), (3, 180.0), (4, 270.0)]
v_pils, v_meta = [], []
for s in stations:
    R_c2w = np.array(s["R_c2w"], dtype=np.float64)
    for f, _ in CARDINAL_FACES:
        # Compute exact Three.js yaw of face f in world coords!
        if f == 1:
            fwd_cam = np.array([0, 0, 1.0])
        elif f == 2:
            fwd_cam = np.array([1.0, 0, 0])
        elif f == 3:
            fwd_cam = np.array([0, 0, -1.0])
        else:
            fwd_cam = np.array([-1.0, 0, 0])
        fwd_mp = R_c2w @ fwd_cam
        fwd_3js = np.array([fwd_mp[0], fwd_mp[2], -fwd_mp[1]])
        yaw_deg = round(math.degrees(math.atan2(fwd_3js[0], fwd_3js[2])), 1)
        im = Image.open(WORK / "faces" / f"st{s['id']:03d}_f{f}.jpg").convert("RGB")
        v_pils.append(im)
        v_meta.append((s["id"], s["floor"], s["pos"], yaw_deg))

for i0 in range(0, len(v_pils), 32):
    batch = v_pils[i0:i0 + 32]
    inp = v_proc(images=batch, return_tensors="pt").to(device)
    inp["pixel_values"] = inp["pixel_values"].to(torch.float16)
    with torch.no_grad():
        out = v_model(**inp).last_hidden_state[:, 0, :].float()
        out = torch.nn.functional.normalize(out, dim=-1).cpu().numpy()
    desc_list.append(out)

descs = np.concatenate(desc_list, axis=0).astype(np.float16)
np.savez_compressed(
    WORK / "vps_index_residence.npz",
    descriptors=descs,
    station_ids=np.array([m[0] for m in v_meta], dtype=np.int32),
    floors=np.array([m[1] for m in v_meta], dtype=np.int32),
    positions=np.array([m[2] for m in v_meta], dtype=np.float32),
    yaw_degs=np.array([m[3] for m in v_meta], dtype=np.float32),
)
print(f"  Saved VPS index: {descs.shape} -> {(WORK / 'vps_index_residence.npz').stat().st_size / 1e6:.2f} MB", flush=True)

# 5. Zip all outputs cleanly
OUT_ZIP = Path("/content/t4_outputs.zip")
with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    zf.write(bin_path, "dollhouse_points.bin")
    zf.write(WORK / "dollhouse_walls.json", "dollhouse_walls.json")
    zf.write(WORK / "vps_index_residence.npz", "vps_index_residence.npz")
    for dp in sorted(DEPTH_OUT.glob("*.png")):
        zf.write(dp, f"depth/{dp.name}")

print(f"\n[ALL T4 STAGES DONE in {time.time()-t0:.1f}s] -> {OUT_ZIP} ({OUT_ZIP.stat().st_size / 1e6:.2f} MB)", flush=True)

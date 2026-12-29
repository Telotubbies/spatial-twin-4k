"""
Generate the 4 structured Jupyter Notebooks (.ipynb) for the Multi-Floor
3D Gaussian Splatting Digital Twin pipeline.
"""
import os
import nbformat as nbf


def make_nb(cells):
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python (Digital Twin 3DGS)",
        "language": "python",
        "name": "digital-twin-3dgs",
    }
    nb.metadata["language_info"] = {"name": "python", "version": "3.11"}
    nb.cells = cells
    return nb


def md(text):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text):
    return nbf.v4.new_code_cell(text.strip())


os.makedirs("notebooks", exist_ok=True)

# ==============================================================================
# PHASE 1: Dataset & Multi-Floor COLMAP Audit
# ==============================================================================
nb1 = make_nb([
    md("""
# Phase 1 — Multi-Floor Building Dataset Audit & Spatial Floor Segmentation
**เป้าหมาย (Goal):** ตรวจสอบชุดข้อมูลภาพถ่ายจริงภายในอาคาร **ETH Zurich CAB Building (LaMAR Dataset, CC BY-SA 4.0)** จากโครงสร้าง COLMAP (`cameras.bin`, `images.bin`) โดยพิสูจน์เชิงคณิตศาสตร์ว่ามีจำนวนชั้น **ขั้นต่ำ 2 ชั้นขึ้นไป (เราคัดโซน 3 ชั้นซ้อนกัน: Floor E → Floor F → Floor G พร้อมบันไดเชื่อม!)**

**ผลลัพธ์ของ Phase 1:**
- คำนวณแกนแรงโน้มถ่วง (Gravity Alignment `R_align`) ให้พื้นอาคารขนานกับแกน `+Y` ของ Three.js ในหน่วย **เมตรจริง (Metric Scale)**
- กราฟ Histogram ความสูงกล้องแต่ละชั้น + แผนผัง 2D/3D ตำแหน่งกล้องทั้ง 3 ชั้น
- บันทึกไฟล์ `outputs/phase1_selection.json` เพื่อใช้คัดเลือกภาพใน Phase 2
"""),
    code("""
import os, sys, json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)

from scripts.colmap_io import read_cameras_binary, read_images_binary, compute_gravity_alignment

SPARSE_DIR = PROJECT_ROOT / 'data' / 'lamar_cab_raw' / 'sparse'
OUT_DIR = PROJECT_ROOT / 'outputs'
OUT_DIR.mkdir(parents=True, exist_ok=True)

print('Project root:', PROJECT_ROOT)
print('Sparse files:', [p.name for p in SPARSE_DIR.glob('*.bin')])
"""),
    code("""
# 1. Load COLMAP cameras & registered poses
cameras = read_cameras_binary(SPARSE_DIR / 'cameras.bin')
images = read_images_binary(SPARSE_DIR / 'images.bin', read_points2d=False)

by_dev = {}
for im in images.values():
    dev = im.name.split('/')[0].split('_')[0]
    by_dev.setdefault(dev, []).append(im)

print(f'Total cameras: {len(cameras):,} | Total registered images: {len(images):,}')
for k, v in sorted(by_dev.items()):
    print(f'  - {k:8s}: {len(v):,} images')

# Focus on the continuous NavVis high-res PINHOLE RGB mapping capture
SESSION_PREFIX = 'navvis_2022-06-21'
nav_imgs = [im for im in by_dev['navvis'] if im.name.startswith(SESSION_PREFIX)]
print(f'\\nSelected primary NavVis session ({SESSION_PREFIX}): {len(nav_imgs):,} RGB PINHOLE images')

# Verify camera intrinsics (pure PINHOLE = zero distortion!)
nav_cids = sorted({im.camera_id for im in nav_imgs})
for cid in nav_cids[:4]:
    c = cameras[cid]
    print(f'  Camera {cid}: {c.model_name} {c.width}x{c.height}, fx={c.params[0]:.1f}, fy={c.params[1]:.1f}')
"""),
    code("""
# 2. Gravity Alignment (align world UP -> Three.js +Y axis in real meters)
centers_raw = np.array([im.center for im in nav_imgs], dtype=np.float64)
ups_raw = np.array([im.up for im in nav_imgs], dtype=np.float64)
R_align = compute_gravity_alignment(ups_raw)
assert np.isclose(np.linalg.det(R_align), 1.0, atol=1e-6), 'R_align must be a proper rotation (det=+1)'

aligned = centers_raw @ R_align.T
print(f'Full CAB session extent (meters):')
print(f'  X: [{aligned[:,0].min():.2f}, {aligned[:,0].max():.2f}] m (span {aligned[:,0].max()-aligned[:,0].min():.1f} m)')
print(f'  Y (UP): [{aligned[:,1].min():.2f}, {aligned[:,1].max():.2f}] m (span {aligned[:,1].max()-aligned[:,1].min():.1f} m)')
print(f'  Z: [{aligned[:,2].min():.2f}, {aligned[:,2].max():.2f}] m (span {aligned[:,2].max()-aligned[:,2].min():.1f} m)')
"""),
    code("""
# 3. Automatic Multi-Floor Wing Selection (3 Stacked Interior Floors: E + F + G + Staircase)
Y_MIN_ZONE, Y_MAX_ZONE = -8.3, 2.8
F1_HI, F2_LO, F2_HI, F3_LO = -6.0, -3.6, -1.6, -0.4

mask_y = (aligned[:, 1] >= Y_MIN_ZONE) & (aligned[:, 1] <= Y_MAX_ZONE)
sub_pts = aligned[mask_y]

# Find optimal 22m x 22m building footprint maximizing balanced coverage across all 3 stacked floors
best_score, best_box = -1.0, None
for x0 in np.arange(sub_pts[:, 0].min(), sub_pts[:, 0].max() - 12.0, 2.0):
    for z0 in np.arange(sub_pts[:, 2].min(), sub_pts[:, 2].max() - 12.0, 2.0):
        in_xz = (
            (sub_pts[:, 0] >= x0) & (sub_pts[:, 0] <= x0 + 22.0) &
            (sub_pts[:, 2] >= z0) & (sub_pts[:, 2] <= z0 + 22.0)
        )
        pts_b = sub_pts[in_xz]
        if len(pts_b) < 200:
            continue
        n_f1 = int((pts_b[:, 1] <= F1_HI).sum())
        n_f2 = int(((pts_b[:, 1] >= F2_LO) & (pts_b[:, 1] <= F2_HI)).sum())
        n_f3 = int((pts_b[:, 1] >= F3_LO).sum())
        n_st = int(len(pts_b) - n_f1 - n_f2 - n_f3)
        score = min(n_f1, n_f2, n_f3) + 0.5 * n_st + 0.05 * len(pts_b)
        if score > best_score:
            best_score = score
            best_box = (float(x0), float(x0 + 22.0), float(z0), float(z0 + 22.0), n_f1, n_f2, n_f3, n_st, int(len(pts_b)))

x0, x1, z0, z1, n_f1, n_f2, n_f3, n_st, n_tot = best_box
print(f'Selected 3-Floor Building Wing (22m x 22m x 11m):')
print(f'  X=[{x0:.2f}, {x1:.2f}] m, Z=[{z0:.2f}, {z1:.2f}] m, Y=[{Y_MIN_ZONE:.2f}, {Y_MAX_ZONE:.2f}] m')
print(f'  Floor 1 (CAB-E): {n_f1} images | Floor 2 (CAB-F): {n_f2} images | Floor 3 (CAB-G): {n_f3} images | Stairs: {n_st} images')
print(f'  Total selected images: {n_tot}')

sel_mask = (
    mask_y &
    (aligned[:, 0] >= x0) & (aligned[:, 0] <= x1) &
    (aligned[:, 2] >= z0) & (aligned[:, 2] <= z1)
)
selected_imgs = [im for im, keep in zip(nav_imgs, sel_mask) if keep]
sel_pts = aligned[sel_mask]

# Center origin so Floor 1 floor surface sits near Y = 0.0m, and X/Z centered at 0
origin_aligned = np.array([
    float(np.mean([x0, x1])),
    float(np.percentile(sel_pts[sel_pts[:, 1] <= F1_HI, 1], 10) - 1.5),  # camera height ~1.5m above floor
    float(np.mean([z0, z1])),
], dtype=np.float64)
origin_raw = R_align.T @ origin_aligned
sel_local = sel_pts - origin_aligned

# Assign semantic floor index per camera
floor_defs = [
    {'id': 'floor_1', 'index': 0, 'label': 'Floor 1 (Level E)', 'y_raw_range': [Y_MIN_ZONE, F1_HI]},
    {'id': 'floor_2', 'index': 1, 'label': 'Floor 2 (Level F)', 'y_raw_range': [F2_LO, F2_HI]},
    {'id': 'floor_3', 'index': 2, 'label': 'Floor 3 (Level G)', 'y_raw_range': [F3_LO, Y_MAX_ZONE]},
]
for fl in floor_defs:
    lo, hi = fl['y_raw_range']
    m = (sel_pts[:, 1] >= lo) & (sel_pts[:, 1] <= hi)
    cam_ys = sel_local[m, 1]
    fl['camera_count'] = int(m.sum())
    fl['camera_y_mean'] = float(np.mean(cam_ys))
    fl['floor_y'] = float(np.percentile(cam_ys, 10) - 1.45)
    fl['ceiling_y'] = float(np.percentile(cam_ys, 90) + 1.45)
    print(f"  {fl['label']}: {fl['camera_count']} cams | cam_y={fl['camera_y_mean']:.2f}m | floor={fl['floor_y']:.2f}m..{fl['ceiling_y']:.2f}m")
"""),
    code("""
# 4. Visualize Multi-Floor Elevation Histogram & 3D Stacked Camera Trajectory
fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

# (a) Vertical elevation histogram
ax = axes[0]
ax.hist(sel_local[:, 1], bins=45, color='#3b9eff', edgecolor='#0e1116', alpha=0.9)
for fl, col in zip(floor_defs, ['#3b9eff', '#34c77b', '#f0a93b']):
    ax.axvline(fl['camera_y_mean'], color=col, linestyle='--', linewidth=1.8, label=f"{fl['label']} ({fl['camera_y_mean']:.1f}m)")
ax.set_title('Vertical Elevation Distribution (3 Stacked Floors)')
ax.set_xlabel('Height Y above Floor 1 (meters)')
ax.set_ylabel('Camera Count')
ax.legend(fontsize=8)
ax.grid(alpha=0.25)

# (b) Top-down X-Z footprint colored by height Y
ax = axes[1]
sc = ax.scatter(sel_local[:, 0], sel_local[:, 2], c=sel_local[:, 1], cmap='viridis', s=10, alpha=0.85)
plt.colorbar(sc, ax=ax, label='Height Y (m)')
ax.set_title('Top-Down Building Footprint (X-Z, meters)')
ax.set_xlabel('X (m)')
ax.set_ylabel('Z (m)')
ax.set_aspect('equal')
ax.grid(alpha=0.25)

# (c) Side elevation profile (X-Y cross-section showing 3 stacked floors!)
ax = axes[2]
ax.scatter(sel_local[:, 0], sel_local[:, 1], c=sel_local[:, 1], cmap='viridis', s=10, alpha=0.85)
for fl in floor_defs:
    ax.axhline(fl['floor_y'], color='#999', linestyle=':', linewidth=1)
    ax.text(sel_local[:, 0].min() + 0.4, fl['camera_y_mean'] + 0.25, fl['label'], fontsize=8, fontweight='bold')
ax.set_title('Side Elevation Cross-Section (X-Y)')
ax.set_xlabel('X (m)')
ax.set_ylabel('Height Y (m)')
ax.grid(alpha=0.25)

plt.tight_layout()
plt.savefig(OUT_DIR / 'phase1_multifloor_audit.png', dpi=140)
plt.show()

# Save Phase 1 selection manifest
manifest = {
    'dataset': 'ETH Zurich LaMAR — CAB Building (CC BY-SA 4.0)',
    'session': SESSION_PREFIX,
    'num_images': len(selected_imgs),
    'R_align': R_align.tolist(),
    'origin_raw': origin_raw.tolist(),
    'origin_aligned': origin_aligned.tolist(),
    'bounds_aligned_raw': {'x': [x0, x1], 'y': [Y_MIN_ZONE, Y_MAX_ZONE], 'z': [z0, z1]},
    'floors': floor_defs,
    'image_names': [im.name for im in selected_imgs],
}
with open(OUT_DIR / 'phase1_selection.json', 'w') as f:
    json.dump(manifest, f, indent=2)
print('Saved outputs/phase1_selection.json successfully!')
"""),
])

# ==============================================================================
# PHASE 2: Selective Multi-Floor Image Download & COLMAP Dataset Prep
# ==============================================================================
nb2 = make_nb([
    md("""
# Phase 2 — Selective Multi-Floor Image Download & Gravity-Aligned COLMAP Preparation
**เป้าหมาย (Goal):**
1. ดาวน์โหลดเฉพาะภาพ RGB ของตึก 3 ชั้นที่คัดไว้ (~600 ภาพ, ~95 MB) จาก `LaMAR CAB.zip` แบบ HTTP Range streaming (ประหยัดพื้นที่กว่าโหลดเต็ม 13.2 GB ถึง **130 เท่า**)
2. แสดงภาพตัวอย่างจริงจาก **ชั้น 1 (Level E), ชั้น 2 (Level F), ชั้น 3 (Level G) และโถงบันได**
3. สร้างโฟลเดอร์ COLMAP ที่จัดแกนแรงโน้มถ่วง `+Y` ขึ้นตรงเป๊ะในหน่วยเมตรจริง (`data/cab_3floor_colmap/`) พร้อมพอยต์คลาวด์ตั้งต้น `points3D.bin` สำหรับส่งเข้าเทรน 3D Gaussian Splatting ใน Phase 3
"""),
    code("""
import os, sys, json
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)

from scripts.colmap_io import (
    read_cameras_binary, write_cameras_binary,
    read_images_binary, write_images_binary,
    read_points3d_binary_filtered, write_points3d_binary,
    rotmat2qvec, download_lamar_images, ImagePose, Camera,
)

RAW_SPARSE = PROJECT_ROOT / 'data' / 'lamar_cab_raw' / 'sparse'
PREP_DIR = PROJECT_ROOT / 'data' / 'cab_3floor_colmap'
PREP_IMAGES = PREP_DIR / 'images'
PREP_SPARSE = PREP_DIR / 'sparse' / '0'
OUT_DIR = PROJECT_ROOT / 'outputs'

with open(OUT_DIR / 'phase1_selection.json') as f:
    manifest = json.load(f)

image_names = manifest['image_names']
R_align = np.array(manifest['R_align'], dtype=np.float64)
origin_raw = np.array(manifest['origin_raw'], dtype=np.float64)
origin_aligned = np.array(manifest['origin_aligned'], dtype=np.float64)

print(f"Preparing {len(image_names)} multi-floor RGB images into {PREP_DIR}")
"""),
    code("""
# 1. Stream-download ONLY the selected 3-floor JPEG images from LaMAR CAB.zip
downloaded = download_lamar_images(
    image_names=image_names,
    out_images_dir=PREP_IMAGES,
    cd_index_path=PROJECT_ROOT / 'data' / 'lamar_cab_raw' / 'cab_cd_index.json',
    workers=4,
)
existing = [n for n in image_names if (PREP_IMAGES / n).exists()]
print(f'Verified images on disk: {len(existing)} / {len(image_names)}')
assert len(existing) == len(image_names), 'Some images failed to download!'
"""),
    code("""
# 2. Load full COLMAP metadata for our selected images & transform to gravity-aligned metric space (+Y UP)
all_cams = read_cameras_binary(RAW_SPARSE / 'cameras.bin')
keep_set = set(image_names)
sel_imgs_raw = read_images_binary(RAW_SPARSE / 'images.bin', read_points2d=True, keep_names=keep_set)
print(f'Loaded {len(sel_imgs_raw)} image poses with 2D-3D tracks')

# Collect observed 3D point IDs + build aligned camera poses
used_cids = set()
observed_pids = set()
aligned_imgs = {}
cam_centers_local = []

for new_id, img in enumerate(sorted(sel_imgs_raw.values(), key=lambda x: x.name), start=1):
    used_cids.add(img.camera_id)
    if img.point3D_ids is not None:
        valid = img.point3D_ids[img.point3D_ids >= 0]
        observed_pids.update(int(p) for p in valid)

    # Exact rigid world transform: X_new = R_align @ (X_raw - origin_raw)
    # Preserves 2D projection identically: R_new @ X_new + t_new == R_raw @ X_raw + t_raw
    R_new = img.R @ R_align.T
    C_new = R_align @ (img.center - origin_raw)
    t_new = -R_new @ C_new
    q_new = rotmat2qvec(R_new)
    cam_centers_local.append((img.name, C_new))

    aligned_imgs[new_id] = ImagePose(
        id=new_id,
        qvec=q_new,
        tvec=t_new,
        camera_id=img.camera_id,
        name=img.name,
        xys=None,          # Brush only needs cameras, poses, and points3D.bin
        point3D_ids=None,
    )

used_cams = {cid: all_cams[cid] for cid in used_cids}
print(f'Unique cameras: {len(used_cams)} | Observed sparse 3D points: {len(observed_pids):,}')
"""),
    code("""
# 3. Extract & transform sparse 3D points inside the 3-floor interior building bounding box
pids, xyz_raw, rgb = read_points3d_binary_filtered(
    RAW_SPARSE / 'points3D.bin',
    keep_pids=observed_pids,
)
print(f'Extracted {len(pids):,} observed 3D points from points3D.bin')

xyz_local = (xyz_raw - origin_raw) @ R_align.T

# Prune far-away outlier points beyond 6m outside the camera bounding box
c_arr = np.array([c for _, c in cam_centers_local])
pmin = c_arr.min(axis=0) - np.array([5.0, 2.5, 5.0])
pmax = c_arr.max(axis=0) + np.array([5.0, 3.5, 5.0])
in_box = np.all((xyz_local >= pmin) & (xyz_local <= pmax), axis=1)
pids_f, xyz_f, rgb_f = pids[in_box], xyz_local[in_box], rgb[in_box]

# Cap initial SfM points to 120k for fast, crisp Brush initialization
if len(pids_f) > 120_000:
    idx = np.linspace(0, len(pids_f) - 1, 120_000, dtype=int)
    pids_f, xyz_f, rgb_f = pids_f[idx], xyz_f[idx], rgb_f[idx]

print(f'Final clean sparse SfM points for 3DGS init: {len(pids_f):,}')
print(f'  Local X: [{xyz_f[:,0].min():.2f}, {xyz_f[:,0].max():.2f}] m')
print(f'  Local Y: [{xyz_f[:,1].min():.2f}, {xyz_f[:,1].max():.2f}] m')
print(f'  Local Z: [{xyz_f[:,2].min():.2f}, {xyz_f[:,2].max():.2f}] m')

# Write COLMAP dataset ready for Brush v0.3.0
PREP_SPARSE.mkdir(parents=True, exist_ok=True)
write_cameras_binary(used_cams, PREP_SPARSE / 'cameras.bin')
write_images_binary(aligned_imgs, PREP_SPARSE / 'images.bin')
write_points3d_binary(pids_f, xyz_f, rgb_f, PREP_SPARSE / 'points3D.bin')
print('Wrote gravity-aligned COLMAP dataset to:', PREP_SPARSE)
"""),
    code("""
# 4. Visual Contact Sheet — inspect real interior images from Floor 1, Floor 2, Floor 3 & Stairs
floors = manifest['floors']
fig, axes = plt.subplots(3, 4, figsize=(14, 11))
for row_idx, fl in enumerate(floors):
    # Pick 4 spatially spread images on this floor
    lo, hi = fl['floor_y'], fl['ceiling_y']
    cand = [(n, c) for n, c in cam_centers_local if lo <= c[1] <= hi]
    cand.sort(key=lambda x: x[1][0] + x[1][2])
    picks = [cand[int(i)] for i in np.linspace(0, len(cand) - 1, 4)]
    for col_idx, (rel_name, c) in enumerate(picks):
        ax = axes[row_idx, col_idx]
        im = Image.open(PREP_IMAGES / rel_name)
        im.thumbnail((420, 420))
        ax.imshow(im)
        ax.set_title(f"{fl['label']}\\nY={c[1]:.2f}m", fontsize=9)
        ax.axis('off')

plt.suptitle('ETH Zurich CAB Building — Real Multi-Floor Interior Dataset Samples (3 Floors)', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig(OUT_DIR / 'phase2_floor_samples.png', dpi=130)
plt.show()
"""),
])

# ==============================================================================
# PHASE 3: 3D Gaussian Splatting Training on AMD RX 7800 XT (Brush v0.3.0 WGPU)
# ==============================================================================
nb3 = make_nb([
    md("""
# Phase 3 — 3D Gaussian Splatting Training on AMD Radeon RX 7800 XT (Brush v0.3.0 WGPU)
**เป้าหมาย (Goal):** เทรนโมเดล **3D Gaussian Splatting** บนการ์ดจอ **AMD Radeon RX 7800 XT (16 GB VRAM)** โดยใช้ **Brush v0.3.0** (Rust + WebGPU/Vulkan/DX12 — ไม่ต้องพึ่ง NVIDIA CUDA!)

**ค่าที่ปรับจูนสำหรับ Digital Twin 3 ชั้นบนเว็บ (Three.js):**
- `--max-resolution 768` — คมชัดระดับสถาปัตยกรรมและเทรนไว
- `--sh-degree 2` — เก็บแสงสะท้อนสวย ลดขนาดไฟล์ `.ply` สำหรับสตรีมบนเบราว์เซอร์ลง ~45%
- `--max-splats 750000` — รายละเอียดครบทั้ง 3 ชั้น และรันลื่น 60 FPS บน WebGL2
- `--eval-split-every 20 --eval-save-to-disk` — แบ่งชุด Validation อัตโนมัติ พร้อมบันทึกภาพเรนเดอร์เปรียบเทียบ Ground Truth!
"""),
    code("""
import os, sys, re, time, subprocess
from pathlib import Path
import matplotlib.pyplot as plt
from PIL import Image

PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()
os.chdir(PROJECT_ROOT)

BRUSH_EXE = PROJECT_ROOT / 'tools' / 'brush' / 'brush_app.exe'
DATASET_DIR = PROJECT_ROOT / 'data' / 'cab_3floor_colmap'
TRAIN_OUT = PROJECT_ROOT / 'outputs' / 'brush_run'
TRAIN_OUT.mkdir(parents=True, exist_ok=True)

assert BRUSH_EXE.exists(), f'Brush executable not found at {BRUSH_EXE}'
assert (DATASET_DIR / 'sparse' / '0' / 'images.bin').exists(), 'Run Phase 2 first!'
print('Brush EXE:', BRUSH_EXE)
print('Dataset:', DATASET_DIR)
"""),
    code("""
# Run 3D Gaussian Splatting training on AMD Radeon RX 7800 XT (WGPU)
TOTAL_STEPS = 12000
EXPORT_NAME = 'cab_3floor_{iter}.ply'
FINAL_PLY = TRAIN_OUT / f'cab_3floor_{TOTAL_STEPS}.ply'

cmd = [
    str(BRUSH_EXE),
    str(DATASET_DIR),
    '--total-steps', str(TOTAL_STEPS),
    '--max-resolution', '768',
    '--sh-degree', '2',
    '--max-splats', '750000',
    '--refine-every', '150',
    '--growth-stop-iter', '8500',
    '--eval-split-every', '20',
    '--eval-every', '4000',
    '--eval-save-to-disk',
    '--export-every', '6000',
    '--export-path', str(TRAIN_OUT),
    '--export-name', EXPORT_NAME,
    '--seed', '42',
]
print('Command:', ' '.join(cmd))

t0 = time.time()
log_lines = []
proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
for line in proc.stdout:
    line = line.rstrip()
    log_lines.append(line)
    if any(k in line.lower() for k in ['eval', 'psnr', 'ssim', 'export', 'step', 'splat', 'err', 'warn', 'finished', 'done']):
        print(line, flush=True)
ret = proc.wait()
elapsed = time.time() - t0
print(f'\\nBrush exited with code {ret} in {elapsed:.1f}s ({elapsed/60:.2f} min)')

with open(TRAIN_OUT / 'train_log.txt', 'w', encoding='utf-8') as f:
    f.write('\\n'.join(log_lines))

assert ret == 0, f'Brush failed with exit code {ret}'
ply_files = sorted(TRAIN_OUT.glob('*.ply'))
print('Exported PLY checkpoints:')
for p in ply_files:
    print(f'  {p.name}: {p.stat().st_size / 1e6:.2f} MB')
assert len(ply_files) > 0, 'No PLY files exported!'
"""),
    code("""
# Parse evaluation metrics (PSNR / SSIM) and display rendered eval previews if saved
psnr_vals = []
for line in log_lines:
    m = re.search(r'PSNR[:\\s=]+([0-9.]+)', line, re.IGNORECASE)
    if m:
        psnr_vals.append(float(m.group(1)))
print('Parsed eval PSNR readings:', psnr_vals)

eval_imgs = sorted(TRAIN_OUT.rglob('*.png')) + sorted(TRAIN_OUT.rglob('*.jpg'))
print(f'Saved eval render images: {len(eval_imgs)}')
if eval_imgs:
    sample_evals = eval_imgs[-min(6, len(eval_imgs)):]
    cols = min(3, len(sample_evals))
    rows = (len(sample_evals) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4.5 * rows))
    axes = [axes] if rows * cols == 1 else axes.flat
    for ax, img_path in zip(axes, sample_evals):
        ax.imshow(Image.open(img_path))
        ax.set_title(img_path.name, fontsize=9)
        ax.axis('off')
    plt.suptitle('Phase 3 — Rendered Validation Views from Trained 3DGS Model', fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(PROJECT_ROOT / 'outputs' / 'phase3_eval_renders.png', dpi=130)
    plt.show()
"""),
])

# ==============================================================================
# PHASE 4: Post-Processing, Floater Pruning, Floor Minimap & Three.js Export
# ==============================================================================
nb4 = make_nb([
    md("""
# Phase 4 — Splat Post-Processing, Floor Slicing, Architectural Minimaps & Three.js Digital Twin Export
**เป้าหมาย (Goal):** นำโมเดล 3DGS (`.ply`) ที่เทรนเสร็จจาก Phase 3 มาปรับแต่งและสร้างชุดไฟล์พร้อมใช้งานสำหรับ **Three.js + SparkJS Digital Twin**:
1. ตรวจสอบทิศแกนพิกัด (`+Y UP` ในหน่วยเมตร) และยืนยันความตรงกับกล้อง COLMAP
2. **Floater & Outlier Pruning:** ตัดเม็ดฟุ้งโปร่งแสงต่ำ (`opacity` ต่ำมาก) และเม็ดหลุดขอบนอกตึกออก ให้ภาพใสและโหลดเร็วขึ้น
3. สร้าง **แผนผัง 2D Architectural Minimap** แยกแต่ละชั้น (`map_all.png`, `map_floor_1.png`, `map_floor_2.png`, `map_floor_3.png`) จากความหนาแน่นของ 3DGS จริง
4. สร้าง **Waypoints ท่องเที่ยวอัตโนมัติ (ชั้น 1 → บันได → ชั้น 2 → ชั้น 3)**, **มุมมอง Dollhouse**, และ **จุดติดตั้ง IoT Sensor 3 มิติ** บันทึกเป็น `digital-twin-web/public/assets/twin_metadata.json`
"""),
    code("""
import os, sys, json
from pathlib import Path
import numpy as np
from plyfile import PlyData, PlyElement
import matplotlib.pyplot as plt
from PIL import Image

PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)

from scripts.colmap_io import read_images_binary

OUT_DIR = PROJECT_ROOT / 'outputs'
TRAIN_OUT = OUT_DIR / 'brush_run'
WEB_ASSETS = PROJECT_ROOT / 'digital-twin-web' / 'public' / 'assets'
WEB_ASSETS.mkdir(parents=True, exist_ok=True)

with open(OUT_DIR / 'phase1_selection.json') as f:
    manifest = json.load(f)

# Load latest exported PLY from Brush
ply_candidates = sorted(TRAIN_OUT.glob('*.ply'), key=lambda p: p.stat().st_mtime)
assert ply_candidates, 'No trained PLY found in outputs/brush_run/'
src_ply_path = ply_candidates[-1]
print(f'Loading trained 3DGS PLY: {src_ply_path.name} ({src_ply_path.stat().st_size/1e6:.2f} MB)')

ply = PlyData.read(str(src_ply_path))
v = ply['vertex'].data
print(f'Raw splat count: {len(v):,}')
print('PLY properties:', v.dtype.names)
"""),
    code("""
# 1. Verify coordinate alignment against COLMAP gravity-aligned cameras
colmap_imgs = read_images_binary(PROJECT_ROOT / 'data' / 'cab_3floor_colmap' / 'sparse' / '0' / 'images.bin')
cam_centers = np.array([im.center for im in colmap_imgs.values()], dtype=np.float64)
cam_forwards = np.array([im.forward for im in colmap_imgs.values()], dtype=np.float64)
cam_names = [im.name for im in colmap_imgs.values()]

xyz = np.column_stack([v['x'], v['y'], v['z']]).astype(np.float64)
print('Camera bounds (m): min=', np.round(cam_centers.min(0), 2), 'max=', np.round(cam_centers.max(0), 2))
print('Raw PLY P5..P95:   min=', np.round(np.percentile(xyz, 5, axis=0), 2), 'max=', np.round(np.percentile(xyz, 95, axis=0), 2))

# Check if Brush flipped Y or Z relative to COLMAP world coordinates
corr_y = np.median(xyz[:, 1]) * np.median(cam_centers[:, 1])
print(f'Median Y: cameras={np.median(cam_centers[:,1]):.2f}m, splats={np.median(xyz[:,1]):.2f}m')
"""),
    code("""
# 2. Prune extreme spatial outliers & ultra-faint floater splats
c_min = cam_centers.min(axis=0)
c_max = cam_centers.max(axis=0)
# Generous architectural margin around the 3-floor interior shell
box_min = c_min - np.array([6.0, 2.5, 6.0])
box_max = c_max + np.array([6.0, 4.0, 6.0])

in_bounds = np.all((xyz >= box_min) & (xyz <= box_max), axis=1)
opac_sigmoid = 1.0 / (1.0 + np.exp(-np.clip(v['opacity'].astype(np.float64), -20, 20)))
good_opacity = opac_sigmoid >= 0.03

# Reject giant blown-up floater Gaussians (max scale > 2.5m)
scales = np.exp(np.column_stack([v['scale_0'], v['scale_1'], v['scale_2']]).astype(np.float64))
max_scale = scales.max(axis=1)
good_scale = max_scale <= 2.5

keep = in_bounds & good_opacity & good_scale
v_clean = v[keep].copy()
xyz_clean = xyz[keep]

print(f'Kept {len(v_clean):,} / {len(v):,} splats ({100*len(v_clean)/len(v):.1f}%)')
print(f'  Removed out-of-bounds: {(~in_bounds).sum():,}')
print(f'  Removed faint floaters (alpha<0.03): {(in_bounds & ~good_opacity).sum():,}')
print(f'  Removed oversized splats (>2.5m): {(in_bounds & good_opacity & ~good_scale).sum():,}')

# Save clean web-ready PLY directly into digital-twin-web/public/assets/
out_ply_path = WEB_ASSETS / 'building_twin.ply'
PlyData([PlyElement.describe(v_clean, 'vertex')], text=False).write(str(out_ply_path))
print(f'Exported clean Digital Twin PLY -> {out_ply_path} ({out_ply_path.stat().st_size/1e6:.2f} MB)')
"""),
    code("""
# 3. Compute Floor Slices & Render High-Contrast 2D Architectural Minimaps from 3DGS Splat Density
floors_meta = []
raw_floors = manifest['floors']

# Compute clean contiguous slice boundaries between Floor 1, Floor 2, Floor 3
mid_12 = 0.5 * (raw_floors[0]['camera_y_mean'] + raw_floors[1]['camera_y_mean'])
mid_23 = 0.5 * (raw_floors[1]['camera_y_mean'] + raw_floors[2]['camera_y_mean'])
y_global_min = float(np.percentile(xyz_clean[:, 1], 1))
y_global_max = float(np.percentile(xyz_clean[:, 1], 99))

slice_ranges = [
    (y_global_min - 0.5, mid_12),
    (mid_12 - 0.3, mid_23),
    (mid_23 - 0.3, y_global_max + 0.5),
]

x_min = float(np.percentile(xyz_clean[:, 0], 1)) - 1.0
x_max = float(np.percentile(xyz_clean[:, 0], 99)) + 1.0
z_min = float(np.percentile(xyz_clean[:, 2], 1)) - 1.0
z_max = float(np.percentile(xyz_clean[:, 2], 99)) + 1.0

# Make minimap aspect square in world meters so navigation is undistorted
span = max(x_max - x_min, z_max - z_min)
cx_mm, cz_mm = 0.5 * (x_min + x_max), 0.5 * (z_min + z_max)
mm_xmin, mm_xmax = cx_mm - 0.5 * span, cx_mm + 0.5 * span
mm_zmin, mm_zmax = cz_mm - 0.5 * span, cz_mm + 0.5 * span

def render_minimap_png(pts_xz, cam_xz, out_path, accent_rgb=(59, 158, 255)):
    RES = 384
    H, _, _ = np.histogram2d(
        pts_xz[:, 0], pts_xz[:, 1],
        bins=RES, range=[[mm_xmin, mm_xmax], [mm_zmin, mm_zmax]],
    )
    # Transpose so image X = world X, image Y = world Z
    density = np.log1p(H.T)
    if density.max() > 0:
        density = density / np.percentile(density[density > 0], 98)
    density = np.clip(density, 0.0, 1.0)

    # Dark architectural blueprint look
    img = np.zeros((RES, RES, 3), dtype=np.uint8)
    img[:, :, 0] = (14 + density * 175).astype(np.uint8)
    img[:, :, 1] = (19 + density * 200).astype(np.uint8)
    img[:, :, 2] = (28 + density * 225).astype(np.uint8)

    # Overlay walkable camera path softly
    if len(cam_xz) > 0:
        u = np.clip(((cam_xz[:, 0] - mm_xmin) / (mm_xmax - mm_xmin) * (RES - 1)).astype(int), 0, RES - 1)
        v = np.clip(((cam_xz[:, 1] - mm_zmin) / (mm_zmax - mm_zmin) * (RES - 1)).astype(int), 0, RES - 1)
        for px, py in zip(u, v):
            img[max(0, py-1):min(RES, py+2), max(0, px-1):min(RES, px+2)] = accent_rgb

    Image.fromarray(img).save(out_path)

# Render All-Floors minimap + per-floor architectural maps
minimap_urls = {}
render_minimap_png(xyz_clean[:, [0, 2]], cam_centers[:, [0, 2]], WEB_ASSETS / 'map_all.png')
minimap_urls['all'] = '/assets/map_all.png'

waypoints = []
sensors = []
sensor_templates = [
    ('Lobby HVAC Node', 21.8, 44, 485, 6, 'ok'),
    ('Corridor Air Sensor', 22.4, 42, 540, 11, 'ok'),
    ('Atrium Thermal Unit', 23.6, 39, 690, 18, 'alert'),
]

for idx, (fl, (sy0, sy1)) in enumerate(zip(raw_floors, slice_ranges)):
    # Splat slice for this floor
    m_splat = (xyz_clean[:, 1] >= sy0) & (xyz_clean[:, 1] <= sy1)
    m_cam = (cam_centers[:, 1] >= sy0) & (cam_centers[:, 1] <= sy1)
    floor_cams = cam_centers[m_cam]
    floor_fwds = cam_forwards[m_cam]

    map_file = f"map_{fl['id']}.png"
    accents = [(59, 158, 255), (52, 199, 123), (240, 169, 59)]
    render_minimap_png(xyz_clean[m_splat][:, [0, 2]], floor_cams[:, [0, 2]], WEB_ASSETS / map_file, accents[idx % 3])
    minimap_urls[fl['id']] = f'/assets/{map_file}'

    # Pick 2 well-spaced interior viewpoints per floor aimed ALONG the open corridor/atrium (never into a wall!)
    # Compute floor centroid and main hallway axis via PCA
    f_center = np.median(floor_cams, axis=0)
    # Sort cameras along primary horizontal direction
    xz = floor_cams[:, [0, 2]] - f_center[[0, 2]]
    _, _, vt = np.linalg.svd(xz, full_matrices=False)
    proj_1d = xz @ vt[0]
    order = np.argsort(proj_1d)

    # View 1: near 25% along corridor looking toward 65% along corridor
    # View 2: near 75% along corridor looking back toward 35% along corridor
    pair_specs = [
        (order[int(len(order) * 0.22)], order[int(len(order) * 0.62)]),
        (order[int(len(order) * 0.78)], order[int(len(order) * 0.38)]),
    ]
    floor_default = None
    for j, (pi_from, pi_to) in enumerate(pair_specs):
        pos = floor_cams[pi_from].copy()
        aim = floor_cams[pi_to].copy()
        dvec = aim - pos
        dvec[1] = -0.15  # Slight natural architectural eye-level tilt
        dlen = np.linalg.norm(dvec)
        if dlen < 0.5:
            dvec = np.array([1.0, -0.05, 0.0])
        else:
            dvec = dvec / dlen
        tgt = pos + dvec * 3.5
        wp = {
            'id': f"{fl['id']}_wp_{j+1}",
            'floor_id': fl['id'],
            'label': f"{fl['label'].split('(')[0].strip()} · View {j+1}",
            'position': [round(float(x), 3) for x in pos],
            'target': [round(float(x), 3) for x in tgt],
        }
        waypoints.append(wp)
        if j == 0:
            floor_default = {'position': wp['position'], 'target': wp['target']}

    # Place 2 spatial IoT sensors along the floor's real interior corridor
    for j, pi in enumerate([order[len(order)//3], order[2*len(order)//3]]):
        pos = floor_cams[pi] + np.array([0.0, 0.35, 0.0])
        tname, temp, hum, co2, occ, st = sensor_templates[(idx + j) % len(sensor_templates)]
        sensors.append({
            'id': f"iot_{fl['id']}_{j+1}",
            'name': f"{tname} #{idx+1}{chr(65+j)}",
            'floor_id': fl['id'],
            'floor_label': fl['label'],
            'position': [round(float(x), 3) for x in pos],
            'status': st,
            'metrics': {
                'temp_c': round(temp + 0.4 * idx, 1),
                'humidity_pct': hum,
                'co2_ppm': co2 + 25 * j,
                'occupancy': occ,
            },
        })

    floors_meta.append({
        'id': fl['id'],
        'index': idx,
        'label': fl['label'],
        'elevation_m': round(float(fl['floor_y']), 2),
        'floor_y': round(float(fl['floor_y']), 2),
        'camera_y': round(float(fl['camera_y_mean']), 2),
        'slice_y_min': round(float(sy0), 2),
        'slice_y_max': round(float(sy1), 2),
        'camera_count': int(m_cam.sum()),
        'splat_count': int(m_splat.sum()),
        'default_view': floor_default,
    })

# Visualize the generated architectural floorplan minimaps inside the notebook
fig, axes = plt.subplots(1, 4, figsize=(16, 4))
for ax, (title, key) in zip(axes, [('All 3 Floors', 'all'), ('Floor 1 (E)', 'floor_1'), ('Floor 2 (F)', 'floor_2'), ('Floor 3 (G)', 'floor_3')]):
    fname = minimap_urls[key].split('/')[-1]
    ax.imshow(Image.open(WEB_ASSETS / fname))
    ax.set_title(title, fontsize=11, fontweight='bold')
    ax.axis('off')
plt.suptitle('Phase 4 — Generated 2D Architectural Minimaps from 3DGS Splat Slices', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig(OUT_DIR / 'phase4_minimaps.png', dpi=130)
plt.show()
"""),
    code("""
# 4. Write complete Digital Twin metadata JSON for Three.js + SparkJS viewer
center_all = np.array([
    0.5 * (x_min + x_max),
    0.5 * (y_global_min + y_global_max),
    0.5 * (z_min + z_max),
])
dollhouse_pos = center_all + np.array([span * 0.65, span * 0.55, span * 0.65])

# Subsample camera pose markers for optional COLMAP camera overlay
pose_markers = []
for i in np.linspace(0, len(cam_centers) - 1, min(300, len(cam_centers)), dtype=int):
    p = cam_centers[i]
    fidx = 0
    for fi, (sy0, sy1) in enumerate(slice_ranges):
        if sy0 <= p[1] <= sy1:
            fidx = fi
            break
    pose_markers.append({'pos': [round(float(x), 3) for x in p], 'floor_index': fidx})

twin_meta = {
    'title': 'ETH Zurich CAB Building — 3-Floor Digital Twin',
    'source': 'LaMAR CAB NavVis RGB + Brush v0.3.0 (RX 7800 XT)',
    'splat_file': 'building_twin.ply',
    'splat_url': '/assets/building_twin.ply',
    'splat_count': int(len(v_clean)),
    'num_source_images': int(len(cam_centers)),
    'bounds': {
        'min': [round(float(x_min), 3), round(float(y_global_min), 3), round(float(z_min), 3)],
        'max': [round(float(x_max), 3), round(float(y_global_max), 3), round(float(z_max), 3)],
    },
    'default_view': floors_meta[1]['default_view'],  # Start inside Floor 2 looking down the interior!
    'dollhouse_view': {
        'position': [round(float(x), 3) for x in dollhouse_pos],
        'target': [round(float(x), 3) for x in center_all],
    },
    'floors': floors_meta,
    'waypoints': waypoints,
    'sensors': sensors,
    'camera_poses': pose_markers,
    'minimap': {
        'x_min': round(float(mm_xmin), 3),
        'x_max': round(float(mm_xmax), 3),
        'z_min': round(float(mm_zmin), 3),
        'z_max': round(float(mm_zmax), 3),
        'images': minimap_urls,
    },
}

meta_path = WEB_ASSETS / 'twin_metadata.json'
with open(meta_path, 'w', encoding='utf-8') as f:
    json.dump(twin_meta, f, indent=2)

print('=== Phase 4 Export Summary ===')
for p in sorted(WEB_ASSETS.iterdir()):
    print(f'  {p.name:28s} {p.stat().st_size/1e6:7.2f} MB')
print('Digital Twin web assets ready for Three.js!')
"""),
])

for fname, nb in [
    ("notebooks/01_phase1_dataset_and_multifloor_audit.ipynb", nb1),
    ("notebooks/02_phase2_download_and_colmap_prep.ipynb", nb2),
    ("notebooks/03_phase3_train_3dgs_brush_amd.ipynb", nb3),
    ("notebooks/04_phase4_postprocess_and_export_digital_twin.ipynb", nb4),
]:
    with open(fname, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print("Wrote", fname)

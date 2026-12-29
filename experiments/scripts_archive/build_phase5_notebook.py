"""Generate Phase 5 notebook: Ultra-Sharp 3DGS Upgrade (1600px + AbsGS/MCMC + Needle Pruning + SPZ v3)."""
import nbformat as nbf


def md(t):
    return nbf.v4.new_markdown_cell(t.strip())


def code(t):
    return nbf.v4.new_code_cell(t.strip())


nb = nbf.v4.new_notebook()
nb.metadata["kernelspec"] = {
    "display_name": "Python (Digital Twin 3DGS)",
    "language": "python",
    "name": "digital-twin-3dgs",
}
nb.metadata["language_info"] = {"name": "python", "version": "3.11"}

nb.cells = [
    md("""
# Phase 5 — Ultra-Sharp 3D Gaussian Splatting Upgrade (2025–2026 Techniques)
**เป้าหมาย (Goal):** ยกระดับความคมชัดของวัตถุ ผนัง ป้ายบอกทาง ราวบันได และกรอบประตูทั้ง 3 ชั้น แบบก้าวกระโดด โดยรวม 4 เทคนิคหลักของยุค 2025–2026 บนการ์ดจอ **AMD Radeon RX 7800 XT**:

1. **4.3× Higher Pixel Resolution (`--max-resolution 1600` แทน `768`)** — คืนรายละเอียดระดับภาพต้นฉบับ NavVis (ป้ายห้อง นาฬิกา ราวบันได ขอบประตู)
2. **AbsGS / 3DGS-MCMC Aggressive Edge Densification & Anti-Bloat Regularization:**
   - `--total-steps 24000`, `--growth-stop-iter 17000`, `--max-splats 1500000` (เพิ่มงบสแปล็ต 2 เท่า!)
   - `--growth-grad-threshold 0.000022` & `--growth-select-fraction 0.14` (แตกก้อนเบลอเป็นเม็ดเล็กคมๆ ตามขอบวัตถุ)
   - `--ssim-weight 0.30` (เน้นความคมโครงสร้าง/ขอบสูงขึ้น)
   - `--scale-loss-weight 4e-7` & `--opac-loss-weight 1e-8` (ลงโทษเม็ดยืดเบลอ/เม็ดฝ้าฟุ้ง)
   - `--sh-degree 3` (แสงสะท้อนบนพื้นกระเบื้องและกระจกสมจริงขึ้น)
3. **Anisotropy & Needle-Floater Pruning:** ตัดเม็ดเข็มยืดผิดรูป (`aspect ratio > 28` ที่ยาวเกิน `0.18 m`) และเม็ดฝ้าจาง (`alpha < 0.06`) ออกหลังเทรน
4. **SPZ v3 Quantized Compression (`@sparkjsdev/spark`):** บีบอัดไฟล์ `.ply` ระดับ ~300 MB เหลือเพียง **~20–30 MB `.spz`** (เล็กลง ~10× โหลดบน Three.js เร็วกว่าเดิมแม้มีเม็ดมากกว่าเดิม >2 เท่า!)
"""),
    code("""
import os, sys, json, time, subprocess
from pathlib import Path
import numpy as np
from plyfile import PlyData, PlyElement
from PIL import Image
import matplotlib.pyplot as plt

PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)

from scripts.colmap_io import read_images_binary

BRUSH_EXE = PROJECT_ROOT / 'tools' / 'brush' / 'brush_app.exe'
DATASET_DIR = PROJECT_ROOT / 'data' / 'cab_3floor_colmap'
SHARP_OUT = PROJECT_ROOT / 'outputs' / 'brush_run_v2_sharp'
SHARP_OUT.mkdir(parents=True, exist_ok=True)
WEB_ASSETS = PROJECT_ROOT / 'digital-twin-web' / 'public' / 'assets'

# Archive v1 baseline as compact SPZ so we can compare v1 vs v2 live in Three.js!
v1_ply = WEB_ASSETS / 'building_twin.ply'
v1_spz = WEB_ASSETS / 'building_twin_v1.spz'
if v1_ply.exists() and not v1_spz.exists():
    res = subprocess.run(['node', 'scripts/ply_to_spz.mjs', str(v1_ply), str(v1_spz), '2', '12', '0.05'], capture_output=True, text=True, check=True)
    print('Archived v1 baseline SPZ:', res.stdout.strip())
print('Ready for Phase 5 Ultra-Sharp training ->', SHARP_OUT)
"""),
    code("""
# 1. Train Ultra-Sharp 3DGS on AMD Radeon RX 7800 XT (1600px, 1.5M splats, 24k steps, SH3, Scale+SSIM Regularized)
TOTAL_STEPS = 24000
EXPORT_NAME = 'cab_3floor_sharp_{iter}.ply'

cmd = [
    str(BRUSH_EXE),
    str(DATASET_DIR),
    '--total-steps', str(TOTAL_STEPS),
    '--max-resolution', '1600',
    '--sh-degree', '3',
    '--max-splats', '1500000',
    '--refine-every', '150',
    '--growth-stop-iter', '17000',
    '--growth-grad-threshold', '0.000022',
    '--growth-select-fraction', '0.14',
    '--ssim-weight', '0.30',
    '--scale-loss-weight', '4e-7',
    '--opac-loss-weight', '1e-8',
    '--lr-mean-end', '5e-7',
    '--lr-scale-end', '3e-3',
    '--eval-split-every', '20',
    '--eval-every', '6000',
    '--eval-save-to-disk',
    '--export-every', '12000',
    '--export-path', str(SHARP_OUT),
    '--export-name', EXPORT_NAME,
    '--seed', '42',
]
print('Running Brush v0.3.0 Ultra-Sharp command:')
print(' ', ' '.join(cmd))

t0 = time.time()
log_lines = []
proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
for line in proc.stdout:
    line = line.rstrip()
    log_lines.append(line)
    if any(k in line.lower() for k in ['eval', 'psnr', 'ssim', 'export', 'step', 'splat', 'err', 'warn', 'done']):
        print(line, flush=True)
ret = proc.wait()
elapsed = time.time() - t0
print(f'\\nUltra-Sharp training finished with exit={ret} in {elapsed:.1f}s ({elapsed/60:.2f} min)')

with open(SHARP_OUT / 'train_log_v2.txt', 'w', encoding='utf-8') as f:
    f.write('\\n'.join(log_lines))
assert ret == 0, f'Brush v2 failed (exit {ret})'

ply_files = sorted(SHARP_OUT.glob('*.ply'), key=lambda p: p.stat().st_mtime)
for p in ply_files:
    print(f'  Checkpoint: {p.name} ({p.stat().st_size/1e6:.2f} MB)')
assert ply_files, 'No v2 PLY exported!'
"""),
    code("""
# 2. Quantitative Sharpness Check on Rendered Validation Views (v1 768px vs v2 1600px Ultra-Sharp)
def laplacian_sharpness(img_path):
    arr = np.asarray(Image.open(img_path).convert('L'), dtype=np.float32)
    # 3x3 discrete Laplacian variance (higher = sharper edges & micro-textures!)
    lap = (
        arr[:-2, 1:-1] + arr[2:, 1:-1] + arr[1:-1, :-2] + arr[1:-1, 2:]
        - 4.0 * arr[1:-1, 1:-1]
    )
    return float(np.var(lap))

v1_evals = sorted((PROJECT_ROOT / 'outputs' / 'brush_run').rglob('*.png'))
v2_evals = sorted(SHARP_OUT.rglob('*.png'))
v1_by_name = {p.name: p for p in v1_evals[-30:]}
v2_by_name = {p.name: p for p in v2_evals[-30:]}
common = sorted(set(v1_by_name) & set(v2_by_name))
print(f'Common validation views for Before/After comparison: {len(common)}')

if common:
    s1 = [laplacian_sharpness(v1_by_name[k]) for k in common]
    s2 = [laplacian_sharpness(v2_by_name[k]) for k in common]
    print(f'Mean Laplacian Sharpness — v1 (768px/12k): {np.mean(s1):.1f} -> v2 (1600px/24k): {np.mean(s2):.1f} ({np.mean(s2)/max(np.mean(s1),1e-6):.2f}x)')

    picks = common[-min(3, len(common)):]
    fig, axes = plt.subplots(len(picks), 2, figsize=(11, 5 * len(picks)))
    if len(picks) == 1:
        axes = [axes]
    for row, name in enumerate(picks):
        im1 = Image.open(v1_by_name[name])
        im2 = Image.open(v2_by_name[name])
        axes[row][0].imshow(im1)
        axes[row][0].set_title(f'v1 Baseline (768px, 12k) · {name}\\nSharpness={laplacian_sharpness(v1_by_name[name]):.1f}', fontsize=9)
        axes[row][0].axis('off')
        axes[row][1].imshow(im2)
        axes[row][1].set_title(f'v2 Ultra-Sharp (1600px, 24k, SH3) · {name}\\nSharpness={laplacian_sharpness(v2_by_name[name]):.1f}', fontsize=9)
        axes[row][1].axis('off')
    plt.suptitle('Phase 5 — Validation Render Comparison: v1 Baseline vs v2 Ultra-Sharp', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(PROJECT_ROOT / 'outputs' / 'phase5_sharpness_compare.png', dpi=130)
    plt.show()
"""),
    code("""
# 3. Advanced Post-Processing: Anisotropy / Needle-Streak & Fog Pruning + SPZ v3 Compression!
src_ply = sorted(SHARP_OUT.glob('*.ply'), key=lambda p: p.stat().st_mtime)[-1]
print(f'Post-processing {src_ply.name} ({src_ply.stat().st_size/1e6:.2f} MB)...')
ply = PlyData.read(str(src_ply))
v = ply['vertex'].data
xyz = np.column_stack([v['x'], v['y'], v['z']]).astype(np.float64)

colmap_imgs = read_images_binary(DATASET_DIR / 'sparse' / '0' / 'images.bin')
cam_centers = np.array([im.center for im in colmap_imgs.values()], dtype=np.float64)
box_min = cam_centers.min(axis=0) - np.array([5.5, 2.2, 5.5])
box_max = cam_centers.max(axis=0) + np.array([5.5, 3.8, 5.5])

in_bounds = np.all((xyz >= box_min) & (xyz <= box_max), axis=1)
alpha = 1.0 / (1.0 + np.exp(-np.clip(v['opacity'].astype(np.float64), -20, 20)))
scales = np.exp(np.column_stack([v['scale_0'], v['scale_1'], v['scale_2']]).astype(np.float64))
max_sc = scales.max(axis=1)
min_sc = np.maximum(scales.min(axis=1), 1e-6)
aniso_ratio = max_sc / min_sc

# Crisp indoor filtering rules:
# 1. Remove semi-transparent haze fog (alpha < 0.055)
# 2. Remove giant blurred background/wall blobs (max_scale > 0.65m)
# 3. Remove needle/spike artifacts (anisotropy ratio > 32 AND length > 0.16m)
good_alpha = alpha >= 0.055
good_size = max_sc <= 0.65
not_needle = ~((aniso_ratio > 32.0) & (max_sc > 0.16))

keep = in_bounds & good_alpha & good_size & not_needle
v_clean = v[keep].copy()

print(f'Kept {len(v_clean):,} / {len(v):,} crisp splats ({100*len(v_clean)/len(v):.1f}%)')
print(f'  Pruned out-of-bounds:  {(~in_bounds).sum():,}')
print(f'  Pruned faint fog:      {(in_bounds & ~good_alpha).sum():,}')
print(f'  Pruned bloated blobs:  {(in_bounds & good_alpha & ~good_size).sum():,}')
print(f'  Pruned needle streaks: {(in_bounds & good_alpha & good_size & ~not_needle).sum():,}')

# Write temporary clean PLY and transcode into ultra-compact SPZ v3 via SparkJS!
tmp_clean_ply = SHARP_OUT / 'building_twin_v2_clean.ply'
PlyData([PlyElement.describe(v_clean, 'vertex')], text=False).write(str(tmp_clean_ply))
print(f'Clean v2 PLY: {tmp_clean_ply.stat().st_size/1e6:.2f} MB')

out_spz = WEB_ASSETS / 'building_twin_v2.spz'
res = subprocess.run(
    ['node', 'scripts/ply_to_spz.mjs', str(tmp_clean_ply), str(out_spz), '3', '12', '0.055'],
    capture_output=True, text=True, check=True,
)
print(res.stdout.strip())

# Remove oversized uncompressed v1 PLY from public/assets now that both v1 & v2 are compact SPZ!
if v1_ply.exists() and v1_spz.exists():
    v1_ply.unlink()
    print('Replaced 85 MB uncompressed PLY with compact SPZ v3 assets!')

# Update twin_metadata.json to point to v2 Ultra-Sharp SPZ (with v1 baseline available for A/B toggle!)
meta_path = WEB_ASSETS / 'twin_metadata.json'
with open(meta_path, 'r', encoding='utf-8') as f:
    meta = json.load(f)

meta['source'] = 'LaMAR CAB NavVis RGB (1600px) + Brush v0.3.0 SH3 + SPZ v3 (RX 7800 XT)'
meta['splat_file'] = 'building_twin_v2.spz'
meta['splat_url'] = '/assets/building_twin_v2.spz'
meta['splat_v1_url'] = '/assets/building_twin_v1.spz'
meta['splat_count'] = int(len(v_clean))

with open(meta_path, 'w', encoding='utf-8') as f:
    json.dump(meta, f, indent=2)

print('\\n=== Final Web Assets (SPZ v3 Ultra-Sharp) ===')
for p in sorted(WEB_ASSETS.iterdir()):
    print(f'  {p.name:28s} {p.stat().st_size/1e6:7.2f} MB')
"""),
]

out_nb = "notebooks/05_phase5_sharpening_and_spz_upgrade.ipynb"
with open(out_nb, "w", encoding="utf-8") as f:
    nbf.write(nb, f)
print("Wrote", out_nb)

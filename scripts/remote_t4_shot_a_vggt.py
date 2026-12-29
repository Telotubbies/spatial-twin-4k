"""
Shot A (Colab T4, ~2 min, ~0.04 CU):
Runs ONLY facebook/VGGT-1B on 24 raw 2D RGB photos (zero heavy pip compiles!)
and exports /content/vggt_bundle.npz (extrinsics, intrinsics, float16 depths, depth_conf, imgs_rgb)
back to local PC so M1/M2/M4/M5 + unlimited CAD iterations run 100% locally at 0.00 CU!
"""
from __future__ import annotations

import subprocess
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import torch

t0 = time.time()
WORK = Path("/content/vggt_shot_a")
WORK.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile("/content/input_2d_photos.zip", "r") as zf:
    zf.extractall(WORK)

all_frames = sorted((WORK / "frames").glob("*.jpg"))
sel_idx = np.linspace(0, len(all_frames) - 1, min(24, len(all_frames))).round().astype(int)
frame_paths = [all_frames[i] for i in sel_idx]
print(f"[Shot A] {len(frame_paths)} raw 2D frames | GPU={torch.cuda.get_device_name(0)}", flush=True)

VGGT_DIR = Path("/content/vggt")
if not VGGT_DIR.exists():
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/facebookresearch/vggt.git", str(VGGT_DIR)], check=True)
sys.path.insert(0, str(VGGT_DIR))

from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images
from vggt.utils.pose_enc import pose_encoding_to_extri_intri

device = "cuda"
model = VGGT.from_pretrained("facebook/VGGT-1B").to(device).eval()
imgs_tensor = load_and_preprocess_images([str(p) for p in frame_paths]).to(device)
S, _, H_v, W_v = imgs_tensor.shape

with torch.no_grad():
    with torch.amp.autocast("cuda", dtype=torch.float16):
        preds = model(imgs_tensor[None])
    extri, intri = pose_encoding_to_extri_intri(preds["pose_enc"], (H_v, W_v))

extri_np = extri.squeeze(0).float().cpu().numpy()
intri_np = intri.squeeze(0).float().cpu().numpy()
depth_np = preds["depth"].squeeze(0, -1).float().cpu().numpy().astype(np.float16)
dconf_np = preds["depth_conf"].squeeze(0).float().cpu().numpy().astype(np.float16)
imgs_rgb = (imgs_tensor.permute(0, 2, 3, 1).cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)

out_p = Path("/content/vggt_bundle.npz")
np.savez_compressed(
    out_p,
    extrinsic=extri_np,
    intrinsic=intri_np,
    depth=depth_np,
    depth_conf=dconf_np,
    imgs_rgb=imgs_rgb,
    vggt_sec=np.array([time.time() - t0], dtype=np.float32),
    peak_vram_gb=np.array([torch.cuda.max_memory_allocated() / 1e9], dtype=np.float32),
)
print(f"[Shot A DONE in {time.time()-t0:.1f}s] Peak VRAM={torch.cuda.max_memory_allocated()/1e9:.2f} GB -> {out_p} ({out_p.stat().st_size/1e6:.2f} MB)", flush=True)

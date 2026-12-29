"""
Batched Shot A (Colab T4, 1 session for ALL 4 buildings -> ~0.05 CU total!):
Loads facebook/VGGT-1B ONCE and runs globally consistent 3D reconstruction on:
  - kmitl_kllc_hall
  - kmitl_kllc_atrium
  - kmitl_eng_facade
  - eth_cab_corridor
Downloads /content/batch_vggt_bundles.zip back locally so all TSDF/Poisson/Manhattan/Hybrid CAD
and visualizations run locally at 0.00 CU!
"""
from __future__ import annotations

import subprocess
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import torch

t_all = time.time()
WORK = Path("/content/batch_vggt")
WORK.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile("/content/batch_4buildings_2d.zip", "r") as zf:
    zf.extractall(WORK)

VGGT_DIR = Path("/content/vggt")
if not VGGT_DIR.exists():
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/facebookresearch/vggt.git", str(VGGT_DIR)], check=True)
sys.path.insert(0, str(VGGT_DIR))

from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images
from vggt.utils.pose_enc import pose_encoding_to_extri_intri

device = "cuda"
print(f"[BATCH VGGT] Loading facebook/VGGT-1B ONCE on {torch.cuda.get_device_name(0)}...", flush=True)
model = VGGT.from_pretrained("facebook/VGGT-1B").to(device).eval()

bdirs = sorted([d for d in WORK.iterdir() if d.is_dir()])
OUT_ZIP = Path("/content/batch_vggt_bundles.zip")
with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as zout:
    for bd in bdirs:
        frames = sorted(bd.glob("*.jpg"))
        if len(frames) < 4:
            continue
        t0 = time.time()
        imgs = load_and_preprocess_images([str(p) for p in frames]).to(device)
        S, _, H_v, W_v = imgs.shape
        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=torch.float16):
                preds = model(imgs[None])
            extri, intri = pose_encoding_to_extri_intri(preds["pose_enc"], (H_v, W_v))

        npz_p = WORK / f"{bd.name}_vggt.npz"
        np.savez_compressed(
            npz_p,
            extrinsic=extri.squeeze(0).float().cpu().numpy(),
            intrinsic=intri.squeeze(0).float().cpu().numpy(),
            depth=preds["depth"].squeeze(0, -1).float().cpu().numpy().astype(np.float16),
            depth_conf=preds["depth_conf"].squeeze(0).float().cpu().numpy().astype(np.float16),
            imgs_rgb=(imgs.permute(0, 2, 3, 1).cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8),
            vggt_sec=np.array([time.time() - t0], dtype=np.float32),
        )
        zout.write(npz_p, f"{bd.name}_vggt.npz")
        print(f"  [DONE] {bd.name}: {S} frames ({W_v}x{H_v}) in {time.time()-t0:.1f}s -> {npz_p.stat().st_size/1e6:.2f} MB", flush=True)
        del imgs, preds, extri, intri
        torch.cuda.empty_cache()

print(f"\n[ALL {len(bdirs)} BUILDINGS DONE in {time.time()-t_all:.1f}s] -> {OUT_ZIP} ({OUT_ZIP.stat().st_size/1e6:.2f} MB)", flush=True)

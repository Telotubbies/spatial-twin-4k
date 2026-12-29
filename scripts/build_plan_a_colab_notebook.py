"""
Builds the clean 4-cell Google Colab GPU notebook for Plan A:
  outputs/colab_upload/10_phase10_difix3d_4k_panoramas.ipynb
Runs NVIDIA Difix3D+ (nvidia/difix_ref, 1-step diffusion @ timesteps=[199]) on all 168
overlapping 104° views (28 curated CAB atrium stations) in ~1-2 minutes on Colab T4/L4/A100,
shows a Before/After visual preview, and saves cab_28panos_difix_output.zip back to Drive.
"""
from __future__ import annotations

import json
from pathlib import Path

OUT_NB = Path(r"c:\Users\Gigabyte\Downloads\demo\outputs\colab_upload\10_phase10_difix3d_4k_panoramas.ipynb")


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code(src: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": src.splitlines(keepends=True)}


cells = [
    md(
        """# Plan A — NVIDIA Difix3D+ (`nvidia/difix_ref`) 4K Panorama Restoration (28 Curated CAB Stations)

- **Input:** `MyDrive/colab_upload/cab_28panos_difix_input.zip` (`168` overlapping `104°` views at `768×768` + closest real NavVis `ref_image`)
- **GPU:** Works on **Free T4**, **L4**, or **A100** (`~1–2 min` total, zero extra cost!)
- **Output:** Automatically saved to `MyDrive/colab_upload/cab_28panos_difix_output.zip`
- Just click **Runtime → Run all**!
"""
    ),
    md("## Stage 1 — Mount Google Drive & Install Verified Difix3D+ Dependencies"),
    code(
        """import os, subprocess, sys, time
from pathlib import Path
from google.colab import drive

drive.mount('/content/drive', force_remount=False)

import torch
assert torch.cuda.is_available(), "Please switch Colab Runtime to GPU (T4 / L4 / A100)!"
gpu_name = torch.cuda.get_device_name(0)
vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
print(f"[GPU] {gpu_name} ({vram_gb:.1f} GB VRAM) | PyTorch {torch.__version__}")

DIFIX_REPO = Path("/content/_difix3d_src")
if not (DIFIX_REPO / "src/pipeline_difix.py").is_file():
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/nv-tlabs/Difix3D.git", str(DIFIX_REPO)], check=True)

subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q",
     "diffusers==0.25.1", "transformers==4.38.0", "peft==0.9.0", "huggingface-hub==0.25.1", "einops"],
    check=True,
)
print("[OK] Difix3D+ repo & verified dependencies ready!")
"""
    ),
    md("## Stage 2 — Extract `cab_28panos_difix_input.zip` from Google Drive"),
    code(
        """import json, os, shutil, zipfile
from pathlib import Path

def find_input_zip():
    root = Path("/content/drive/MyDrive")
    for depth_glob in ["cab_28panos_difix_input.zip", "*/cab_28panos_difix_input.zip", "*/*/cab_28panos_difix_input.zip", "*/*/*/cab_28panos_difix_input.zip"]:
        hits = list(root.glob(depth_glob))
        if hits:
            return hits[0]
    raise FileNotFoundError("cab_28panos_difix_input.zip not found under /content/drive/MyDrive (depth<=3)")

IN_ZIP = find_input_zip()
DRIVE_DIR = IN_ZIP.parent
print(f"[Drive] Found input zip: {IN_ZIP} ({IN_ZIP.stat().st_size / 1e6:.1f} MB)")

WORK = Path("/content/plan_a_work")
if WORK.exists():
    shutil.rmtree(WORK)
WORK.mkdir(parents=True)
(WORK / "drive_dir.txt").write_text(str(DRIVE_DIR), encoding="utf-8")

with zipfile.ZipFile(IN_ZIP, "r") as zf:
    zf.extractall(WORK)

manifest = json.loads((WORK / "manifest.json").read_text(encoding="utf-8"))
print(f"[OK] Extracted {len(manifest['items'])} views ({manifest['view_size']}x{manifest['view_size']}, FOV={manifest['fov_deg']}°) from {IN_ZIP.name}")
"""
    ),
    md("## Stage 3 — Run NVIDIA Difix3D+ (`nvidia/difix_ref`, 1-step FP16 CUDA) on All 168 Views"),
    code(
        """import json, sys, time
from pathlib import Path
import torch
from PIL import Image
import matplotlib.pyplot as plt

sys.path.insert(0, "/content/_difix3d_src/src")
from pipeline_difix import DifixPipeline

WORK = Path("/content/plan_a_work")
OUT_DIR = WORK / "restored"
OUT_DIR.mkdir(parents=True, exist_ok=True)
manifest = json.loads((WORK / "manifest.json").read_text(encoding="utf-8"))
items = manifest["items"]
sz = int(manifest["view_size"])

t0 = time.time()
print("[Difix3D+] Loading nvidia/difix_ref (fp16 CUDA)...", flush=True)
pipe = DifixPipeline.from_pretrained("nvidia/difix_ref", trust_remote_code=True, torch_dtype=torch.float16)
pipe.set_progress_bar_config(disable=True)
pipe.to("cuda")
print(f"[Difix3D+] Loaded in {time.time() - t0:.1f}s — restoring {len(items)} views...", flush=True)

t_loop = time.time()
previews = []
with torch.no_grad():
    for idx, it in enumerate(items):
        in_pil = Image.open(WORK / it["input_file"]).convert("RGB")
        ref_pil = Image.open(WORK / it["ref_file"]).convert("RGB")
        fx = pipe(
            prompt="remove degradation",
            image=in_pil,
            ref_image=ref_pil,
            num_inference_steps=1,
            timesteps=[199],
            guidance_scale=0.0,
            height=sz,
            width=sz,
        ).images[0]
        out_name = Path(it["input_file"]).name
        fx.save(OUT_DIR / out_name, quality=95)
        if idx in (2, 20, 68, 122):
            previews.append((f"F{it['floor']} {it['pano_name']} ({it['yaw_deg']}°)", in_pil, fx))
        if (idx + 1) % 24 == 0 or idx + 1 == len(items):
            dt = time.time() - t_loop
            rate = (idx + 1) / max(dt, 1e-3)
            eta = (len(items) - (idx + 1)) / max(rate, 1e-3)
            print(f"  [{idx+1:3d}/{len(items)}] {rate:.2f} img/s | elapsed={dt:.1f}s | ETA={eta:.1f}s", flush=True)

print(f"[OK] Restored all {len(items)} views in {time.time() - t_loop:.1f}s!")

fig, axes = plt.subplots(len(previews), 2, figsize=(10, 4.5 * len(previews)), dpi=100)
for r, (title, before, after) in enumerate(previews):
    axes[r, 0].imshow(before); axes[r, 0].set_title(f"Before — {title}"); axes[r, 0].axis("off")
    axes[r, 1].imshow(after); axes[r, 1].set_title(f"After NVIDIA Difix3D+ — {title}", color="#059669"); axes[r, 1].axis("off")
plt.tight_layout(); plt.show()
"""
    ),
    md("## Stage 4 — Save Restored Views to Google Drive (`cab_28panos_difix_output.zip`)"),
    code(
        """import zipfile
from pathlib import Path

WORK = Path("/content/plan_a_work")
OUT_DIR = WORK / "restored"
DRIVE_DIR = Path((WORK / "drive_dir.txt").read_text(encoding="utf-8").strip())
OUT_ZIP = DRIVE_DIR / "cab_28panos_difix_output.zip"

files = sorted(OUT_DIR.glob("*.jpg"))
assert len(files) == 168, f"Expected 168 restored views, got {len(files)}"

with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_STORED) as zf:
    zf.write(WORK / "manifest.json", "manifest.json")
    for p in files:
        zf.write(p, f"restored/{p.name}")

mb = OUT_ZIP.stat().st_size / (1024 * 1024)
print(f"[DONE] Saved {len(files)} Difix3D+ views to {OUT_ZIP} ({mb:.1f} MB)!")
print("Tell Antigravity 'เสจละ' to download & stitch into 4K seamless panoramas!")
"""
    ),
]

nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "colab": {"name": "10_phase10_difix3d_4k_panoramas.ipynb", "provenance": [], "gpuType": "T4"},
        "kernelspec": {"name": "python3", "display_name": "Python 3"},
        "accelerator": "GPU",
    },
    "cells": cells,
}

OUT_NB.parent.mkdir(parents=True, exist_ok=True)
OUT_NB.write_text(json.dumps(nb, indent=2), encoding="utf-8")
print(f"[OK] Wrote Colab notebook -> {OUT_NB}")

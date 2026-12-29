"""
Step 1: Package 32 clean upright 2D RGB camera photos (NO poses, NO depth, NO LiDAR)
from data/drjohnson_raw/images/ into outputs/cad_benchmark_t4/input_2d_photos.zip.
Filters out portrait/sideways shots or fixes EXIF orientation, picks 32 well-spaced frames
spanning the multi-room interior walk, resized cleanly to 640px wide for fast Colab T4 upload.
"""
from __future__ import annotations

import zipfile
from pathlib import Path
from PIL import Image, ImageOps

SRC = Path(r"c:\Users\Gigabyte\Downloads\demo\data\drjohnson_raw\images")
OUT_DIR = Path(r"c:\Users\Gigabyte\Downloads\demo\outputs\cad_benchmark_t4")
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_ZIP = OUT_DIR / "input_2d_photos.zip"

all_imgs = sorted(SRC.glob("*.jpg"))
# Keep only landscape upright frames (skip any upside-down/rotated outlier shots)
good = []
for p in all_imgs:
    im = ImageOps.exif_transpose(Image.open(p))
    if im.width > im.height:
        good.append(p)

# Pick 32 evenly spaced frames across the first connected multi-room sweep (indices 0..160 so strong overlap!)
sweep = good[:min(160, len(good))]
N = 32
idxs = [int(round(i * (len(sweep) - 1) / (N - 1))) for i in range(N)]
chosen = [sweep[i] for i in idxs]

with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for k, p in enumerate(chosen):
        im = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
        # Resize to 640px width (standard phone-video keyframe resolution)
        nh = int(round(im.height * (640 / im.width)))
        im = im.resize((640, nh), Image.LANCZOS)
        tmp = OUT_DIR / f"frame_{k:03d}.jpg"
        im.save(tmp, "JPEG", quality=92)
        zf.write(tmp, f"frames/frame_{k:03d}.jpg")
        tmp.unlink()

print(f"Packaged {len(chosen)} pure 2D camera frames (640px) -> {OUT_ZIP} ({OUT_ZIP.stat().st_size / 1e6:.2f} MB)")

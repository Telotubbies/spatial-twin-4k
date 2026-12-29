"""
Package 4 diverse real buildings (3 KMITL + 1 ETH CAB) into ONE compact zip
for batched single-session VGGT-1B + SpatialLM1.1 Colab T4 execution (~0.10 CU total for all 4!).
  1. kmitl_kllc_hall   : KMITL KLLC Co-Learning Hall (26.5s..35.5s, bottom 14% subtitle cropped)
  2. kmitl_kllc_atrium : KMITL KLLC 2-Story Reading Atrium (56.2s..62.8s, bottom 14% cropped)
  3. kmitl_eng_facade  : KMITL Faculty of Engineering Exterior (275.2s..280.5s, zero people)
  4. eth_cab_corridor  : ETH Zurich CAB University Atrium/Corridor (20 consecutive real NavVis cam frames)
"""
from __future__ import annotations

import zipfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

ROOT = Path(r"c:\Users\Gigabyte\Downloads\demo")
OUT = ROOT / "outputs" / "kmitl_multi_bench"
VID = OUT / "videos"
OUT_ZIP = OUT / "batch_4buildings_2d.zip"
N = 20

with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    # 1-3: KMITL continuous video shots
    specs = [
        ("kmitl_kllc_hall", VID / "kmitl_kllc.mp4", 26.5, 35.5, 0.14),
        ("kmitl_kllc_atrium", VID / "kmitl_kllc.mp4", 56.2, 62.8, 0.14),
        ("kmitl_eng_facade", VID / "kmitl_eng.mp4", 275.2, 280.5, 0.0),
    ]
    for bname, mp4, t0, t1, crop_bot in specs:
        cap = cv2.VideoCapture(str(mp4))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        f0, f1 = int(t0 * fps), int(t1 * fps)
        idxs = np.linspace(f0, f1, N).round().astype(int)
        cnt = 0
        for k, fi in enumerate(idxs):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
            ok, bgr = cap.read()
            if not ok:
                continue
            h, w = bgr.shape[:2]
            if crop_bot > 0:
                bgr = bgr[:int(h * (1.0 - crop_bot)), :]
                h, w = bgr.shape[:2]
            nh = int(round(h * (640 / w)))
            bgr = cv2.resize(bgr, (640, nh), interpolation=cv2.INTER_AREA)
            ok2, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
            if ok2:
                zf.writestr(f"{bname}/frame_{k:03d}.jpg", buf.tobytes())
                cnt += 1
        cap.release()
        print(f"  {bname}: packaged {cnt} frames ({t0}s..{t1}s, crop_bot={crop_bot})")

    # 4: ETH CAB real university atrium/corridor consecutive camera sequence (cam0/cam1 upright shots)
    cab_dir = ROOT / "data" / "cab_3floor_dense_raw_images"
    cab_imgs = sorted(cab_dir.rglob("*.jpg"))
    # Pick 20 consecutive frames from a single continuous camera sweep
    chosen_cab = []
    if cab_imgs:
        # Filter same camera prefix for smooth continuous corridor walk
        by_cam = {}
        for p in cab_imgs:
            pref = p.name.split("_")[0] if "_" in p.name else p.parent.name
            by_cam.setdefault(pref, []).append(p)
        best_cam = max(by_cam.values(), key=len)
        # Take a 20-frame contiguous slice from middle of the walk (strong overlap!)
        mid = len(best_cam) // 3
        sel = best_cam[mid:mid + N * 2:2][:N]
        for k, p in enumerate(sel):
            im = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
            nh = int(round(im.height * (640 / im.width)))
            im = im.resize((640, nh), Image.LANCZOS)
            arr = cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)
            ok2, buf = cv2.imencode(".jpg", arr, [cv2.IMWRITE_JPEG_QUALITY, 92])
            if ok2:
                zf.writestr(f"eth_cab_corridor/frame_{k:03d}.jpg", buf.tobytes())
                chosen_cab.append(p.name)
    print(f"  eth_cab_corridor: packaged {len(chosen_cab)} frames")

print(f"\nPackaged all 4 buildings -> {OUT_ZIP} ({OUT_ZIP.stat().st_size/1e6:.2f} MB)")

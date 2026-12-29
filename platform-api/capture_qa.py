"""
Capture QA, Mobile VIO Keyframe Ingestion, and AprilTag 36h11 Anchor Detection
for the 3D Processing Server. Supports:
  - Mobile SDK keyframe bundles (.zip containing frames/*.jpg + poses.json from ARCore/ARKit)
  - Raw video uploads (.mp4 / .mov) with sliding-window sharpest-frame extraction
  - Batch photo uploads (.jpg / .png)
"""
from __future__ import annotations

import json
import zipfile
from pathlib import Path

import cv2
import numpy as np


def _detect_apriltags(gray: np.ndarray) -> list[int]:
    """Detect AprilTag 36h11 anchor IDs using OpenCV ArUco (graceful fallback if unavailable)."""
    try:
        aruco = cv2.aruco
        dictionary = aruco.getPredefinedDictionary(aruco.DICT_APRILTAG_36h11)
        params = aruco.DetectorParameters()
        detector = aruco.ArucoDetector(dictionary, params)
        _, ids, _ = detector.detectMarkers(gray)
        return [int(i) for i in ids.ravel().tolist()] if ids is not None else []
    except Exception:
        return []


def _sharpness_score(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def extract_and_audit_capture(raw_path: Path, frames_dir: Path, target_fps: float = 1.5, max_frames: int = 180) -> dict:
    """
    Extracts sharp keyframes from a mobile video, zip bundle, or single image and computes
    objective 3DGS-readiness QA metrics (blur%, exposure stability, resolution, AprilTags, VIO poses).
    """
    frames_dir.mkdir(parents=True, exist_ok=True)
    ext = raw_path.suffix.lower()
    vio_poses_count = 0
    saved_frames: list[Path] = []

    if ext in (".mp4", ".mov", ".mkv", ".avi", ".webm"):
        cap = cv2.VideoCapture(str(raw_path))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        win = max(1, int(round(fps / max(target_fps, 0.5))))
        buf_best = None
        buf_idx = 0
        frame_i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            sh = _sharpness_score(g)
            if buf_best is None or sh > buf_best[0]:
                buf_best = (sh, frame)
            buf_idx += 1
            if buf_idx >= win:
                out_p = frames_dir / f"frame_{frame_i:05d}.jpg"
                cv2.imwrite(str(out_p), buf_best[1], [int(cv2.IMWRITE_JPEG_QUALITY), 93])
                saved_frames.append(out_p)
                frame_i += 1
                buf_best = None
                buf_idx = 0
                if frame_i >= max_frames:
                    break
        if buf_best is not None and frame_i < max_frames:
            out_p = frames_dir / f"frame_{frame_i:05d}.jpg"
            cv2.imwrite(str(out_p), buf_best[1], [int(cv2.IMWRITE_JPEG_QUALITY), 93])
            saved_frames.append(out_p)
        cap.release()

    elif ext == ".zip":
        with zipfile.ZipFile(raw_path, "r") as zf:
            for member in sorted(zf.namelist()):
                low = member.lower()
                if member.endswith("/") or "__macosx" in low:
                    continue
                if low.endswith((".jpg", ".jpeg", ".png")):
                    data = zf.read(member)
                    out_p = frames_dir / f"frame_{len(saved_frames):05d}{Path(member).suffix.lower()}"
                    out_p.write_bytes(data)
                    saved_frames.append(out_p)
                    if len(saved_frames) >= max_frames:
                        break
                elif low.endswith("poses.json"):
                    try:
                        pdata = json.loads(zf.read(member).decode("utf-8"))
                        (frames_dir / "poses.json").write_text(json.dumps(pdata, indent=2), encoding="utf-8")
                        vio_poses_count = len(pdata.get("frames", pdata if isinstance(pdata, list) else []))
                    except Exception:
                        pass

    elif ext in (".jpg", ".jpeg", ".png", ".webp"):
        out_p = frames_dir / f"frame_00000{ext}"
        out_p.write_bytes(raw_path.read_bytes())
        saved_frames.append(out_p)

    # Audit every extracted frame for sharpness, exposure stability, resolution, and AprilTag anchors
    sharps, lumas, widths, heights = [], [], [], []
    tags_found: set[int] = set()
    blur_count = 0
    BLUR_THRESH = 22.0  # Calibrated for indoor plaster-wall architecture (motion-blurred < 15)

    for fp in saved_frames:
        img = cv2.imread(str(fp))
        if img is None:
            continue
        h, w = img.shape[:2]
        widths.append(w)
        heights.append(h)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        sh = _sharpness_score(gray)
        sharps.append(sh)
        if sh < BLUR_THRESH:
            blur_count += 1
        lumas.append(float(gray.mean()))
        for tid in _detect_apriltags(gray):
            tags_found.add(tid)

    n_valid = len(sharps)
    blur_pct = round(100.0 * blur_count / max(n_valid, 1), 1)
    exp_std = round(float(np.std(lumas)), 1) if lumas else 0.0
    med_sharp = round(float(np.median(sharps)), 1) if sharps else 0.0
    res_str = f"{int(np.median(widths))}x{int(np.median(heights))}" if widths else "0x0"

    reasons = []
    if n_valid == 0:
        verdict = "rejected"
        reasons.append("No readable image frames found in upload.")
    elif blur_pct > 35.0:
        verdict = "needs_reshoot"
        reasons.append(f"High motion blur ({blur_pct}% frames below sharpness threshold). Walk slower (~0.7 m/s) and lock shutter <= 1/120s.")
    elif exp_std > 32.0:
        verdict = "warn"
        reasons.append(f"Exposure swings detected (luma std={exp_std}). Lock AE/WB in camera SDK before capture.")
    else:
        verdict = "passed"
        reasons.append("Sharp keyframes & stable exposure ready for 3DGS reconstruction.")

    if not tags_found and vio_poses_count == 0:
        reasons.append("No AprilTag 36h11 or VIO poses detected (will align via visual MegaLoc overlap).")

    return {
        "verdict": verdict,
        "frames_extracted": n_valid,
        "blur_pct": blur_pct,
        "median_sharpness": med_sharp,
        "exposure_luma_std": exp_std,
        "resolution": res_str,
        "apriltags_detected": sorted(tags_found),
        "vio_poses_count": vio_poses_count,
        "notes": reasons,
    }

"""
Real-Time 6-DoF Visual Positioning System (VPS) Engine (< 300ms CPU):
  1. Spatial-pyramid global retrieval (Top-12 nearest DB views, < 1ms)
  2. OpenCV SIFT + BFMatcher Lowe's Ratio Test against pre-lifted metric 3D landmarks
  3. Per-floor independent EPnP-RANSAC + Levenberg-Marquardt pose refinement
Returns real metric 3D coordinates (x, y, z, yaw_deg, floor_index, inliers, confidence, latency_ms).
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import cv2
import numpy as np

from build_vps_index import FLOOR_LABELS, compute_global_descriptor


class LocalVPSEngine:
    def __init__(self, index_path: Path):
        self.index_path = index_path
        self.loaded = False
        self.sift = cv2.SIFT_create(nfeatures=900)
        self.bf = cv2.BFMatcher(cv2.NORM_L2)
        if index_path.is_file():
            self.load()

    def load(self):
        d = np.load(self.index_path, allow_pickle=False)
        self.global_descs = d["global_descs"].astype(np.float32)
        self.db_names = d["db_names"].tolist()
        self.db_floors = d["db_floors"].astype(np.int32)
        self.db_centers = d["db_centers"].astype(np.float32)
        self.offsets = d["offsets"].astype(np.int32)
        self.sift_descs = d["sift_descs"]  # uint8 (M, 128)
        self.sift_xyz = d["sift_xyz"].astype(np.float64)  # (M, 3)
        self.loaded = True

    def localize(
        self,
        img_bytes: bytes,
        floor_hint: int | None = None,
        fx: float | None = None,
        fy: float | None = None,
        cx: float | None = None,
        cy: float | None = None,
    ) -> dict:
        t0 = time.perf_counter()
        if not self.loaded:
            raise RuntimeError("VPS index not built yet.")

        arr = np.frombuffer(img_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("Could not decode uploaded image.")

        h0, w0 = bgr.shape[:2]
        sc = 480.0 / max(w0, h0)
        nw, nh = int(round(w0 * sc)), int(round(h0 * sc))
        small = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

        # 1. Global retrieval (Top-14 candidates; boost floor_hint if provided from mobile barometer)
        q_g = compute_global_descriptor(small)
        sims = self.global_descs @ q_g
        if floor_hint is not None and floor_hint in (0, 1, 2):
            sims = sims + np.where(self.db_floors == floor_hint, 0.08, 0.0)
        top_k = np.argsort(-sims)[:24]

        # 2. Extract query RootSIFT features (L1-norm + sqrt -> significantly tighter indoor matching!)
        q_kps, q_desc = self.sift.detectAndCompute(gray, None)
        if q_desc is None or len(q_kps) < 12:
            return {"ok": False, "error": "Too few visual features in image (try a less blurry photo).", "latency_ms": round((time.perf_counter() - t0) * 1000, 1)}
        q_desc = np.sqrt(q_desc / (q_desc.sum(axis=1, keepdims=True) + 1e-7))

        q_pts2d = np.array([kp.pt for kp in q_kps], dtype=np.float64)

        # 3. Match against Top-14 DB views and bucket 2D-3D correspondences per floor
        buckets: dict[int, tuple[list, list, list]] = {0: ([], [], []), 1: ([], [], []), 2: ([], [], [])}
        best_db_match = (int(top_k[0]), 0)

        for di in top_k:
            s0, s1 = int(self.offsets[di]), int(self.offsets[di + 1])
            d_desc = self.sift_descs[s0:s1].astype(np.float32)
            d_desc = np.sqrt(d_desc / (d_desc.sum(axis=1, keepdims=True) + 1e-7))
            d_xyz = self.sift_xyz[s0:s1]
            if len(d_desc) < 4:
                continue
            raw_m = self.bf.knnMatch(q_desc, d_desc, k=2)
            good = [m[0] for m in raw_m if len(m) == 2 and m[0].distance < 0.80 * m[1].distance]
            if len(good) > best_db_match[1]:
                best_db_match = (int(di), len(good))
            if len(good) < 6:
                continue
            fl = int(self.db_floors[di])
            for m in good:
                buckets[fl][0].append(q_pts2d[m.queryIdx])
                buckets[fl][1].append(d_xyz[m.trainIdx])
                buckets[fl][2].append(float(sims[di]))

        # Use exact mobile SDK intrinsics when provided; otherwise estimate from image size
        sx, sy = nw / float(w0), nh / float(h0)
        f_est = 0.82 * max(nw, nh)
        K = np.array([
            [fx * sx if fx else f_est, 0.0, cx * sx if cx else nw / 2.0],
            [0.0, fy * sy if fy else f_est, cy * sy if cy else nh / 2.0],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)
        dist_coeffs = np.zeros((4, 1), dtype=np.float64)

        # 4. Per-floor independent EPnP-RANSAC + LM refinement
        winner = None
        for fl, (p2, p3, _) in buckets.items():
            if len(p2) < 8:
                continue
            pts2 = np.asarray(p2, dtype=np.float64)
            pts3 = np.asarray(p3, dtype=np.float64)
            ok, rvec, tvec, inliers = cv2.solvePnPRansac(
                pts3, pts2, K, dist_coeffs,
                iterationsCount=1200,
                reprojectionError=8.0,
                confidence=0.995,
                flags=cv2.SOLVEPNP_EPNP,
            )
            if not ok or inliers is None or len(inliers) < 6:
                continue
            inl = inliers.ravel()
            try:
                rvec, tvec = cv2.solvePnPRefineLM(pts3[inl], pts2[inl], K, dist_coeffs, rvec, tvec)
            except Exception:
                pass
            R, _ = cv2.Rodrigues(rvec)
            C = (-R.T @ tvec.ravel())
            if not (np.isfinite(C).all() and -18 <= C[0] <= 18 and -2 <= C[1] <= 15 and -18 <= C[2] <= 18):
                continue
            n_inl = int(len(inl))
            if winner is None or n_inl > winner["inliers"]:
                fwd = R[2, :]
                yaw_deg = float(math.degrees(math.atan2(fwd[0], fwd[2])))
                # World-from-camera (OpenGL/ARCore/Three.js +Y up, -Z forward convention)
                R_w2c = R
                R_c2w_gl = np.column_stack([R_w2c[0, :], -R_w2c[1, :], -R_w2c[2, :]])
                T_c2w = np.eye(4, dtype=np.float64)
                T_c2w[:3, :3] = R_c2w_gl
                T_c2w[:3, 3] = C
                # Convert R_c2w_gl -> quaternion [qw, qx, qy, qz]
                tr = R_c2w_gl[0, 0] + R_c2w_gl[1, 1] + R_c2w_gl[2, 2]
                if tr > 0:
                    S = math.sqrt(tr + 1.0) * 2.0
                    qw, qx, qy, qz = 0.25 * S, (R_c2w_gl[2, 1] - R_c2w_gl[1, 2]) / S, (R_c2w_gl[0, 2] - R_c2w_gl[2, 0]) / S, (R_c2w_gl[1, 0] - R_c2w_gl[0, 1]) / S
                else:
                    vals, vecs = np.linalg.eigh(np.array([
                        [R_c2w_gl[0,0]-R_c2w_gl[1,1]-R_c2w_gl[2,2], R_c2w_gl[1,0]+R_c2w_gl[0,1], R_c2w_gl[2,0]+R_c2w_gl[0,2], R_c2w_gl[2,1]-R_c2w_gl[1,2]],
                        [R_c2w_gl[1,0]+R_c2w_gl[0,1], R_c2w_gl[1,1]-R_c2w_gl[0,0]-R_c2w_gl[2,2], R_c2w_gl[2,1]+R_c2w_gl[1,2], R_c2w_gl[0,2]-R_c2w_gl[2,0]],
                        [R_c2w_gl[2,0]+R_c2w_gl[0,2], R_c2w_gl[2,1]+R_c2w_gl[1,2], R_c2w_gl[2,2]-R_c2w_gl[0,0]-R_c2w_gl[1,1], R_c2w_gl[1,0]-R_c2w_gl[0,1]],
                        [R_c2w_gl[2,1]-R_c2w_gl[1,2], R_c2w_gl[0,2]-R_c2w_gl[2,0], R_c2w_gl[1,0]-R_c2w_gl[0,1], R_c2w_gl[0,0]+R_c2w_gl[1,1]+R_c2w_gl[2,2]],
                    ]) / 3.0)
                    q = vecs[:, np.argmax(vals)]
                    qx, qy, qz, qw = float(q[0]), float(q[1]), float(q[2]), float(q[3])
                if qw < 0:
                    qw, qx, qy, qz = -qw, -qx, -qy, -qz
                winner = {
                    "floor_index": fl,
                    "floor_label": FLOOR_LABELS[fl],
                    "position": [round(float(C[0]), 3), round(float(C[1]), 3), round(float(C[2]), 3)],
                    "quaternion_wxyz": [round(qw, 5), round(qx, 5), round(qy, 5), round(qz, 5)],
                    "matrix_4x4": [[round(float(v), 5) for v in row] for row in T_c2w.tolist()],
                    "look_dir": [round(float(fwd[0]), 4), round(float(fwd[1]), 4), round(float(fwd[2]), 4)],
                    "yaw_deg": round(yaw_deg, 1),
                    "inliers": n_inl,
                    "total_matches": int(len(p2)),
                    "method": "SIFT + 3DGS Z-Buffer + EPnP-RANSAC-LM",
                }

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        if winner is None:
            di = best_db_match[0]
            fl = int(self.db_floors[di])
            C = self.db_centers[di]
            T_fb = np.eye(4, dtype=np.float64)
            T_fb[:3, 3] = C
            return {
                "ok": True,
                "floor_index": fl,
                "floor_label": FLOOR_LABELS[fl],
                "position": [round(float(C[0]), 3), round(float(C[1]), 3), round(float(C[2]), 3)],
                "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
                "matrix_4x4": [[round(float(v), 5) for v in row] for row in T_fb.tolist()],
                "look_dir": [0.0, 0.0, -1.0],
                "yaw_deg": 0.0,
                "inliers": best_db_match[1],
                "total_matches": best_db_match[1],
                "confidence": round(float(np.clip(sims[di], 0.15, 0.55)), 2),
                "method": "Coarse Global Retrieval Fallback (Top-1 DB)",
                "nearest_db": self.db_names[di],
                "latency_ms": latency_ms,
            }

        conf = min(0.99, 0.45 + 0.54 * (1.0 - math.exp(-winner["inliers"] / 22.0)))
        winner.update({
            "ok": True,
            "confidence": round(conf, 2),
            "nearest_db": self.db_names[best_db_match[0]],
            "latency_ms": latency_ms,
        })
        return winner

"""
Self-contained Enterprise InstantGS + 6-DoF VPS (MegaLoc + DISK + LightGlue + 3DGS Z-Buffer)
remote execution script for Google Colab A100 (CUDA 13.0 compatible via micromamba CUDA 12.9).

Produces in /content/deliverables/:
  - building_twin_instantgs.spz          (~35-45 MB SPZ v3, 9x compressed)
  - cab_3floor_instantgs_quality.ply     (clean solid PLY)
  - cab_3floor_instantgs_tour.mp4        (3-floor H.264 walkthrough)
  - instantgs_benchmark_results.json     (Default vs Quality PSNR/SSIM/LPIPS/FPS/Time)
  - vps_localization_results.json        (LaMAR Enterprise 6-DoF VPS KPIs + per-query poses)
  - vps_overview_report.png              (GT vs InstantGS Render + Error + Spatial VPS Map + CDF)
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path


def run(cmd: str, cwd: str | None = None) -> None:
    print(f"\n$ {cmd}", flush=True)
    subprocess.run(cmd, shell=True, cwd=cwd, check=True)


def main() -> None:
    t_start = time.time()
    out_deliv = Path("/content/deliverables")
    out_deliv.mkdir(parents=True, exist_ok=True)

    # 1. Verify A100 GPU & install lightweight system/python deps
    import torch
    assert torch.cuda.is_available(), "No CUDA GPU!"
    cap = torch.cuda.get_device_capability(0)
    cc = f"{cap[0]}.{cap[1]}"
    print(f"[1/7] GPU: {torch.cuda.get_device_name(0)} | CC {cc} | Torch {torch.__version__} (CUDA {torch.version.cuda})", flush=True)
    assert cap >= (8, 0), f"InstantGS requires CC >= 8.0, got {cc}"

    run("apt-get -qq update && apt-get -qq install -y ninja-build libglfw3-dev glslang-tools libvulkan-dev libdeflate-dev libjpeg-turbo8-dev ffmpeg")
    run("ln -sf $(command -v glslang || command -v glslangValidator) /usr/local/bin/glslang")

    # Ensure Node 20+ for SparkJS SPZ v3
    node_ok = False
    if shutil.which("node"):
        ver = subprocess.check_output(["node", "-v"], text=True).strip()
        node_ok = int(ver.lstrip("v").split(".")[0]) >= 20
    if not node_ok:
        run("curl -fsSL https://deb.nodesource.com/setup_20.x | bash - >/dev/null 2>&1 && apt-get -qq install -y nodejs")

    run(f"{sys.executable} -m pip install -q lpips plyfile kornia opencv-python-headless scikit-learn scipy matplotlib imageio imageio-ffmpeg")

    # 2. Clone & build official jonggul2/InstantGS in CUDA 12.9 micromamba env (100% safe on Colab CUDA 13.0)
    print("\n[2/7] Cloning & compiling official jonggul2/InstantGS (CUDA 12.9 env)...", flush=True)
    if not Path("/usr/local/bin/micromamba").is_file():
        run("curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xvj -C /usr/local/bin --strip-components=1 bin/micromamba >/dev/null")
    run("rm -rf /content/InstantGS && git clone --depth 1 https://github.com/jonggul2/InstantGS.git /content/InstantGS")

    env_dir = Path("/content/mamba/envs/instantgs")
    if not (env_dir / "bin" / "python").is_file():
        run(
            f"TORCH_CUDA_ARCH_LIST='{cc}' MAMBA_ROOT_PREFIX=/content/mamba "
            f"micromamba create -y -p {env_dir} -f /content/InstantGS/environment.yml",
            cwd="/content/InstantGS",
        )
    igs_py = str(env_dir / "bin" / "python")
    run(f"{igs_py} -c \"import torch, instantgs; print('[OK] InstantGS:', torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))\"")

    # 3. Extract cab_3floor_instantgs.zip
    print("\n[3/7] Extracting cab_3floor_instantgs.zip...", flush=True)
    scene_dir = Path("/content/data/cab_3floor_instantgs")
    if scene_dir.exists():
        shutil.rmtree(scene_dir)
    scene_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile("/content/cab_3floor_instantgs.zip", "r") as zf:
        zf.extractall(scene_dir)
    print("  Extracted images:", len(list((scene_dir / "images").glob("*.jpg"))), flush=True)

    # 4. Train InstantGS Default (1000 iters) + Quality (1600 iters, SH3) & Render
    print("\n[4/7] Training InstantGS Default & Quality on NVIDIA A100...", flush=True)
    run("rm -rf /content/output/cab_default /content/output/cab_quality")
    run(
        f"{igs_py} -u train.py -s {scene_dir} -m /content/output/cab_default --eval -i images "
        f"--iterations 1000 --compact_box_mult 0.25 --lambda_dssim 0.65",
        cwd="/content/InstantGS",
    )
    run(f"{igs_py} -u render.py -m /content/output/cab_default --iteration 1000", cwd="/content/InstantGS")

    run(
        f"{igs_py} -u train.py -s {scene_dir} -m /content/output/cab_quality --eval -i images "
        f"--iterations 1600 --batch_sizes 8 2 --batch_size_until_iter 900 "
        f"--res_downscales 8 4 2 --res_downscale_until_iter 400 500 750 "
        f"--sh_degree_iterations 50 150 300 --structure_densification_interval 100 --densify_until_iter 900 "
        f"--prune_iterations 400 450 500 550 600 650 700 750 800 850 900 950 1000 "
        f"--prune_min_opacity 0.01 --optimizer_prune_fraction 0.1 --lambda_opacity_entropy 0.001 "
        f"--densify_grad_consistency_threshold_mult 1.15 --structure_child_scale_power 0.5 "
        f"--densify_child_shrink 0.2 --densify_child_opacity_scale 0.5 --position_lr_final 0.000001 "
        f"--scaling_lr_init 0.02 --scaling_lr_final 0.005 --compact_box_mult 0.25 --lambda_dssim 0.65 --lambda_l2 50",
        cwd="/content/InstantGS",
    )
    run(f"{igs_py} -u render.py -m /content/output/cab_quality --iteration 1600 --render_train", cwd="/content/InstantGS")

    res_def = json.loads(Path("/content/output/cab_default/results.json").read_text())["ours_1000"]
    res_qua = json.loads(Path("/content/output/cab_quality/results.json").read_text())["ours_1600"]
    (out_deliv / "instantgs_benchmark_results.json").write_text(
        json.dumps({"instantgs_default": res_def, "instantgs_quality": res_qua}, indent=2)
    )
    print(f"  Default: {res_def['train_time_sec']:.2f}s | PSNR {res_def['PSNR']:.2f} | SSIM {res_def['SSIM']:.4f} | N={int(res_def['gaussian_number']):,}", flush=True)
    print(f"  Quality: {res_qua['train_time_sec']:.2f}s | PSNR {res_qua['PSNR']:.2f} | SSIM {res_qua['SSIM']:.4f} | N={int(res_qua['gaussian_number']):,}", flush=True)

    # 5. Enterprise 6-DoF Visual Localization (MegaLoc + DISK + LightGlue + 3DGS Z-Buffer + EPnP-RANSAC-LM)
    print("\n[5/7] Running Enterprise 6-DoF Visual Localization (MegaLoc + DISK + LightGlue + 3DGS Z-Buffer)...", flush=True)
    import cv2
    import numpy as np
    import torch.nn.functional as F
    import torchvision.transforms as T
    import kornia as K
    import kornia.feature as KF
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image, ImageDraw
    from plyfile import PlyData, PlyElement
    from sklearn.cluster import KMeans
    import imageio.v2 as imageio

    sys.path.insert(0, "/content/InstantGS")
    from utils.colmap import qvec2rotmat, read_extrinsics_binary, read_intrinsics_binary, read_points3d_binary

    cams = read_intrinsics_binary(str(scene_dir / "sparse/0/cameras.bin"))
    extr = read_extrinsics_binary(str(scene_dir / "sparse/0/images.bin"))
    sfm_xyz, _ = read_points3d_binary(str(scene_dir / "sparse/0/points3D.bin"))
    extr_list = sorted(extr.values(), key=lambda im: im.name)

    cam_R, cam_t, cam_centers, cam_names, cam_ids = [], [], [], [], []
    for im in extr_list:
        R = qvec2rotmat(np.asarray(im.qvec, dtype=np.float64))
        t = np.asarray(im.tvec, dtype=np.float64)
        cam_R.append(R); cam_t.append(t); cam_centers.append(-R.T @ t)
        cam_names.append(im.name); cam_ids.append(im.camera_id)
    cam_R, cam_t, cam_centers = np.asarray(cam_R), np.asarray(cam_t), np.asarray(cam_centers)

    km = KMeans(n_clusters=3, n_init=20, random_state=42).fit(cam_centers[:, [1]])
    order = np.argsort(km.cluster_centers_.ravel())
    remap = {old: new for new, old in enumerate(order)}
    floor_ids = np.array([remap[lbl] for lbl in km.labels_])
    floor_y_means = [float(cam_centers[floor_ids == i, 1].mean()) for i in range(3)]

    device = torch.device("cuda")
    try:
        ret_model = torch.hub.load("gmberton/MegaLoc", "get_trained_model", verbose=False).eval().to(device)
        ret_name, ret_size = "MegaLoc (LaMAR SOTA)", (322, 322)
    except Exception as e:
        print(f"  MegaLoc fallback -> DINOv2 ({e})", flush=True)
        ret_model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", verbose=False).eval().to(device)
        ret_name, ret_size = "DINOv2 ViT-S/14", (224, 224)
    print(f"  Retriever: {ret_name}", flush=True)

    disk = KF.DISK.from_pretrained("depth").eval().to(device)
    lightglue = KF.LightGlue("disk").eval().to(device)

    query_indices = list(range(0, len(extr_list), 8))
    db_indices = [i for i in range(len(extr_list)) if i % 8 != 0]

    raw_ply = Path("/content/output/cab_quality/point_cloud/iteration_1600/point_cloud.ply")
    ply = PlyData.read(str(raw_ply))
    vv = ply["vertex"].data
    gs_xyz = np.column_stack([vv["x"], vv["y"], vv["z"]]).astype(np.float32)
    gs_op = 1.0 / (1.0 + np.exp(-np.clip(vv["opacity"], -20, 20)))
    surf_xyz = torch.from_numpy(gs_xyz[np.all(np.isfinite(gs_xyz), axis=1) & (gs_op >= 0.25)]).to(device)

    ret_tf = T.Compose([
        T.Resize(ret_size, interpolation=T.InterpolationMode.BICUBIC, antialias=True),
        T.ToTensor(),
        T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])

    @torch.inference_mode()
    def embed_global(indices):
        vecs = []
        for s in range(0, len(indices), 32):
            batch = [ret_tf(Image.open(scene_dir / "images" / cam_names[idx]).convert("RGB")) for idx in indices[s:s + 32]]
            vecs.append(F.normalize(ret_model(torch.stack(batch).to(device)), dim=-1))
        return torch.cat(vecs, dim=0)

    db_embs = embed_global(db_indices)
    q_embs = embed_global(query_indices)
    sim_mat = q_embs @ db_embs.T

    def get_K_scaled(cam_obj, sc):
        fx, fy, cx, cy = cam_obj.params[:4]
        return np.array([[fx * sc, 0.0, cx * sc], [0.0, fy * sc, cy * sc], [0.0, 0.0, 1.0]], dtype=np.float64)

    def load_ten(idx):
        pil = Image.open(scene_dir / "images" / cam_names[idx]).convert("RGB")
        w0, h0 = pil.size
        sc = 640.0 / max(w0, h0)
        nw, nh = int(round(w0 * sc)), int(round(h0 * sc))
        arr = np.asarray(pil.resize((nw, nh), Image.Resampling.BILINEAR))
        return K.image_to_tensor(arr).float().unsqueeze(0).to(device) / 255.0, sc, nw, nh

    @torch.inference_mode()
    def zbuffer_depth(db_idx, sc, nw, nh):
        R = torch.from_numpy(cam_R[db_idx]).float().to(device)
        t = torch.from_numpy(cam_t[db_idx]).float().to(device)
        fx, fy, cx, cy = [float(p) * sc for p in cams[cam_ids[db_idx]].params[:4]]
        pts_c = surf_xyz @ R.T + t
        z = pts_c[:, 2]
        m = (z > 0.25) & (z < 28.0)
        pts_c, z = pts_c[m], z[m]
        u = torch.round(fx * (pts_c[:, 0] / z) + cx).long()
        v = torch.round(fy * (pts_c[:, 1] / z) + cy).long()
        ok = (u >= 0) & (u < nw) & (v >= 0) & (v < nh)
        u, v, z = u[ok], v[ok], z[ok]
        depth = torch.full((nh * nw,), 1e6, device=device, dtype=torch.float32)
        for dy in (-1, 0, 1):
            vy = torch.clamp(v + dy, 0, nh - 1)
            for dx in (-1, 0, 1):
                ux = torch.clamp(u + dx, 0, nw - 1)
                depth.scatter_reduce_(0, vy * nw + ux, z, reduce="amin", include_self=True)
        return depth.view(nh, nw).cpu().numpy()

    db_cache = {}
    @torch.inference_mode()
    def get_db(db_idx):
        if db_idx not in db_cache:
            ten, sc, nw, nh = load_ten(db_idx)
            f = disk(ten, 1536, pad_if_not_divisible=True)[0]
            db_cache[db_idx] = (f.keypoints, f.descriptors, sc, nw, nh, zbuffer_depth(db_idx, sc, nw, nh))
        return db_cache[db_idx]

    vps_results = []
    for qi, g_idx in enumerate(query_indices):
        tq0 = time.perf_counter()
        q_ten, q_sc, q_nw, q_nh = load_ten(g_idx)
        with torch.inference_mode():
            qf = disk(q_ten, 1536, pad_if_not_divisible=True)[0]
        topk = torch.topk(sim_mat[qi], k=3).indices.cpu().tolist()
        p2_all, p3_all = [], []
        for db_loc in topk:
            db_idx = db_indices[db_loc]
            d_kps, d_descs, d_sc, d_nw, d_nh, d_depth = get_db(db_idx)
            with torch.inference_mode():
                out = lightglue({
                    "image0": {"keypoints": qf.keypoints[None], "descriptors": qf.descriptors[None], "image": q_ten},
                    "image1": {"keypoints": d_kps[None], "descriptors": d_descs[None], "image_size": torch.tensor([[d_nw, d_nh]], device=device, dtype=torch.float32)},
                })
            m0 = out["matches0"][0]
            vm = m0 > -1
            qi_m, di_m = torch.where(vm)[0], m0[vm]
            if len(qi_m) < 8:
                continue
            mk_q, mk_d = qf.keypoints[qi_m].cpu().numpy(), d_kps[di_m].cpu().numpy()
            du = np.clip(np.round(mk_d[:, 0]).astype(int), 0, d_nw - 1)
            dv = np.clip(np.round(mk_d[:, 1]).astype(int), 0, d_nh - 1)
            K_d = get_K_scaled(cams[cam_ids[db_idx]], d_sc)
            fx_d, fy_d, cx_d, cy_d = K_d[0, 0], K_d[1, 1], K_d[0, 2], K_d[1, 2]
            R_d, t_d = cam_R[db_idx], cam_t[db_idx]
            for (qx, qy), (ux, uy) in zip(mk_q, zip(du, dv)):
                patch = d_depth[max(0, uy - 2):min(d_nh, uy + 3), max(0, ux - 2):min(d_nw, ux + 3)]
                good = patch[patch < 1e5]
                if len(good) == 0:
                    continue
                zv = float(np.median(good))
                Xw = R_d.T @ (np.array([(ux - cx_d) * zv / fx_d, (uy - cy_d) * zv / fy_d, zv]) - t_d)
                p2_all.append([qx, qy]); p3_all.append(Xw)

        K_q = get_K_scaled(cams[cam_ids[g_idx]], q_sc)
        gt_R, gt_C, gt_fl = cam_R[g_idx], cam_centers[g_idx], int(floor_ids[g_idx])
        ok_pose, t_err, r_err, n_inl, est_C, est_fl = False, 999.0, 180.0, 0, None, -1
        if len(p2_all) >= 12:
            p2, p3 = np.asarray(p2_all, dtype=np.float64), np.asarray(p3_all, dtype=np.float64)
            ok, rvec, tvec, inl = cv2.solvePnPRansac(p3, p2, K_q, None, iterationsCount=2000, reprojectionError=6.0, confidence=0.999, flags=cv2.SOLVEPNP_EPNP)
            if ok and inl is not None and len(inl) >= 8:
                ii = inl.ravel()
                rvec, tvec = cv2.solvePnPRefineLM(p3[ii], p2[ii], K_q, None, rvec, tvec)
                est_R, _ = cv2.Rodrigues(rvec)
                est_C = -est_R.T @ tvec.ravel()
                t_err = float(np.linalg.norm(est_C - gt_C) * 100.0)
                r_err = float(np.degrees(np.arccos(np.clip((np.trace(est_R @ gt_R.T) - 1.0) / 2.0, -1.0, 1.0))))
                n_inl = int(len(ii))
                est_fl = int(np.argmin([abs(float(est_C[1]) - ym) for ym in floor_y_means]))
                ok_pose = True
        vps_results.append({
            "query_idx": qi, "image_name": cam_names[g_idx], "success": ok_pose,
            "t_err_cm": round(t_err, 2), "r_err_deg": round(r_err, 2), "inliers": n_inl,
            "gt_floor": gt_fl + 1, "est_floor": est_fl + 1 if ok_pose else -1,
            "floor_correct": bool(ok_pose and est_fl == gt_fl),
            "latency_ms": round((time.perf_counter() - tq0) * 1000.0, 1),
            "gt_pos": [round(float(x), 3) for x in gt_C],
            "est_pos": [round(float(x), 3) for x in est_C] if est_C is not None else None,
        })

    te = np.array([r["t_err_cm"] for r in vps_results])
    re = np.array([r["r_err_deg"] for r in vps_results])
    vps_summary = {
        "framework": f"Enterprise SplatHLoc VPS ({ret_name} + DISK + LightGlue + InstantGS Z-Buffer + EPnP-RANSAC-LM)",
        "num_database_frames": len(db_indices), "num_query_frames": len(query_indices),
        "median_translation_err_cm": round(float(np.median(te)), 2),
        "median_rotation_err_deg": round(float(np.median(re)), 2),
        "recall_10cm_1deg_pct": round(float(np.mean((te <= 10) & (re <= 1)) * 100), 1),
        "recall_25cm_2deg_pct": round(float(np.mean((te <= 25) & (re <= 2)) * 100), 1),
        "recall_50cm_5deg_pct": round(float(np.mean((te <= 50) & (re <= 5)) * 100), 1),
        "floor_classification_acc_pct": round(float(np.mean([r["floor_correct"] for r in vps_results]) * 100), 1),
        "avg_latency_ms": round(float(np.mean([r["latency_ms"] for r in vps_results])), 1),
        "queries": vps_results,
    }
    (out_deliv / "vps_localization_results.json").write_text(json.dumps(vps_summary, indent=2))
    print(f"  [VPS KPIs] Med Δt={vps_summary['median_translation_err_cm']}cm | Med ΔR={vps_summary['median_rotation_err_deg']}° | R@25cm={vps_summary['recall_25cm_2deg_pct']}% | FloorAcc={vps_summary['floor_classification_acc_pct']}% | {vps_summary['avg_latency_ms']}ms/q", flush=True)

    # Save visual report PNG (GT vs InstantGS Render + Spatial VPS Map + CDF)
    gt_dir = Path("/content/output/cab_quality/test/ours_1600/gt")
    rn_dir = Path("/content/output/cab_quality/test/ours_1600/renders")
    gt_files = sorted(gt_dir.glob("*.png"))
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), dpi=130)
    for col, idx in enumerate(np.linspace(0, len(gt_files) - 1, 3, dtype=int)):
        fn = gt_files[idx].name
        rn = np.asarray(Image.open(rn_dir / fn))
        gt = np.asarray(Image.open(gt_dir / fn))
        psnr = -10.0 * np.log10(max(float(np.mean(((gt - rn) / 255.0) ** 2)), 1e-10))
        axes[0, col].imshow(rn)
        axes[0, col].set_title(f"InstantGS Quality Render #{idx} · {psnr:.1f} dB", fontsize=10, fontweight="bold")
        axes[0, col].axis("off")

    axes[1, 0].scatter(sfm_xyz[::4, 0], sfm_xyz[::4, 2], s=0.35, c="#94a3b8", alpha=0.25)
    for r in vps_results:
        if r["est_pos"] is not None:
            col = "#10b981" if r["t_err_cm"] <= 25 else ("#f59e0b" if r["t_err_cm"] <= 50 else "#ef4444")
            axes[1, 0].plot([r["gt_pos"][0], r["est_pos"][0]], [r["gt_pos"][2], r["est_pos"][2]], color=col, lw=1.1)
            axes[1, 0].scatter([r["est_pos"][0]], [r["est_pos"][2]], s=20, color=col)
    axes[1, 0].set_title(f"3-Floor VPS Map · Floor Acc {vps_summary['floor_classification_acc_pct']}%", fontsize=10, fontweight="bold")
    axes[1, 0].axis("equal")

    st = np.sort(np.minimum(te, 150.0))
    axes[1, 1].plot(st, np.arange(1, len(st) + 1) / len(st) * 100.0, color="#c83e2b", lw=2.4)
    axes[1, 1].axvline(25, color="#64748b", ls="--")
    axes[1, 1].set_title(f"6-DoF Error CDF · Med {vps_summary['median_translation_err_cm']} cm", fontsize=10, fontweight="bold")
    axes[1, 1].set_xlabel("Error (cm)"); axes[1, 1].set_ylabel("Queries (%)"); axes[1, 1].grid(alpha=0.25)

    axes[1, 2].bar(["Default", "Quality"], [res_def["PSNR"], res_qua["PSNR"]], color=["#64748b", "#c83e2b"], width=0.5)
    axes[1, 2].set_title(f"PSNR: {res_def['PSNR']:.2f} vs {res_qua['PSNR']:.2f} dB", fontsize=10, fontweight="bold")
    axes[1, 2].grid(axis="y", alpha=0.25)
    plt.tight_layout()
    fig.savefig(out_deliv / "vps_overview_report.png")
    plt.close(fig)

    # 6. Wall-preserving Prune + SPZ v3 compression (SparkJS)
    print("\n[6/7] Pruning outliers & transcoding PLY -> SPZ v3...", flush=True)
    bmin = np.percentile(sfm_xyz, 0.5, axis=0) - 3.0
    bmax = np.percentile(sfm_xyz, 99.5, axis=0) + 3.0
    smax = np.exp(np.maximum.reduce([vv["scale_0"], vv["scale_1"], vv["scale_2"]]))
    keep = np.all(np.isfinite(gs_xyz), axis=1) & np.all((gs_xyz >= bmin) & (gs_xyz <= bmax), axis=1) & (gs_op >= 0.015) & (smax <= 2.2)
    clean_ply = out_deliv / "cab_3floor_instantgs_quality.ply"
    PlyData([PlyElement.describe(vv[keep], "vertex")], text=False).write(str(clean_ply))
    print(f"  Pruned: {len(vv):,} -> {int(keep.sum()):,} solid splats ({clean_ply.stat().st_size/1e6:.1f} MB)", flush=True)

    spz_work = Path("/content/spz_tool")
    spz_work.mkdir(exist_ok=True)
    (spz_work / "package.json").write_text(json.dumps({"type": "module", "dependencies": {"@sparkjsdev/spark": "^2.5.0"}}))
    run("npm install --silent", cwd=str(spz_work))
    (spz_work / "transcode.mjs").write_text(
        "import fs from 'node:fs'; import { transcodeSpz } from '@sparkjsdev/spark';\n"
        "const [i, o] = process.argv.slice(2); const b = fs.readFileSync(i);\n"
        "const { fileBytes } = await transcodeSpz({ inputs: [{ fileBytes: new Uint8Array(b.buffer, b.byteOffset, b.byteLength), pathOrUrl: 'm.ply' }], maxSh: 3, fractionalBits: 12, opacityThreshold: 0.04, version: 3 });\n"
        "fs.writeFileSync(o, Buffer.from(fileBytes));\n"
        "console.log(`SPZ v3: ${(fileBytes.length/1e6).toFixed(2)} MB (${(b.length/fileBytes.length).toFixed(1)}x)`);\n"
    )
    run(f"node transcode.mjs {clean_ply} {out_deliv / 'building_twin_instantgs.spz'}", cwd=str(spz_work))

    # 7. Assemble 3-Floor Walkthrough MP4
    print("\n[7/7] Rendering 3-floor walkthrough MP4...", flush=True)
    frames = sorted(Path("/content/output/cab_quality/train/ours_1600/renders").glob("*.png"))
    selected = frames[::max(1, len(frames) // 160)]
    mp4_path = out_deliv / "cab_3floor_instantgs_tour.mp4"
    writer = imageio.get_writer(str(mp4_path), fps=15, codec="libx264", quality=8, macro_block_size=16)
    for i, fp in enumerate(selected):
        im = Image.open(fp).convert("RGB")
        nh = 720
        nw = int(round(im.size[0] * (nh / im.size[1]))) & ~1
        im = im.resize((nw, nh), Image.Resampling.LANCZOS)
        d = ImageDraw.Draw(im)
        d.rounded_rectangle([16, 16, 370, 48], radius=12, fill=(18, 21, 28))
        d.text((28, 25), f"CAB 3-Floor InstantGS A100 · {i+1:03d}/{len(selected)}", fill=(255, 255, 255))
        writer.append_data(np.asarray(im))
    writer.close()

    print(f"\n[DONE] Total A100 wall time: {time.time() - t_start:.1f}s", flush=True)
    for p in sorted(out_deliv.iterdir()):
        print(f"  DELIVERABLE: {p.name} ({p.stat().st_size / 1e6:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()

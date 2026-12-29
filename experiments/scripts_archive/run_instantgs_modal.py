"""
Run official jonggul2/InstantGS (Quality Preset) on a real Cloud NVIDIA GPU via Modal!
Trains the 3-floor ETH Zurich CAB Building in ~2-5 seconds on an NVIDIA L4 / A100 / H100,
downloads point_cloud.ply back to this Windows PC, transcodes to SPZ v3, and updates the
Three.js Digital Twin viewer at http://localhost:5173/.

First-time setup (uses Modal's free $30/month starter credit — 1 run costs ~$0.02):
  1. .venv\\Scripts\\modal.exe setup
  2. .venv\\Scripts\\modal.exe run scripts\\run_instantgs_modal.py --gpu L4
     (or --gpu A100-40GB / --gpu H100)
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent
ZIP_LOCAL = ROOT / "outputs" / "cab_3floor_instantgs.zip"
OUT_DIR = ROOT / "outputs" / "instantgs_run"

app = modal.App("cab-building-instantgs")

# Exact Linux + CUDA 12.9 + PyTorch 2.8 + official jonggul2/InstantGS build
instantgs_image = (
    modal.Image.from_registry("nvidia/cuda:12.9.0-devel-ubuntu24.04", add_python="3.11")
    .apt_install(
        "git",
        "build-essential",
        "ninja-build",
        "libglfw3-dev",
        "glslang-tools",
        "libvulkan-dev",
        "libdeflate-dev",
        "libjpeg-turbo8-dev",
        "unzip",
    )
    .pip_install(
        "torch==2.8.0",
        "torchvision",
        index_url="https://download.pytorch.org/whl/cu129",
    )
    .pip_install("numpy", "pillow", "plyfile", "lpips", "setuptools", "wheel")
    .run_commands(
        "ln -sf $(command -v glslang || command -v glslangValidator) /usr/local/bin/glslang",
        "git clone --depth 1 https://github.com/jonggul2/InstantGS.git /opt/InstantGS",
        # Compile CUDA extensions for Ampere (8.0), Ada L4/4090 (8.9), Hopper H100 (9.0)
        "cd /opt/InstantGS && CUDA_HOME=/usr/local/cuda LIBRARY_PATH=/usr/local/cuda/lib64 "
        "TORCH_CUDA_ARCH_LIST='8.0;8.6;8.9;9.0' MAX_JOBS=8 pip install --no-build-isolation --no-deps .",
    )
)

QUALITY_FLAGS = [
    "--iterations", "1600",
    "--batch_sizes", "8", "2",
    "--batch_size_until_iter", "900",
    "--res_downscales", "8", "4", "2",
    "--res_downscale_until_iter", "400", "500", "750",
    "--sh_degree_iterations", "50", "150", "300",
    "--structure_densification_interval", "100",
    "--densify_until_iter", "900",
    "--prune_iterations",
    "400", "450", "500", "550", "600", "650", "700", "750", "800", "850", "900", "950", "1000",
    "--prune_min_opacity", "0.01",
    "--optimizer_prune_fraction", "0.1",
    "--lambda_opacity_entropy", "0.001",
    "--densify_grad_consistency_threshold_mult", "1.15",
    "--structure_child_scale_power", "0.5",
    "--densify_child_shrink", "0.2",
    "--densify_child_opacity_scale", "0.5",
    "--position_lr_final", "0.000001",
    "--scaling_lr_init", "0.02",
    "--scaling_lr_final", "0.005",
    "-i", "images",
    "--compact_box_mult", "0.25",
    "--lambda_dssim", "0.65",
    "--lambda_l2", "50",
]


def _run_training(dataset_zip: bytes, preset: str) -> tuple[bytes, str]:
    import shutil
    import tempfile
    import zipfile

    work = Path(tempfile.mkdtemp(prefix="instantgs_cab_"))
    scene_dir = work / "cab_3floor"
    model_dir = work / "output"
    zip_path = work / "dataset.zip"
    zip_path.write_bytes(dataset_zip)

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(scene_dir)

    cmd = [
        sys.executable,
        "-u",
        "/opt/InstantGS/train.py",
        "-s",
        str(scene_dir),
        "-m",
        str(model_dir),
        "--eval",
    ]
    if preset == "quality":
        cmd.extend(QUALITY_FLAGS)
        iter_num = 1600
    else:
        cmd.extend(["-i", "images", "--compact_box_mult", "0.25", "--lambda_dssim", "0.65"])
        iter_num = 1000

    print("[InstantGS] Running:", " ".join(cmd))
    subprocess.run(cmd, cwd="/opt/InstantGS", check=True)

    ply_path = model_dir / "point_cloud" / f"iteration_{iter_num}" / "point_cloud.ply"
    results_path = model_dir / "results.json"
    ply_bytes = ply_path.read_bytes()
    results_txt = results_path.read_text(encoding="utf-8") if results_path.is_file() else "{}"
    shutil.rmtree(work, ignore_errors=True)
    return ply_bytes, results_txt


@app.function(image=instantgs_image, gpu="L4", timeout=600)
def train_l4(dataset_zip: bytes, preset: str = "quality") -> tuple[bytes, str]:
    return _run_training(dataset_zip, preset)


@app.function(image=instantgs_image, gpu="A100-40GB", timeout=600)
def train_a100(dataset_zip: bytes, preset: str = "quality") -> tuple[bytes, str]:
    return _run_training(dataset_zip, preset)


@app.function(image=instantgs_image, gpu="H100", timeout=600)
def train_h100(dataset_zip: bytes, preset: str = "quality") -> tuple[bytes, str]:
    return _run_training(dataset_zip, preset)


@app.local_entrypoint()
def main(gpu: str = "L4", preset: str = "quality"):
    if not ZIP_LOCAL.is_file():
        print("[Prep] Building InstantGS-compatible flat COLMAP package...")
        subprocess.run([sys.executable, str(ROOT / "scripts" / "prepare_instantgs_dataset.py")], check=True)

    print(f"[Upload] Sending {ZIP_LOCAL.name} ({ZIP_LOCAL.stat().st_size / 1e6:.1f} MB) to Modal GPU={gpu} ({preset})...")
    payload = ZIP_LOCAL.read_bytes()

    fn_map = {"L4": train_l4, "A100": train_a100, "A100-40GB": train_a100, "H100": train_h100}
    if gpu not in fn_map:
        raise ValueError(f"Unsupported --gpu={gpu!r}. Choose from: {list(fn_map)}")

    ply_bytes, results_txt = fn_map[gpu].remote(payload, preset)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ply_out = OUT_DIR / f"cab_3floor_instantgs_{preset}.ply"
    res_out = OUT_DIR / "results.json"
    ply_out.write_bytes(ply_bytes)
    res_out.write_text(results_txt, encoding="utf-8")
    print(f"[OK] Downloaded InstantGS PLY: {ply_out} ({len(ply_bytes) / 1e6:.1f} MB)")
    print("[Metrics]", results_txt)

    # Automatically transcode to SPZ v3 and mount into http://localhost:5173/
    subprocess.run([sys.executable, str(ROOT / "scripts" / "import_instantgs_ply.py"), str(ply_out)], check=True)

# Spatial Twin 4K — Multi-Floor Digital Twin & 6-DoF Visual Localization Platform

A lightweight, enterprise-ready **4K Multi-Floor Spatial Walkthrough & 6-DoF Visual Localization (VPS)** platform built with **Three.js + Two-Point Architectural Shift-Lens + AMD FidelityFX CAS + FastAPI + Jenkins CI**, backed by an empirical benchmark across **8 reconstruction/restoration algorithms**, **6 open-source restoration models**, and **6 indoor 360° datasets**.

---

## Live 3-Building 4K Showcase

![Live 3-Building 4K Web Viewer Showcase](experiments/visual_reports/live_multi_building_showcase.png)

Includes **3 walkable buildings (`110 × 4096×2048` panoramas)** with interactive 2D floor plans, vertical `3F / 2F / 1F` floor elevator, and a `133.95 KB` gzipped Three.js production bundle:
1. **Modern 3-Floor Residence (`Matterport3D 1LXtFkjw3qL`)** — 3 floors, 42 native 4K real-photo viewpoints, `R_c2w` world-aligned (`4K sharpness = 388.3`)
2. **Luxury Modern Suite (`Matterport3D 17DRP5sb8fy`)** — 40 native 4K real-photo viewpoints (`4K sharpness = 579.3`, sharpest)
3. **ETH Zurich CAB 3-Floor (`LaMAR CAB` + `Difix3D+` + `4xNomosWebPhoto_RealPLKSR`)** — 28 curated main-atrium viewpoints across 3 floors

---

## Research & Restoration Visual Results

### 1. 6 Open-Source 360° Indoor Datasets Head-to-Head
![6-Dataset Sharpness Benchmark](experiments/visual_reports/multi_dataset_sharpness_benchmark.png)

### 2. Blind-Gap Restoration: NVIDIA Difix3D+ → `4xNomosWebPhoto_RealPLKSR` (`1536×1536` on AMD RX 7800 XT DirectML)
![Before vs After Difix3D+ and RealPLKSR-4x](experiments/visual_reports/plan_a_before_after_difix.png)

### 3. 6 Open-Source Restoration Models Benchmarked on Worst Blurry Regions
![6 Open-Source SR Models Head-to-Head](experiments/visual_reports/opensource_sr_head2head.png)

Full measured metrics (PSNR, SSIM, Laplacian sharpness, latency, VPS recall) are documented in [`experiments/BENCHMARK_SUMMARY.md`](experiments/BENCHMARK_SUMMARY.md) and [`ROADMAP.md`](ROADMAP.md).

---

## Repository Layout

```text
.
├── digital-twin-web/        # MAIN Frontend (Three.js + 4K Shift-Lens + AMD CAS + Floor Plans)
├── platform-api/            # MAIN Backend (FastAPI + 6-DoF VPS + Multi-Floor A* Router + Capture QA)
├── scripts/                 # Active production pipelines (MP3D 4K builder, Difix3D+, RealPLKSR DirectML)
├── tests/                   # Automated CI suite (asset integrity, API/router unit, Playwright WebGL2 E2E)
├── experiments/             # Preserved R&D archive (benchmarks/, visual_reports/, notebooks/, scripts_archive/)
├── Jenkinsfile              # Declarative Jenkins CI/CD pipeline (build, test, E2E, archive dist)
└── ROADMAP.md               # Phased launch plan & Next-Gen Spatial AI differentiation vs Street View
```

---

## Quick Start

### 1. Run the 4K Web Viewer
```bash
cd digital-twin-web
npm install
npm run dev
# Open http://localhost:5173/
```

### 2. Run the Backend VPS & Multi-Floor Routing API
```bash
uvicorn app:app --app-dir platform-api --host 127.0.0.1 --port 8088
```

### 3. Run the Full Automated CI Test Suite (Same as `Jenkinsfile`)
```bash
python -m unittest discover -s tests -p "test_*.py" -v
cd digital-twin-web && npm run build
```

---

## Credits & Acknowledgments

This project builds upon and benchmarks the following open-source datasets, research papers, models, and libraries. All credit for the original datasets, pretrained weights, and core frameworks belongs to their respective authors:

### Datasets
- **Matterport3D** — Angel Chang, Angela Dai, Thomas Funkhouser, Maciej Halber, Matthias Nießner, Manolis Savva, Shuran Song, Andy Zeng, Yinda Zhang (*"Matterport3D: Learning from RGB-D Data in Indoor Environments"*, 3DV 2017). Skybox scans (`1LXtFkjw3qL`, `17DRP5sb8fy`) via [`VLN-Aegis/Matterport3D-Scans`](https://huggingface.co/datasets/VLN-Aegis/Matterport3D-Scans) and connectivity graphs from [`peteanderson80/Matterport3DSimulator`](https://github.com/peteanderson80/Matterport3DSimulator).
- **LaMAR (ETH Zurich CAB Building)** — Paul-Edouard Sarlin, Mihai Dusmanu, Johannes L. Schönberger, Pablo Speciale, Lukas Gruber, Viktor Larsson, Ondrej Miksik, Marc Pollefeys (*"LaMAR: Benchmarking Localization and Mapping for Augmented Reality"*, ECCV 2022, ETH Zurich & Microsoft).
- **Deep Blending (`drjohnson`)** — Peter Hedman et al., SIGGRAPH Asia 2018 (used for 30+ dB 3DGS engine validation).

### Models & Research Papers
- **NVIDIA Difix3D+** — Jay Zhangjie Wu et al. (*"Difix3D+: Improving 3D Reconstructions with Single-Step Diffusion Models"*, CVPR 2025 Oral) — [`nv-tlabs/Difix3D`](https://github.com/nv-tlabs/Difix3D), [`nvidia/difix_ref`](https://huggingface.co/nvidia/difix_ref).
- **RealPLKSR / NomosWebPhoto / DAT2 / HAT / SPAN Restoration Models** — Philip Hofmann (**Phips**) & OpenModelDB community ([`Phips/4xNomosWebPhoto_RealPLKSR`](https://huggingface.co/Phips/4xNomosWebPhoto_RealPLKSR), [`Phips/4xRealWebPhoto_v4_dat2`](https://huggingface.co/Phips/4xRealWebPhoto_v4_dat2), [`Phips/4xNomos8kSCHAT-L`](https://huggingface.co/Phips/4xNomos8kSCHAT-L)) loaded via **Spandrel** ([`chaiNNer-org/spandrel`](https://github.com/chaiNNer-org/spandrel)).
- **DMap (`Pi4 + dsolve`)** — ETH Zurich Computer Vision & Geometry Group ([`cvg/dmap`](https://github.com/cvg/dmap)).
- **Brush** ([`ArthurBrussee/brush`](https://github.com/ArthurBrussee/brush)), **gsplat** ([`nerfstudio-project/gsplat`](https://github.com/nerfstudio-project/gsplat)), and **Niantic SPZ** ([`nianticlabs/spz`](https://github.com/nianticlabs/spz)).
- **MegaLoc / DISK / LightGlue / HLoc** — ETH Zurich CVG & Visual Localization open-source ecosystem.

### Core Engineering Stack
- **Three.js**, **Vite**, **AMD FidelityFX CAS** (Contrast Adaptive Sharpening), **FastAPI**, **OpenCV**, **ONNX Runtime DirectML**, **Playwright**, and **Jenkins**.

### Author
- Built & curated by **ake** ([@Telotubbies](https://github.com/Telotubbies)).

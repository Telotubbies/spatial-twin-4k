# Spatial Twin 4K — 2D-to-CAD Architectural Twin & 4K Multi-Floor Walkthrough Platform

A 100% open-source **2D Smartphone Photos → Architectural CAD (`.glb` + `.dxf`)** and **4K Multi-Floor Spatial Walkthrough & 6-DoF Visual Localization (VPS)** platform built with **VGGT-1B + SpatialLM1.1 + Manhattan Cell-Complex CAD + Three.js + Two-Point Architectural Shift-Lens + AMD FidelityFX CAS + FastAPI + Jenkins CI**.

---

## 1. Live 2D-to-CAD & 4K Web Viewer (`http://localhost:5173/`)

![Live 2D-to-CAD & 4K Web Showcase](experiments/visual_reports/live_2d_to_cad_web_showcase.png)

Built-in scenes ready out of the box:
1. **2D-to-CAD House · SpatialLM1.1 AI (`.glb` + `.dxf`)** — Generated from **only 24 raw 2D handheld camera photos** (zero LiDAR, zero poses): **18 closed 90° walls, 2 doors, 4 windows, 14 labeled 3D furniture boxes** (`588` triangles, `Watertight`, `0.0 cm` flatness, `20 KB`) rendered in **X-Ray Cyan-Glass Blueprint** and **Studio Solid CAD** with 1-click AutoCAD `.dxf` download.
2. **2D-to-CAD House · Hybrid CAD + Real 3D Furniture (`.glb` + `.dxf`)** — `0.0 cm` watertight Manhattan Cell-Complex walls (`948` shell tris + `10` camera-carved doorway openings) combined with Shapely-clipped real 3D TSDF interior furniture (`3,425` tris, `100 KB`).
3. **Full 3-Floor Residence (`Matterport3D 1LXtFkjw3qL`)** — All **131 native 4K WebP viewpoints** (`F1=46, F2=63, F3=22`) connected by real inter-floor staircases, 12 named zones, multi-floor `A*` wayfinding, 2D floor plans, metric click-to-measure ruler, and DINOv2-small VPS index.
4. **Luxury Modern Suite (`Matterport3D 17DRP5sb8fy`)** — 40 native 4K viewpoints (`sharpness = 579.3`).
5. **ETH Zurich CAB 3-Floor (`LaMAR CAB` + `Difix3D+` + `4xNomosWebPhoto_RealPLKSR`)** — 28 curated main-atrium viewpoints across 3 floors.

---

## 2. Multi-Building Stress Test (KMITL Campus + ETH Zurich CAB)

Tested on **4 additional real buildings** from ordinary 2D video frames (zero LiDAR, zero poses) in a single batched Colab T4 session:
- **KMITL KLLC Co-Learning Hall (สจล.)** — Hybrid Manhattan CAD recovers a crisp `22`-wall multi-zone 90° layout + interior modular sofas + `.dxf` (`SpatialLM1.1` misses huge >20 m open library halls outside its residential training distribution).
- **KMITL KLLC 2-Story Reading Atrium (สจล.)** — Hybrid Manhattan CAD recovers a clean L-shaped `20`-wall layout + bookshelves + `.dxf`.
- **KMITL Faculty of Engineering Exterior (คณะวิศวกรรมศาสตร์ สจล.)** — `VGGT-1B + TSDF` reconstructs the facade, courtyard, and faculty monument (`35,000` tris) from a 5.3 s exterior pass.
- **ETH Zurich CAB Curved Stairwell** — `SpatialLM1.1` traces the curved concrete atrium wall into `39` clean CAD segments.

![Multi-Building KMITL & ETH CAB 2D-to-CAD Benchmark](experiments/visual_reports/kmitl_multi_building_cad_showcase.png)

---

## 3. 6-Method Free Open-Source 2D-to-CAD Benchmark (Colab Tesla T4)

Input: **24 ordinary 2D RGB camera photos** (`drjohnson_raw`, zero LiDAR, zero camera poses).

![6-Method Free Open-Source 2D-to-CAD Benchmark](experiments/visual_reports/2d_to_cad_5methods_benchmark.png)

| Method (100% Free Open-Source) | Triangles | Wall Flatness | Watertight | Exports | Verdict |
|---|---:|---:|:---:|---|---|
| **M1. `VGGT-1B` + UniformTSDF Marching Cubes** | 40,781 | 1.73 cm | No | `.glb` (0.86 MB) | Solid textured scan, noisy raw borders |
| **M2. `VGGT-1B` + Screened Poisson** | 42,240 | 1.24 cm | No | `.glb` (0.86 MB) | Smoother surfaces, minor blind-spot bulging |
| **M3. `VGGT-1B` + `SpatialLM1.1-Qwen-0.5B` (AI CAD)** | **588** | **0.0 cm** | **Yes** | `.glb` + **`.dxf`** (20 KB) | **Best Semantic BIM/CAD:** 18 walls, 2 doors, 4 windows, 14 labeled furniture boxes (`36.1s` on T4 via zero-compile Pure-PyTorch `SubMConv3d`) |
| **M4. `VGGT-1B` + Manhattan Cell-Complex CAD** | **996** | **0.0 cm** | **Yes** | `.glb` + **`.dxf`** (20 KB) | **Best Analytical CAD:** 100% deterministic 90° closed rooms + camera-carved doorways (`0.3s` local CPU) |
| **M5. `VGGT-1B` + Planar Depth-Opt + Low-Poly TSDF** | 10,979 | 1.35 cm | No | `.glb` (0.24 MB) | 4× fewer polygons than M1, ideal source for real 3D furniture extraction |
| **M6. Hybrid (M4 CAD Shell + M5 Real 3D Furniture)** | **4,373** (948 shell) | **0.0 cm** | **Yes** (shell) | `.glb` + **`.dxf`** (100 KB) | **Best X-Ray Blueprint:** razor-sharp 90° cyan-glass walls + real 3D crimson interior furniture |

---

## 3. Earlier 4K Restoration & Multi-Dataset Benchmarks

### 6 Open-Source 360° Indoor Datasets Head-to-Head
![6-Dataset Sharpness Benchmark](experiments/visual_reports/multi_dataset_sharpness_benchmark.png)

### Blind-Gap Restoration: NVIDIA Difix3D+ → `4xNomosWebPhoto_RealPLKSR` (`1536×1536` on AMD RX 7800 XT DirectML)
![Before vs After Difix3D+ and RealPLKSR-4x](experiments/visual_reports/plan_a_before_after_difix.png)

### 6 Open-Source Restoration Models Benchmarked on Worst Blurry Regions
![6 Open-Source SR Models Head-to-Head](experiments/visual_reports/opensource_sr_head2head.png)

Full metrics are documented in [`experiments/BENCHMARK_SUMMARY.md`](experiments/BENCHMARK_SUMMARY.md) and [`ROADMAP.md`](ROADMAP.md).

---

## Repository Layout

```text
.
├── digital-twin-web/        # MAIN Frontend (Three.js GLB CAD + X-Ray Blueprint + 4K Shift-Lens + AMD CAS)
├── platform-api/            # MAIN Backend (FastAPI + 6-DoF VPS + Multi-Floor A* Router + Capture QA)
├── scripts/
│   ├── phone_2d_to_cad.py           # 1-command 2D phone photos/video -> .glb + .dxf CAD pipeline
│   ├── remote_t4_shot_a_vggt.py     # Colab T4 Shot A: facebook/VGGT-1B
│   ├── remote_t4_shot_b_spatiallm.py# Colab T4 Shot B: SpatialLM1.1-Qwen-0.5B (Zero-Compile Pure-PyTorch CUDA)
│   ├── run_local_cad_methods.py     # Local (0 CU): TSDF, Poisson, Manhattan CAD, Planar-Opt TSDF
│   ├── build_hybrid_cad_furniture.py# Local (0 CU): M6 Hybrid CAD + Shapely-clipped real 3D furniture
│   ├── compile_spatiallm_cad_local.py# Local (0 CU): SpatialLM CAD script -> .glb + AutoCAD .dxf
│   └── build_full_residence_131.py  # Full 131-viewpoint 3-floor 4K WebP builder
├── tests/                   # Automated CI suite (CAD + 4K assets, API/router unit, Playwright WebGL2 E2E)
├── experiments/             # Visual reports, benchmark summaries, notebooks & archive
├── Jenkinsfile              # Declarative Jenkins CI/CD pipeline (build, test, E2E, archive dist)
└── ROADMAP.md               # Phased launch plan & Next-Gen Spatial AI differentiation
```

---

## Quick Start

### 1. Run the CAD & 4K Web Viewer
```bash
cd digital-twin-web
npm install
npm run dev
# Open http://localhost:5173/
```

### 2. Convert Your Own 2D Phone Photos or Walkthrough Video into CAD (`.glb` + `.dxf`)
```bash
# Requires Google Colab CLI configured (includes 150 CU credit guard & automatic GPU shutdown)
python scripts/phone_2d_to_cad.py --input path/to/photos_or_walkthrough.mp4 --name my_building
```

### 3. Run the Backend VPS & Multi-Floor Routing API
```bash
uvicorn app:app --app-dir platform-api --host 127.0.0.1 --port 8088
```

### 4. Run the Full Automated CI Test Suite (Same as `Jenkinsfile`)
```bash
cd digital-twin-web && npm run build && cd ..
python -m unittest discover -s tests -p "test_*.py" -v
```

---

## Credits & Acknowledgments

All credit for original datasets, pretrained foundation models, and open-source frameworks belongs to their respective authors:

### Foundation Models & Research Papers
- **VGGT (Visual Geometry Grounded Transformer)** — Jianyuan Wang, Minghao Chen, Nikita Karaev, Andrea Vedaldi, Christian Rupprecht, David Novotny (*"VGGT: Visual Geometry Grounded Transformer"*, CVPR 2025 Best Paper) — [`facebookresearch/vggt`](https://github.com/facebookresearch/vggt), [`facebook/VGGT-1B`](https://huggingface.co/facebook/VGGT-1B).
- **SpatialLM (SpatialLM 1.1 & Sonata)** — Manycore Research (*"SpatialLM: Large Language Model for Spatial Understanding"*, 2025) — [`manycore-research/SpatialLM`](https://github.com/manycore-research/SpatialLM), [`manycore-research/SpatialLM1.1-Qwen-0.5B`](https://huggingface.co/manycore-research/SpatialLM1.1-Qwen-0.5B).
- **Depth Anything V2 (Metric Indoor)** — Lihe Yang et al. ([`depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf`](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf)).
- **DINOv2** — Meta AI Research ([`facebook/dinov2-small`](https://huggingface.co/facebook/dinov2-small)).
- **NVIDIA Difix3D+** — Jay Zhangjie Wu et al. (*"Difix3D+: Improving 3D Reconstructions with Single-Step Diffusion Models"*, CVPR 2025 Oral) — [`nv-tlabs/Difix3D`](https://github.com/nv-tlabs/Difix3D), [`nvidia/difix_ref`](https://huggingface.co/nvidia/difix_ref).
- **RealPLKSR / NomosWebPhoto / DAT2 / HAT / SPAN** — Philip Hofmann (**Phips**) & OpenModelDB community via **Spandrel** ([`chaiNNer-org/spandrel`](https://github.com/chaiNNer-org/spandrel)).
- **DMap (`Pi4 + dsolve`)** — ETH Zurich CVG ([`cvg/dmap`](https://github.com/cvg/dmap)).
- **Brush**, **gsplat**, and **Niantic SPZ** — [`ArthurBrussee/brush`](https://github.com/ArthurBrussee/brush), [`nerfstudio-project/gsplat`](https://github.com/nerfstudio-project/gsplat), [`nianticlabs/spz`](https://github.com/nianticlabs/spz).

### Datasets
- **Matterport3D** — Angel Chang et al. (3DV 2017) via [`VLN-Aegis/Matterport3D-Scans`](https://huggingface.co/datasets/VLN-Aegis/Matterport3D-Scans) & [`peteanderson80/Matterport3DSimulator`](https://github.com/peteanderson80/Matterport3DSimulator).
- **LaMAR (ETH Zurich CAB Building)** — Paul-Edouard Sarlin et al. (ECCV 2022, ETH Zurich & Microsoft).
- **Deep Blending (`drjohnson`)** — Peter Hedman et al. (SIGGRAPH Asia 2018).

### Core Engineering Stack
- **Three.js (`GLTFLoader`)**, **Vite**, **Open3D**, **Trimesh**, **Shapely**, **ezdxf**, **AMD FidelityFX CAS**, **FastAPI**, **OpenCV**, **ONNX Runtime DirectML**, **Playwright**, and **Jenkins**.

### Author
- Built & curated by **ake** ([@Telotubbies](https://github.com/Telotubbies)).

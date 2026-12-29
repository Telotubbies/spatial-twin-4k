# Experiment & Benchmark Ledger

All raw JSON scorecards are stored in `experiments/benchmarks/`, visual grids in `experiments/visual_reports/`, and research notebooks in `experiments/notebooks/`.

## 1. 3D Reconstruction & Novel-View Algorithms (ETH CAB 3-Floor & HD Interior)

| Track / Model | Dataset | Measured Result | Verdict |
| :--- | :--- | :--- | :--- |
| **4K Real-Photo Walkthrough** (`StreetViewEngine` + AMD CAS) | Matterport3D 4K / CAB | `4096×2048` · `133.9 KB` gzip · `60–165 FPS` | **Production Winner** for crispness & zero fog |
| **Brush v0.3.0 SH3** (`v4_dense1360`, 1,360 views) | ETH CAB / `drjohnson` | CAB: `20.34 dB` / SSIM `0.7854`<br>HD: **`29.66 dB` (med `30.38 dB`)** / SSIM `0.9031` | **Best 6-DoF 3DGS** (proves engine reaches 30+ dB when capture is dense) |
| **NVIDIA Difix3D+** (`nvidia/difix_ref`, CVPR 2025) | ETH CAB blind gaps | Sharpness **2.8×** (`91.7% → 261.1%`), `+1.47 dB` novel | **Best Fog/Floater Cleaner** (1-step diffusion) |
| **`Phips/4xNomosWebPhoto_RealPLKSR`** (ONNX DirectML) | CAB Difix gap views | Gap sharpness **`26.8 → 82.6` (+308%)**, `3.88 img/s` on RX 7800 XT | **Best Open-Source SR** (beat SPAN, DAT, DAT2, HAT-L, ESRGAN on quality/speed) |
| **`cvg/dmap` (`Pi4 + dsolve`, ICLR 2027)** | ETH CAB (120 frames) | `4.8 min` L4 (`7.95 GB VRAM`), `1.09M` dense pts, `84` depth maps | **Best Pose + Depth Reconstructor** (replaces COLMAP) |
| `gsplat MCMC + Difix3D+` (`v7` / `v6`) | ETH CAB | `17.26 dB` (`v7`) / `17.01 dB` (`v6`) @ `147–152 FPS` | Fast Colab baseline |
| `InstantGS` (`run1`, 286k splats) | ETH CAB | `14.95 dB` / SSIM `0.7300` | Fastest but lowest visual fidelity |
| `VGGT-1B` (CVPR 2025) | ETH CAB (8 frames) | `78–98 cm` pose error (`181s` CPU) | Superseded by `cvg/dmap` |

## 2. Open-Source 360° Indoor Datasets Compared

| Dataset | Coverage & Resolution | 4K Sharpness | Action |
| :--- | :--- | :---: | :--- |
| **Matterport3D `17DRP5sb8fy`** (Luxury Suite) | `100%` real · `4096×2048` (`40` pts) | **`579.3`** | Shipped in production web |
| **Matterport3D `1LXtFkjw3qL`** (Modern 3F Residence) | `100%` real · `4096×2048` (`42` pts, 3 floors) | **`388.3`** | Shipped as default flagship |
| Matterport3D `29hnd4uzFmX` (2F House) | `100%` real · `4096×2048` (`102` pts) | `200.3` | Verified backup |
| ETH CAB 3-Floor (`LaMAR + Difix + RealPLKSR`) | `63.5%` real + `36.5%` AI · `4096×2048` (`28` pts) | `165.7` | Shipped for comparison |
| `JunweiZheng/matterport3d` / `PanoGRF` | `100%` 360° · `1024×512` | `14.7` / `3.3` | Rejected (low resolution) |

## 3. Mobile 6-DoF Visual Localization (VPS)
- **Engine:** `SplatHLoc VPS v2` (`MegaLoc + DISK + LightGlue + Per-Floor EPnP-LM`)
- **ETH CAB Hard Cross-Day Benchmark:** `32.9%` @ `10 cm / 1°`, `39.7%` @ `25 cm / 2°`, median `75.97 cm / 2.88°`.

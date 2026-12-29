# Spatial Twin Platform — Launch Roadmap & Innovation Strategy

## 1. Honest Comparison: How Is This Different from Google Street View?

Right now, the web viewer *looks* similar to Google Street View because both render 360° equirectangular panoramas with clickable floor rings. **To avoid being "just another Street View clone", the real innovation is turning passive 360° photos into a Live, Metric, AI-Queryable Spatial Operating System:**

| Dimension | Google Street View | Our Next-Gen Spatial Twin Innovation |
| :--- | :--- | :--- |
| **Where it works** | Public outdoor streets (GPS) | **Private multi-floor indoor buildings** (factories, hospitals, campuses, malls — zero GPS needed) |
| **Localization (VPS)** | GPS (±5–15 m, fails indoors) | **Visual 6-DoF VPS (`platform-api/`)**: snap 1 phone photo → exact floor + `(x, y, z)` + heading (`<30 cm` with ARKit/ARCore VIO + Barometer) |
| **Data ownership & freshness** | Google owns it; updated every 1–3 years | **Self-captured in 10 minutes** by staff with a 360° camera or phone → auto-processed via `cvg/dmap` + AI restoration |
| **Interaction model** | Passive looking ("dead photos") | **Active Spatial Intelligence**: turn-by-turn multi-floor AR navigation (`A*` across stairs/elevators), live IoT/alert pins, metric measurement, and **Multimodal Spatial AI Copilot** ("Find the nearest fire extinguisher on 3F and route me there") |
| **Visuals on imperfect captures** | Requires expensive pro rigs | **Hybrid Capture-to-4K Engine**: real photos locked at 4K + `Difix3D+` + `RealPLKSR-4x` fills blind spots cleanly |

### 4 Breakthrough Differentiators to Make This "The Future of Indoor Spatial AI"
1. **Metric Depth-Aware Walkthrough (No More Flat Bubble):** Attach per-pixel depth maps from `cvg/dmap` / Matterport3D to every 4K panorama → enables **true 3D parallax glide between viewpoints (eliminating teleport jump)**, **click-to-measure real distances in cm**, and **true 3D occlusion for AR arrows & pins**.
2. **Instant Phone-to-Twin Pipeline ("Scan in 10 min → Live in 15 min"):** Any team member walks with an Insta360/phone → uploads to `platform-api/` → automated QA (`capture_qa.py`) + `cvg/dmap` pose/depth + VPS indexing (`build_vps_index.py`) publishes a new building with zero manual engineering.
3. **Zero-GPS Indoor AR Wayfinding + Live Digital Pulse:** Combine `platform-api/vps_engine.py` + `nav_router.py` so visitors/technicians point their phone camera anywhere inside a 10-floor building and immediately see live 3D directional arrows to their room, machine, or emergency exit.
4. **Spatial AI Search & Time-Travel Diff:** Index every panorama with Vision-Language embeddings (e.g., Gemini/SigLIP) so users search spaces by natural language (*"where is the red electrical panel on 2F?"*) and compare **Before vs After** scans over time (construction progress / facility inspection).

---

## 2. High-Leverage System Improvements (Ordered by Impact)

1. **Image Delivery & Mobile Speed (Immediate):** Convert `4096×2048` JPEGs to **WebP/AVIF + progressive `1024px` preview → `4096px` tile streaming** (cuts initial load size by **45–60%** and eliminates mobile hitching).
2. **Depth-Warped Smooth Walk Transitions (High Visual Wow):** Use depth maps during `jumpToStation` transitions instead of simple zoom-crossfade → creates smooth Apple Vision / Matterport-style 3D dolly motion between stations.
3. **Connect Frontend Directly to `platform-api/` (Multi-Building Dynamic Registry):** Replace hardcoded `BUILDINGS` map in `main.js` with `GET /api/v1/sites` + live VPS "Locate Me" camera button + multi-floor `A*` route overlay.
4. **Security & Production Hardening:** Add JWT/API-key auth on `platform-api/` upload/build endpoints, MIME/magic-byte validation on uploads, CORS allowlist, and Docker Compose deployment (Nginx + Uvicorn + GPU worker).

---

## 3. Phased Execution Plan

| Phase | Goal | Key Deliverables | Exit Criteria |
| :--- | :--- | :--- | :--- |
| **Phase 1 — Launch MVP (Current)** | Clean, zero-error 4K multi-building web viewer + automated CI | Organized repo (`digital-twin-web/`, `platform-api/`, `experiments/`, `tests/`, `Jenkinsfile`), 3 live buildings (110 × 4K panos), Jenkins CI passing | `pytest` 100% pass, `vite build` < 150 KB gzip, Playwright E2E `0` errors |
| **Phase 2 — Live VPS & Self-Serve Capture** | Connect mobile ADK + 1-click new building ingestion | Wire frontend to `platform-api/`, WebP progressive loading, "Locate Me" VPS camera modal, multi-floor `A*` route UI, Docker Compose + auth | Staff uploads a new 360° walk → live building + VPS `<30 cm` in <15 min |
| **Phase 3 — Next-Gen Spatial AI Platform** | Differentiate far beyond Google Street View | Depth-warped 3D transitions, click-to-measure cm tool, Natural-Language Spatial Search (VLM), Time-Travel scan diffing, live IoT/facility pins | Measurable accuracy `<2%`, smooth 60 FPS parallax transitions, NL search live |

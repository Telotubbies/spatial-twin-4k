# Mobile App (ARCore / ARKit / ADK) ↔ 3D Processing & VPS Server Integration Guide

Base URL (Local Dev): `http://<YOUR_LAN_IP>:8088`  
Interactive Swagger / OpenAPI 3.1 Schema (auto-generate Kotlin/Swift/Dart clients): `http://localhost:8088/docs`

---

## 1. Coordinate Convention (Matches ARCore, ARKit & Three.js 1:1)
- **Right-handed, `+Y` UP, `-Z` Forward, 1 unit = 1.0 meter**
- Every 6-DoF pose returned by `/localize` provides:
  - `position`: `[x, y, z]` in building world meters
  - `quaternion_wxyz`: `[qw, qx, qy, qz]` (`T_world_cam`)
  - `matrix_4x4`: 4×4 row-major `T_world_cam`
  - `vio_to_world_matrix_4x4`: when mobile sends `vio_matrix_json` (`T_vio_cam`), the server directly returns `T_world_vio = T_world_cam @ inv(T_vio_cam)` — apply this single transform to your ARCore/ARKit root anchor to lock the entire AR scene to the 3D building!

---

## 2. Mobile Capture Flow (How Team Members Scan with Your Mobile ADK)

### Option A — Keyframe Streaming (Recommended for ARCore/ARKit — 10× smaller than raw MP4!)
On-device gate: capture a sharp JPEG whenever the device moves `>= 0.35 m` OR rotates `>= 12°` (with **AE/WB locked**):
1. `POST /api/v1/sites/{site_id}/sessions` → get `capture_id`
2. For each keyframe: `POST /api/v1/sites/{site_id}/sessions/{capture_id}/frames` (multipart `image` + `frame_index` + `pose_vio_json`)
3. `POST /api/v1/sites/{site_id}/sessions/{capture_id}/finalize` → returns instant Capture QA (`passed | warn | needs_reshoot`, `blur_pct`, `apriltags_detected`)

### Option B — One-Shot Bundle Upload (`.zip` with `frames/*.jpg` + `poses.json`, or raw `.mp4`)
```bash
curl -X POST "http://localhost:8088/api/v1/sites/cab-3floor/captures/upload" \
  -F "file=@floor2_east_bundle.zip" \
  -F "floor_index=1" \
  -F "zone_name=2F East Wing" \
  -F "uploader_name=Somchai" \
  -F "device_model=Pixel 9 Pro ARCore"
```

### Trigger 3D Merge & Build
```bash
curl -X POST "http://localhost:8088/api/v1/sites/cab-3floor/builds" \
  -H "Content-Type: application/json" \
  -d '{"engine":"brush_local","include_warn":true}'
```
Poll `GET /api/v1/builds/{build_id}` until `status == "ready"`.

---

## 3. Live 6-DoF Mobile Localization + AR Turn-by-Turn Navigation

### Step 1 — Bootstrap Site Manifest on App Open
`GET /api/v1/sites/cab-3floor/manifest` → returns `.spz` URL, floors, waypoints, and endpoints.

### Step 2 — Snap Mobile AR Session to Building (6-DoF VPS, ~150–300 ms)
```kotlin
// Android ARCore / OkHttp example payload (multipart/form-data)
// POST /api/v1/sites/cab-3floor/localize
//   image           = JPEG byte array (640-1280px, quality 85)
//   user_name       = "staff_01"
//   floor_hint      = 1                // optional barometer floor
//   fx, fy, cx, cy  = camera intrinsics from Camera2 / ARCore CameraIntrinsics
//   vio_matrix_json = 4x4 JSON of ARCore frame.camera.pose.toMatrix()
```
Response:
```json
{
  "ok": true,
  "floor_index": 1,
  "floor_label": "Floor 2 (Level F)",
  "position": [1.842, 5.412, -3.219],
  "quaternion_wxyz": [0.912, 0.014, -0.409, 0.006],
  "matrix_4x4": [[...], [...], [...], [0, 0, 0, 1]],
  "vio_to_world_matrix_4x4": [[...], [...], [...], [0, 0, 0, 1]],
  "yaw_deg": -48.2,
  "inliers": 34,
  "confidence": 0.88,
  "latency_ms": 185.4
}
```

### Step 3 — Fetch Multi-Floor A* Path & Floating 3D Turn Arrows
```bash
curl -X POST "http://localhost:8088/api/v1/sites/cab-3floor/route" \
  -H "Content-Type: application/json" \
  -d '{"from_pos":[1.84,4.0,-3.22],"from_floor":1,"to_pos":[-2.1,7.9,1.8],"to_floor":2}'
```
Returns ordered 3D `waypoints` + `maneuvers` (`turn_left`, `turn_right`, `stairs_up`, `stairs_down`) ready to spawn glowing blue ribbons & floating 3D chevrons in ARCore/ARKit!

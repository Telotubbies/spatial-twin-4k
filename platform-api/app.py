"""
3D Digital Twin Processing & Mobile 6-DoF VPS Server (FastAPI + SQLite WAL)
Designed for Mobile AR Apps (Android ARCore / iOS ARKit / ADK) + Multi-User Field Capture Teams.

Endpoints:
  GET  /docs                                    - Interactive Swagger UI + OpenAPI 3.1 schema (auto-generate Mobile SDKs!)
  GET  /api/v1/health                           - Server, GPU, VPS index & NavGraph health
  GET  /api/v1/sites                            - List all building sites
  POST /api/v1/sites                            - Register a new multi-floor building site
  GET  /api/v1/sites/{site_id}                  - Site details, floor coverage, team captures, builds, VPS stats
  GET  /api/v1/sites/{site_id}/manifest         - Mobile app download manifest (SPZ v3 URL, floors, waypoints, NavGraph)
  POST /api/v1/sites/{site_id}/sessions         - Create a mobile capture session (supports streaming frames OR bundle upload)
  POST /api/v1/sites/{site_id}/sessions/{sid}/frames   - Stream individual sharp keyframe + ARCore/ARKit VIO pose JSON
  POST /api/v1/sites/{site_id}/sessions/{sid}/finalize - Run automated Blur/Exposure/AprilTag 36h11 QA on streamed session
  POST /api/v1/sites/{site_id}/captures/upload  - One-shot multi-user upload (.mp4 / .zip bundle / .jpg) + instant QA
  POST /api/v1/sites/{site_id}/builds           - Trigger background 3D merge + Brush/Colab v7 build job
  GET  /api/v1/builds/{build_id}                - Poll live 3D processing progress & metrics
  POST /api/v1/sites/{site_id}/localize         - Real-time 6-DoF VPS (<300ms): returns T_world_cam + T_world_vio for ARCore/ARKit!
  POST /api/v1/sites/{site_id}/route            - Server-side multi-floor A* pathfinder + turn maneuvers for mobile AR arrows
"""
from __future__ import annotations

import json
import sqlite3
import sys
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

API_DIR = Path(__file__).resolve().parent
ROOT = API_DIR.parent
if str(API_DIR) not in sys.path:
    sys.path.insert(0, str(API_DIR))

from capture_qa import extract_and_audit_capture  # noqa: E402
from nav_router import MultiFloorRouter  # noqa: E402
from vps_engine import LocalVPSEngine  # noqa: E402
from worker_3d import run_build_job  # noqa: E402

DB_PATH = API_DIR / "data" / "platform.db"
STORAGE_ROOT = API_DIR / "storage"
WEB_ASSETS = ROOT / "digital-twin-web" / "public" / "assets"
DB_PATH.parent.mkdir(parents=True, exist_ok=True)
STORAGE_ROOT.mkdir(parents=True, exist_ok=True)

app = FastAPI(
    title="3DGS Digital Twin & 6-DoF Mobile VPS Server",
    version="1.0.0",
    description=(
        "Multi-user mobile capture ingestion (ARCore/ARKit VIO + AprilTag 36h11 QA), "
        "3D Gaussian Splatting + Difix3D+ build orchestrator, real-time 6-DoF Visual Localization (VPS), "
        "and multi-floor A* AR routing."
    ),
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def init_db():
    with sqlite3.connect(DB_PATH) as con:
        con.execute("PRAGMA journal_mode=WAL;")
        con.executescript("""
        CREATE TABLE IF NOT EXISTS sites (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            description TEXT DEFAULT '',
            floors_json TEXT NOT NULL,
            active_spz_url TEXT DEFAULT '',
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS captures (
            id TEXT PRIMARY KEY,
            site_id TEXT NOT NULL,
            floor_index INTEGER NOT NULL,
            zone_name TEXT NOT NULL,
            uploader_name TEXT NOT NULL,
            uploader_role TEXT NOT NULL,
            device_model TEXT DEFAULT '',
            filename TEXT NOT NULL,
            file_size_bytes INTEGER DEFAULT 0,
            status TEXT NOT NULL,
            qa_json TEXT DEFAULT '{}',
            raw_path TEXT DEFAULT '',
            frames_dir TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS builds (
            id TEXT PRIMARY KEY,
            site_id TEXT NOT NULL,
            version INTEGER NOT NULL,
            engine TEXT NOT NULL,
            status TEXT NOT NULL,
            progress_pct INTEGER DEFAULT 0,
            log_tail TEXT DEFAULT '',
            spz_url TEXT DEFAULT '',
            quality_json TEXT DEFAULT '{}',
            created_at TEXT NOT NULL,
            completed_at TEXT DEFAULT ''
        );
        CREATE TABLE IF NOT EXISTS vps_logs (
            id TEXT PRIMARY KEY,
            site_id TEXT NOT NULL,
            user_name TEXT DEFAULT 'mobile_user',
            floor_index INTEGER,
            floor_label TEXT,
            x REAL, y REAL, z REAL,
            yaw_deg REAL,
            confidence REAL,
            inliers INTEGER,
            latency_ms REAL,
            method TEXT,
            created_at TEXT NOT NULL
        );
        """)
        # Seed ETH Zurich CAB 3-Floor Building if absent
        cur = con.execute("SELECT id FROM sites WHERE id = 'cab-3floor'").fetchone()
        if not cur:
            floors = [
                {"floor_index": 0, "id": "floor_1", "label": "Floor 1 (Level E)", "floor_y": 0.1},
                {"floor_index": 1, "id": "floor_2", "label": "Floor 2 (Level F)", "floor_y": 4.0},
                {"floor_index": 2, "id": "floor_3", "label": "Floor 3 (Level G)", "floor_y": 7.9},
            ]
            con.execute(
                "INSERT INTO sites (id, name, description, floors_json, active_spz_url, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (
                    "cab-3floor",
                    "ETH Zurich CAB Building (3 Floors)",
                    "Pre-loaded 3-floor metric 3DGS digital twin (1,360 views, 20.34 dB, live 6-DoF VPS & A* routing).",
                    json.dumps(floors),
                    "/assets/building_twin_v2.spz",
                    now_iso(),
                ),
            )
            con.execute(
                "INSERT INTO builds (id, site_id, version, engine, status, progress_pct, log_tail, spz_url, quality_json, created_at, completed_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    "build-cab-v4",
                    "cab-3floor",
                    4,
                    "brush_local_rx7800xt",
                    "ready",
                    100,
                    "1,360 equalized views -> 1.67M solid splats (44.56 MB SPZ v3, 20.34 dB PSNR, 160 FPS).",
                    "/assets/building_twin_v2.spz",
                    json.dumps({"psnr_db": 20.34, "ssim": 0.7854, "splats": 1668369, "spz_mb": 44.56, "vps_recall_10cm_pct": 32.9}),
                    now_iso(),
                    now_iso(),
                ),
            )
        con.commit()


def query_all(sql: str, params=()) -> list[dict]:
    with sqlite3.connect(DB_PATH) as con:
        con.row_factory = sqlite3.Row
        return [dict(r) for r in con.execute(sql, params).fetchall()]


def query_one(sql: str, params=()) -> dict | None:
    rows = query_all(sql, params)
    return rows[0] if rows else None


init_db()
VPS_ENGINE = LocalVPSEngine(STORAGE_ROOT / "sites" / "cab-3floor" / "vps_index.npz")
NAV_ROUTER = MultiFloorRouter(WEB_ASSETS / "twin_metadata.json") if (WEB_ASSETS / "twin_metadata.json").is_file() else None


# ============================================================================
# Pydantic Request Models
# ============================================================================
class CreateSiteReq(BaseModel):
    name: str = Field(..., examples=["Headquarters Building A"])
    description: str = ""
    floor_labels: list[str] = Field(default_factory=lambda: ["Floor 1", "Floor 2", "Floor 3"])


class CreateSessionReq(BaseModel):
    floor_index: int = Field(0, ge=0, le=50)
    zone_name: str = Field(..., examples=["2F East Wing Corridor"])
    uploader_name: str = Field(..., examples=["Somchai"])
    uploader_role: str = Field("field_uploader", examples=["field_uploader", "admin"])
    device_model: str = Field("", examples=["Pixel 9 Pro (ARCore)"])


class TriggerBuildReq(BaseModel):
    engine: str = Field("brush_local", examples=["brush_local", "colab_v7_bundle"])
    include_warn: bool = True


class RouteReq(BaseModel):
    from_pos: list[float] = Field(..., min_length=3, max_length=3, examples=[[1.2, 0.1, -2.5]])
    from_floor: int = Field(0, ge=0, le=10)
    to_pos: list[float] = Field(..., min_length=3, max_length=3, examples=[[-2.0, 7.9, 1.5]])
    to_floor: int = Field(2, ge=0, le=10)


# ============================================================================
# Health & Sites
# ============================================================================
@app.get("/api/v1/health", tags=["System"])
def health():
    if not VPS_ENGINE.loaded and VPS_ENGINE.index_path.is_file():
        VPS_ENGINE.load()
    return {
        "status": "ok",
        "vps_ready": VPS_ENGINE.loaded,
        "vps_db_views": len(VPS_ENGINE.db_names) if VPS_ENGINE.loaded else 0,
        "vps_3d_landmarks": int(VPS_ENGINE.offsets[-1]) if VPS_ENGINE.loaded else 0,
        "navgraph_ready": NAV_ROUTER is not None,
        "navgraph_nodes": len(NAV_ROUTER.nodes) if NAV_ROUTER else 0,
        "timestamp": now_iso(),
    }


@app.get("/api/v1/sites", tags=["Sites"])
def list_sites():
    sites = query_all("SELECT * FROM sites ORDER BY created_at DESC")
    for s in sites:
        s["floors"] = json.loads(s.pop("floors_json"))
        s["capture_count"] = query_one("SELECT COUNT(*) AS c FROM captures WHERE site_id = ?", (s["id"],))["c"]
        s["vps_queries"] = query_one("SELECT COUNT(*) AS c FROM vps_logs WHERE site_id = ?", (s["id"],))["c"]
    return {"sites": sites}


@app.post("/api/v1/sites", tags=["Sites"])
def create_site(req: CreateSiteReq):
    sid = f"site-{uuid.uuid4().hex[:8]}"
    floors = [{"floor_index": i, "id": f"floor_{i+1}", "label": lbl, "floor_y": i * 3.8} for i, lbl in enumerate(req.floor_labels)]
    with sqlite3.connect(DB_PATH) as con:
        con.execute(
            "INSERT INTO sites (id, name, description, floors_json, active_spz_url, created_at) VALUES (?, ?, ?, ?, '', ?)",
            (sid, req.name, req.description, json.dumps(floors), now_iso()),
        )
        con.commit()
    return {"id": sid, "name": req.name, "floors": floors}


@app.get("/api/v1/sites/{site_id}", tags=["Sites"])
def get_site(site_id: str):
    site = query_one("SELECT * FROM sites WHERE id = ?", (site_id,))
    if not site:
        raise HTTPException(404, "Site not found")
    site["floors"] = json.loads(site.pop("floors_json"))
    captures = query_all("SELECT * FROM captures WHERE site_id = ? ORDER BY created_at DESC", (site_id,))
    for c in captures:
        c["qa"] = json.loads(c.pop("qa_json") or "{}")
    builds = query_all("SELECT * FROM builds WHERE site_id = ? ORDER BY version DESC", (site_id,))
    for b in builds:
        b["quality"] = json.loads(b.pop("quality_json") or "{}")
    recent_vps = query_all("SELECT * FROM vps_logs WHERE site_id = ? ORDER BY created_at DESC LIMIT 20", (site_id,))
    return {"site": site, "captures": captures, "builds": builds, "recent_vps": recent_vps}


@app.get("/api/v1/sites/{site_id}/manifest", tags=["Mobile SDK"])
def get_mobile_manifest(site_id: str):
    """Single bootstrap payload for Android ARCore / iOS ARKit app startup."""
    site = query_one("SELECT * FROM sites WHERE id = ?", (site_id,))
    if not site:
        raise HTTPException(404, "Site not found")
    return {
        "site_id": site["id"],
        "name": site["name"],
        "coordinate_convention": "right_handed_Y_up_meters_OpenGL_ARCore_ARKit",
        "active_spz_url": site["active_spz_url"],
        "floors": json.loads(site["floors_json"]),
        "waypoints": NAV_ROUTER.waypoints if (site_id == "cab-3floor" and NAV_ROUTER) else [],
        "vps_endpoint": f"/api/v1/sites/{site_id}/localize",
        "route_endpoint": f"/api/v1/sites/{site_id}/route",
        "capture_session_endpoint": f"/api/v1/sites/{site_id}/sessions",
    }


# ============================================================================
# Multi-User Mobile Capture Ingestion (Streaming ARCore/ARKit OR One-Shot Bundle)
# ============================================================================
@app.post("/api/v1/sites/{site_id}/sessions", tags=["Multi-User Capture"])
def create_capture_session(site_id: str, req: CreateSessionReq):
    """Start a streamed keyframe capture session from Android ARCore / iOS ARKit."""
    if not query_one("SELECT id FROM sites WHERE id = ?", (site_id,)):
        raise HTTPException(404, "Site not found")
    cid = f"cap-{uuid.uuid4().hex[:10]}"
    frames_dir = STORAGE_ROOT / "sites" / site_id / "captures" / cid / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    (frames_dir / "poses.json").write_text(json.dumps({"device": req.device_model, "frames": []}, indent=2), encoding="utf-8")
    with sqlite3.connect(DB_PATH) as con:
        con.execute(
            "INSERT INTO captures (id, site_id, floor_index, zone_name, uploader_name, uploader_role, device_model, filename, file_size_bytes, status, qa_json, raw_path, frames_dir, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, 'uploading', '{}', '', ?, ?)",
            (cid, site_id, req.floor_index, req.zone_name, req.uploader_name, req.uploader_role, req.device_model, "streamed_keyframes", str(frames_dir), now_iso()),
        )
        con.commit()
    return {"capture_id": cid, "status": "uploading", "upload_frame_url": f"/api/v1/sites/{site_id}/sessions/{cid}/frames"}


@app.post("/api/v1/sites/{site_id}/sessions/{capture_id}/frames", tags=["Multi-User Capture"])
async def upload_session_frame(
    site_id: str,
    capture_id: str,
    image: UploadFile = File(...),
    frame_index: int = Form(...),
    pose_vio_json: str = Form("", description='Optional ARCore/ARKit pose JSON: {"pos":[x,y,z],"quat_wxyz":[w,x,y,z],"fx":900,"fy":900,"cx":640,"cy":360}'),
):
    """Stream a single sharp keyframe + optional ARCore/ARKit 6-DoF VIO pose from mobile app."""
    cap = query_one("SELECT * FROM captures WHERE id = ? AND site_id = ?", (capture_id, site_id))
    if not cap:
        raise HTTPException(404, "Capture session not found")
    frames_dir = Path(cap["frames_dir"])
    raw = await image.read()
    fname = f"frame_{frame_index:05d}.jpg"
    (frames_dir / fname).write_bytes(raw)
    if pose_vio_json.strip():
        poses_file = frames_dir / "poses.json"
        pdata = json.loads(poses_file.read_text(encoding="utf-8")) if poses_file.is_file() else {"frames": []}
        pdata["frames"].append({"filename": fname, "frame_index": frame_index, "pose": json.loads(pose_vio_json)})
        poses_file.write_text(json.dumps(pdata, indent=2), encoding="utf-8")
    with sqlite3.connect(DB_PATH) as con:
        con.execute("UPDATE captures SET file_size_bytes = file_size_bytes + ? WHERE id = ?", (len(raw), capture_id))
        con.commit()
    return {"ok": True, "capture_id": capture_id, "filename": fname, "bytes": len(raw)}


@app.post("/api/v1/sites/{site_id}/sessions/{capture_id}/finalize", tags=["Multi-User Capture"])
def finalize_capture_session(site_id: str, capture_id: str):
    """Run automated Blur / Exposure / AprilTag 36h11 QA on all streamed frames in this session."""
    cap = query_one("SELECT * FROM captures WHERE id = ? AND site_id = ?", (capture_id, site_id))
    if not cap:
        raise HTTPException(404, "Capture session not found")
    frames_dir = Path(cap["frames_dir"])
    # Audit frames already saved in frames_dir by passing a dummy zip-free audit
    import cv2
    from capture_qa import _detect_apriltags, _sharpness_score

    files = sorted(frames_dir.glob("frame_*"))
    sharps, lumas, ws, hs = [], [], [], []
    tags: set[int] = set()
    blur_cnt = 0
    for fp in files:
        im = cv2.imread(str(fp))
        if im is None:
            continue
        h, w = im.shape[:2]
        ws.append(w); hs.append(h)
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        sh = _sharpness_score(g)
        sharps.append(sh)
        if sh < 22.0:
            blur_cnt += 1
        lumas.append(float(g.mean()))
        tags.update(_detect_apriltags(g))

    poses_file = frames_dir / "poses.json"
    vio_n = len(json.loads(poses_file.read_text(encoding="utf-8")).get("frames", [])) if poses_file.is_file() else 0
    n_valid = len(sharps)
    blur_pct = round(100.0 * blur_cnt / max(n_valid, 1), 1)
    exp_std = round(float(np.std(lumas)), 1) if lumas else 0.0
    verdict = "rejected" if n_valid == 0 else ("needs_reshoot" if blur_pct > 35.0 else ("warn" if exp_std > 32.0 else "passed"))
    qa = {
        "verdict": verdict,
        "frames_extracted": n_valid,
        "blur_pct": blur_pct,
        "median_sharpness": round(float(np.median(sharps)), 1) if sharps else 0.0,
        "exposure_luma_std": exp_std,
        "resolution": f"{int(np.median(ws))}x{int(np.median(hs))}" if ws else "0x0",
        "apriltags_detected": sorted(tags),
        "vio_poses_count": vio_n,
    }
    with sqlite3.connect(DB_PATH) as con:
        con.execute("UPDATE captures SET status = ?, qa_json = ? WHERE id = ?", (verdict, json.dumps(qa), capture_id))
        con.commit()
    return {"ok": True, "capture_id": capture_id, "status": verdict, "qa": qa}


@app.post("/api/v1/sites/{site_id}/captures/upload", tags=["Multi-User Capture"])
async def upload_capture_bundle(
    site_id: str,
    file: UploadFile = File(..., description="MP4/MOV video, ZIP keyframe+poses.json bundle, or JPG/PNG photo"),
    floor_index: int = Form(0),
    zone_name: str = Form("Corridor"),
    uploader_name: str = Form("Field Staff"),
    uploader_role: str = Form("field_uploader"),
    device_model: str = Form(""),
):
    """One-shot upload of a video or mobile ZIP bundle -> instant keyframe extraction & Capture QA."""
    if not query_one("SELECT id FROM sites WHERE id = ?", (site_id,)):
        raise HTTPException(404, "Site not found")
    cid = f"cap-{uuid.uuid4().hex[:10]}"
    cap_root = STORAGE_ROOT / "sites" / site_id / "captures" / cid
    raw_dir = cap_root / "raw"
    frames_dir = cap_root / "frames"
    raw_dir.mkdir(parents=True, exist_ok=True)
    safe_name = Path(file.filename or "upload.bin").name
    raw_path = raw_dir / safe_name
    raw_bytes = await file.read()
    raw_path.write_bytes(raw_bytes)

    qa = extract_and_audit_capture(raw_path, frames_dir)
    status = qa["verdict"]
    with sqlite3.connect(DB_PATH) as con:
        con.execute(
            "INSERT INTO captures (id, site_id, floor_index, zone_name, uploader_name, uploader_role, device_model, filename, file_size_bytes, status, qa_json, raw_path, frames_dir, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (cid, site_id, floor_index, zone_name, uploader_name, uploader_role, device_model, safe_name, len(raw_bytes), status, json.dumps(qa), str(raw_path), str(frames_dir), now_iso()),
        )
        con.commit()
    return {"ok": True, "capture_id": cid, "status": status, "qa": qa}


# ============================================================================
# 3D Processing / Build Pipeline Orchestrator
# ============================================================================
@app.post("/api/v1/sites/{site_id}/builds", tags=["3D Processing Worker"])
def trigger_site_build(site_id: str, req: TriggerBuildReq):
    """Merge all passed multi-user captures and launch a background 3D processing build."""
    if not query_one("SELECT id FROM sites WHERE id = ?", (site_id,)):
        raise HTTPException(404, "Site not found")
    allowed = ("passed", "warn") if req.include_warn else ("passed",)
    ph = ",".join("?" for _ in allowed)
    caps = query_all(f"SELECT * FROM captures WHERE site_id = ? AND status IN ({ph})", (site_id, *allowed))
    if not caps:
        raise HTTPException(400, "No passed captures available to merge. Upload & pass QA first.")
    last = query_one("SELECT COALESCE(MAX(version), 0) AS v FROM builds WHERE site_id = ?", (site_id,))
    ver = int(last["v"]) + 1
    bid = f"bld-{uuid.uuid4().hex[:8]}"
    with sqlite3.connect(DB_PATH) as con:
        con.execute(
            "INSERT INTO builds (id, site_id, version, engine, status, progress_pct, log_tail, created_at) VALUES (?, ?, ?, ?, 'queued', 5, 'Queued for 3D worker...', ?)",
            (bid, site_id, ver, req.engine, now_iso()),
        )
        con.commit()
    t = threading.Thread(target=run_build_job, args=(DB_PATH, STORAGE_ROOT, site_id, bid, req.engine, caps), daemon=True)
    t.start()
    return {"ok": True, "build_id": bid, "version": ver, "status": "queued", "captures_included": len(caps)}


@app.get("/api/v1/builds/{build_id}", tags=["3D Processing Worker"])
def get_build_status(build_id: str):
    b = query_one("SELECT * FROM builds WHERE id = ?", (build_id,))
    if not b:
        raise HTTPException(404, "Build not found")
    b["quality"] = json.loads(b.pop("quality_json") or "{}")
    return b


@app.get("/api/v1/sites/{site_id}/builds/{build_id}/bundle.zip", tags=["3D Processing Worker"])
def download_build_bundle(site_id: str, build_id: str):
    p = STORAGE_ROOT / "sites" / site_id / "builds" / build_id / f"{site_id}_{build_id}_merged_bundle.zip"
    if not p.is_file():
        raise HTTPException(404, "Bundle not found")
    return FileResponse(p, media_type="application/zip", filename=p.name)


# ============================================================================
# Real-Time 6-DoF Mobile Visual Localization (VPS) + Multi-Floor A* Routing
# ============================================================================
@app.post("/api/v1/sites/{site_id}/localize", tags=["Live 6-DoF VPS"])
async def localize_mobile_frame(
    site_id: str,
    image: UploadFile = File(..., description="JPEG/PNG camera frame from Android ARCore / iOS ARKit"),
    user_name: str = Form("mobile_user"),
    floor_hint: int | None = Form(None, description="Optional floor hint (0, 1, 2) from barometer"),
    fx: float | None = Form(None, description="Optional camera focal length fx in pixels"),
    fy: float | None = Form(None, description="Optional camera focal length fy in pixels"),
    cx: float | None = Form(None, description="Optional principal point cx in pixels"),
    cy: float | None = Form(None, description="Optional principal point cy in pixels"),
    vio_matrix_json: str = Form("", description="Optional 4x4 T_vio_cam matrix from ARCore/ARKit to auto-compute T_world_vio"),
):
    """
    Real-time 6-DoF Visual Localization (~150-300ms CPU):
    Returns metric world pose T_world_cam (position + quaternion_wxyz + 4x4 matrix) and,
    if mobile sends vio_matrix_json (T_vio_cam), computes T_world_vio = T_world_cam @ inv(T_vio_cam)
    so the mobile AR session snaps directly into the global 3D building coordinate frame!
    """
    if site_id != "cab-3floor":
        raise HTTPException(400, f"VPS index currently loaded for 'cab-3floor'; build VPS index for '{site_id}' first.")
    if not VPS_ENGINE.loaded and VPS_ENGINE.index_path.is_file():
        VPS_ENGINE.load()
    if not VPS_ENGINE.loaded:
        raise HTTPException(503, "VPS index is still building.")

    raw = await image.read()
    res = VPS_ENGINE.localize(raw, floor_hint=floor_hint, fx=fx, fy=fy, cx=cx, cy=cy)

    # Compute exact ARCore/ARKit drift-correction transform T_world_vio = T_world_cam @ inv(T_vio_cam)
    if res.get("ok") and vio_matrix_json.strip():
        try:
            T_vio_cam = np.asarray(json.loads(vio_matrix_json), dtype=np.float64)
            T_world_cam = np.asarray(res["matrix_4x4"], dtype=np.float64)
            if T_vio_cam.shape == (4, 4):
                T_world_vio = T_world_cam @ np.linalg.inv(T_vio_cam)
                res["vio_to_world_matrix_4x4"] = [[round(float(v), 5) for v in row] for row in T_world_vio.tolist()]
        except Exception as exc:
            res["vio_align_warning"] = f"Invalid vio_matrix_json: {exc}"

    if res.get("ok"):
        with sqlite3.connect(DB_PATH) as con:
            con.execute(
                "INSERT INTO vps_logs (id, site_id, user_name, floor_index, floor_label, x, y, z, yaw_deg, confidence, inliers, latency_ms, method, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    f"vps-{uuid.uuid4().hex[:10]}", site_id, user_name,
                    res["floor_index"], res["floor_label"],
                    res["position"][0], res["position"][1], res["position"][2],
                    res["yaw_deg"], res["confidence"], res["inliers"],
                    res["latency_ms"], res["method"], now_iso(),
                ),
            )
            con.commit()
    return res


@app.post("/api/v1/sites/{site_id}/route", tags=["Multi-Floor AR Navigation"])
def compute_ar_route(site_id: str, req: RouteReq):
    """Compute collision-free multi-floor A* path + turn maneuvers (left/right/stairs) for mobile AR arrows."""
    if site_id != "cab-3floor" or NAV_ROUTER is None:
        raise HTTPException(404, f"NavGraph not available for site '{site_id}'")
    return NAV_ROUTER.route(req.from_pos, req.from_floor, req.to_pos, req.to_floor)

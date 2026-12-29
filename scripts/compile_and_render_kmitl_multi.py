"""
Compiles batched SpatialLM1.1 outputs for KMITL KLLC Hall, KMITL KLLC Atrium, and ETH CAB Corridor
into clean .glb + AutoCAD .dxf, publishes KMITL buildings to digital-twin-web/, and renders a
4-building x 4-row WebGL2 visual benchmark sheet:
  Row 1: Real 2D Input Frame (from video/camera)
  Row 2: VGGT-1B + TSDF Textured 3D Mesh (true colors)
  Row 3: SpatialLM1.1 AI CAD — X-Ray Cyan-Glass Blueprint + Crimson Furniture (or Clay Exterior for Facade)
  Row 4: Hybrid Manhattan CAD + Real 3D TSDF Furniture — X-Ray Blueprint (or X-Ray Exterior for Facade)
"""
from __future__ import annotations

import http.server
import json
import math
import os
import re
import shutil
import socket
import socketserver
import threading
import zipfile
from pathlib import Path

import cv2
import ezdxf
import numpy as np
import trimesh
from PIL import Image, ImageDraw
from playwright.sync_api import sync_playwright

ROOT = Path(r"c:\Users\Gigabyte\Downloads\demo")
ART = Path(r"C:\Users\Gigabyte\.gemini\antigravity\brain\43c540a5-aa76-44d0-b77b-3e77188c7c4e")
BENCH = ROOT / "outputs" / "kmitl_multi_bench"
RES = BENCH / "results"
WEB_B = ROOT / "digital-twin-web" / "public" / "assets" / "buildings"

# 1. Extract & compile batched SpatialLM1.1 CAD layouts
slm_zip = BENCH / "batch_spatiallm_layouts.zip"
if slm_zip.is_file():
    with zipfile.ZipFile(slm_zip, "r") as zf:
        zf.extractall(RES)

metrics = json.loads((RES / "multi_building_metrics.json").read_text(encoding="utf-8"))
BIN_M = 0.02


def zup_to_yup(pts: np.ndarray) -> np.ndarray:
    out = np.empty_like(pts, dtype=np.float32)
    out[..., 0] = pts[..., 0]
    out[..., 1] = pts[..., 2]
    out[..., 2] = -pts[..., 1]
    return out


def make_box(c, sz, yaw=0.0, rgba=(226, 234, 244, 255)):
    m = trimesh.creation.box(extents=sz)
    T = np.eye(4)
    ca, sa = math.cos(yaw), math.sin(yaw)
    T[0, 0], T[0, 1], T[1, 0], T[1, 1] = ca, -sa, sa, ca
    T[:3, 3] = c
    m.apply_transform(T)
    m.visual.vertex_colors = np.tile(np.array(rgba, dtype=np.uint8), (len(m.vertices), 1))
    return m


def make_wall(ax, ay, bx, by, z0, h, thick=0.16, ops=None, rgba=(226, 234, 244, 255)):
    dx, dy = bx - ax, by - ay
    L = math.hypot(dx, dy)
    if L < 0.08:
        return []
    yaw = math.atan2(dy, dx)
    ux, uy = dx / L, dy / L
    clean_ops = sorted(
        [(max(0.05, min(L - 0.05, o["s0"])), max(0.05, min(L - 0.05, o["s1"])),
          max(0.0, min(h - 0.05, o["z0"])), max(0.05, min(h, o["z1"])))
         for o in (ops or []) if o["s1"] > o["s0"] + 0.05],
        key=lambda x: x[0],
    )
    ms, cs = [], 0.0

    def add_s(sa, sb, za, zb):
        w, hh = sb - sa, zb - za
        if w < 0.03 or hh < 0.03:
            return
        sm = 0.5 * (sa + sb)
        ms.append(make_box([ax + ux * sm, ay + uy * sm, z0 + 0.5 * (za + zb)], [w, thick, hh], yaw, rgba))

    for s0, s1, z_a, z_b in clean_ops:
        if s0 > cs + 0.03: add_s(cs, s0, 0.0, h)
        if z_a > 0.03: add_s(s0, s1, 0.0, z_a)
        if z_b < h - 0.03: add_s(s0, s1, z_b, h)
        cs = max(cs, s1)
    if cs < L - 0.03: add_s(cs, L, 0.0, h)
    return ms


for txt_p in sorted(RES.glob("*_spatiallm.txt")):
    bname = txt_p.name.replace("_spatiallm.txt", "")
    txt = txt_p.read_text(encoding="utf-8")
    min_shift = np.zeros(3)
    gen_sec = 0.0
    for ln in txt.splitlines():
        m = re.match(r"#\s*min_shift:\s*([^,]+),\s*([^,]+),\s*([^,]+)", ln)
        if m: min_shift = np.array([float(m.group(1)), float(m.group(2)), float(m.group(3))])
        m2 = re.match(r"#\s*gen_sec:\s*([0-9.]+)", ln)
        if m2: gen_sec = float(m2.group(1))

    walls, ops_by_w, boxes = {}, {}, []
    for ln in txt.splitlines():
        ln = ln.strip()
        mw = re.match(r"(\w+)\s*=\s*Wall\(([^)]+)\)", ln)
        if mw:
            vs = [float(x.strip()) for x in mw.group(2).split(",")]
            if len(vs) >= 7:
                su = BIN_M if max(abs(vs[0]), abs(vs[3]), abs(vs[6])) > 10.0 else 1.0
                walls[mw.group(1)] = {
                    "ax": vs[0]*su + min_shift[0], "ay": vs[1]*su + min_shift[1], "az": vs[2]*su + min_shift[2],
                    "bx": vs[3]*su + min_shift[0], "by": vs[4]*su + min_shift[1], "bz": vs[5]*su + min_shift[2],
                    "h": vs[6]*su, "t": max(0.14, vs[7]*su if len(vs) > 7 else 0.14),
                }
        md = re.match(r"(\w+)\s*=\s*(Door|Window)\(([^)]+)\)", ln)
        if md:
            ps = [x.strip() for x in md.group(3).split(",")]
            if len(ps) >= 6:
                px, py, pz, wo, ho = [float(x) for x in ps[1:6]]
                su = BIN_M if max(abs(px), abs(py), abs(ho)) > 10.0 else 1.0
                ops_by_w.setdefault(ps[0], []).append({
                    "kind": md.group(2), "px": px*su + min_shift[0], "py": py*su + min_shift[1],
                    "pz": pz*su + min_shift[2], "w": wo*su, "h": ho*su,
                })
        mb = re.match(r"(\w+)\s*=\s*Bbox\(([^)]+)\)", ln)
        if mb:
            ps = [x.strip() for x in mb.group(2).split(",")]
            if len(ps) >= 8:
                px, py, pz, hd, sx, sy, sz = [float(x) for x in ps[1:8]]
                su = BIN_M if max(abs(px), abs(py), abs(sx)) > 10.0 else 1.0
                yaw = ((hd - 320.0) / 640.0) * 2.0 * math.pi if abs(hd) > 6.5 else hd
                boxes.append({
                    "cls": ps[0], "px": px*su + min_shift[0], "py": py*su + min_shift[1], "pz": pz*su + min_shift[2],
                    "yaw": yaw, "sx": sx*su, "sy": sy*su, "sz": sz*su,
                })

    sh_ms, fn_ms, wxy = [], [], []
    dxf = ezdxf.new("R2010")
    msp = dxf.modelspace()
    dxf.layers.add("WALLS", color=4); dxf.layers.add("OPENINGS", color=3); dxf.layers.add("FURNITURE", color=1)
    for wid, w in walls.items():
        ax, ay, bx, by = w["ax"], w["ay"], w["bx"], w["by"]
        wxy.extend([[ax, ay], [bx, by]])
        L = max(math.hypot(bx - ax, by - ay), 1e-4)
        ux, uy = (bx - ax) / L, (by - ay) / L
        lops = []
        for o in ops_by_w.get(wid, []):
            sc = (o["px"] - ax) * ux + (o["py"] - ay) * uy
            zl = max(0.0, o["pz"] - w["az"] - 0.5 * o["h"]) if o["kind"] == "Window" else 0.0
            lops.append({"s0": sc - 0.5 * o["w"], "s1": sc + 0.5 * o["w"], "z0": zl, "z1": zl + o["h"]})
            msp.add_circle((o["px"], o["py"]), radius=0.5 * o["w"], dxfattribs={"layer": "OPENINGS"})
        sh_ms.extend(make_wall(ax, ay, bx, by, w["az"], w["h"], w["t"], lops))
        msp.add_line((ax, ay), (bx, by), dxfattribs={"layer": "WALLS"})

    if len(wxy) >= 3:
        arr = np.array(wxy)
        zf_min = float(min(w["az"] for w in walls.values()))
        sh_ms.append(make_box([0.5*(arr[:,0].min()+arr[:,0].max()), 0.5*(arr[:,1].min()+arr[:,1].max()), zf_min - 0.06],
                              [max(0.5, arr[:,0].max()-arr[:,0].min()), max(0.5, arr[:,1].max()-arr[:,1].min()), 0.12], rgba=(178,166,152,255)))
    for b in boxes:
        fn_ms.append(make_box([b["px"], b["py"], b["pz"]], [max(0.08, b["sx"]), max(0.08, b["sy"]), max(0.08, b["sz"])], b["yaw"], (214,58,52,255)))
        msp.add_circle((b["px"], b["py"]), radius=0.25 * max(b["sx"], b["sy"]), dxfattribs={"layer": "FURNITURE"})

    dxf_p = RES / f"{bname}_spatiallm.dxf"
    dxf.saveas(str(dxf_p))
    out_glb = RES / f"{bname}_spatiallm.glb"
    if sh_ms:
        sc = trimesh.Scene()
        sh_c = trimesh.util.concatenate(sh_ms); sh_c.vertices = zup_to_yup(np.asarray(sh_c.vertices, dtype=np.float32))
        sc.add_geometry(sh_c, node_name="cad_shell", geom_name="cad_shell")
        ft = 0
        if fn_ms:
            fn_c = trimesh.util.concatenate(fn_ms); fn_c.vertices = zup_to_yup(np.asarray(fn_c.vertices, dtype=np.float32))
            sc.add_geometry(fn_c, node_name="interior_furniture", geom_name="interior_furniture")
            ft = len(fn_c.faces)
        sc.export(str(out_glb))
        metrics.setdefault(bname, {}).update({
            "slm_glb": out_glb.name,
            "slm_dxf": dxf_p.name,
            "slm_sec": round(gen_sec, 1),
            "slm_walls": len(walls),
            "slm_openings": sum(len(v) for v in ops_by_w.values()),
            "slm_furniture": len(boxes),
            "slm_triangles": int(len(sh_c.faces) + ft),
        })
        print(f"  [SLM COMPILED] {bname}: {len(walls)}W / {sum(len(v) for v in ops_by_w.values())}O / {len(boxes)}F -> {len(sh_c.faces)+ft} tris")

(RES / "multi_building_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

# 2. Publish KMITL KLLC Hall & KMITL Engineering Facade to digital-twin-web/public/assets/buildings/!
def publish_kmitl_site(bname: str, label: str, glb_src: Path, dxf_src: Path | None, stats: dict):
    dst = WEB_B / bname
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copy2(glb_src, dst / glb_src.name)
    dxf_url = None
    if dxf_src and dxf_src.is_file():
        shutil.copy2(dxf_src, dst / dxf_src.name)
        dxf_url = f"/assets/buildings/{bname}/{dxf_src.name}"

    sc = trimesh.load(str(dst / glb_src.name), force="scene")
    combo = trimesh.util.concatenate(list(sc.geometry.values()))
    vmin, vmax = combo.vertices.min(axis=0), combo.vertices.max(axis=0)
    pad = 0.8
    xmin, xmax, zmin, zmax = float(vmin[0])-pad, float(vmax[0])+pad, float(vmin[2])-pad, float(vmax[2])+pad
    mm = np.full((512, 512, 3), (13, 14, 17), dtype=np.uint8)
    step = max(1, len(combo.faces) // 2500)
    for f in combo.faces[::step]:
        pts = combo.vertices[f]
        p2 = [(int(np.clip((v[0]-xmin)/(xmax-xmin)*511, 0, 511)), int(np.clip((v[2]-zmin)/(zmax-zmin)*511, 0, 511))) for v in pts]
        cv2.line(mm, p2[0], p2[1], (125, 211, 252), 1, cv2.LINE_AA)
    cv2.imwrite(str(dst / "map_floor_1.png"), mm)

    meta = {
        "building_id": bname,
        "name": label,
        "cad_mode": True,
        "cad_glb_url": f"/assets/buildings/{bname}/{glb_src.name}",
        "dxf_url": dxf_url,
        "cad_stats": stats,
        "floors": [{"id": "floor_1", "label": "Floor 1 (KMITL)", "camera_y": 1.6, "default_view": {"position": [0, 1.6, 0], "station_id": 0}}],
        "rooms": [],
        "minimap": {"x_min": round(xmin, 3), "x_max": round(xmax, 3), "z_min": round(zmin, 3), "z_max": round(zmax, 3),
                    "images": {"floor_1": f"/assets/buildings/{bname}/map_floor_1.png"}},
    }
    (dst / "twin_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"  [PUBLISHED WEB] {bname} -> {dst}")

# Publish KMITL KLLC Hall (prefer SpatialLM if >= 4 walls else Hybrid CAD) & KMITL Engineering Facade (TSDF 3D Building)
kllc_m = metrics.get("kmitl_kllc_hall", {})
if kllc_m.get("slm_walls", 0) >= 4 and (RES / "kmitl_kllc_hall_spatiallm.glb").is_file():
    publish_kmitl_site("kmitl_kllc_hall", "KMITL KLLC Library Hall (AI CAD)", RES / "kmitl_kllc_hall_spatiallm.glb", RES / "kmitl_kllc_hall_spatiallm.dxf",
                       {"ai_walls": kllc_m["slm_walls"], "ai_openings": kllc_m["slm_openings"], "hybrid_triangles": kllc_m["slm_triangles"]})
elif (RES / "kmitl_kllc_hall_hybrid_cad.glb").is_file():
    publish_kmitl_site("kmitl_kllc_hall", "KMITL KLLC Library Hall (Hybrid CAD)", RES / "kmitl_kllc_hall_hybrid_cad.glb", RES / "kmitl_kllc_hall_cad.dxf",
                       {"hybrid_triangles": kllc_m.get("shell_tris", 0) + kllc_m.get("furn_tris", 0)})

if (RES / "kmitl_eng_facade_tsdf.glb").is_file():
    eng_m = metrics.get("kmitl_eng_facade", {})
    publish_kmitl_site("kmitl_eng_facade", "KMITL Engineering Building (3D Scan)", RES / "kmitl_eng_facade_tsdf.glb", None,
                       {"hybrid_triangles": eng_m.get("tsdf_triangles", 0)})

# 3. Render crisp 4-building x 4-row WebGL2 comparison board!
HTML = """<!doctype html><html><head><meta charset="utf-8"/>
<style>html,body{margin:0;width:100%;height:100%;overflow:hidden;background:#0b0e14;}</style>
<script type="importmap">{"imports":{"three":"/three/build/three.module.js","three/addons/":"/three/examples/jsm/"}}</script>
</head><body><script type="module">
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
const p = new URLSearchParams(location.search);
const glb = p.get('glb'), mode = p.get('mode') || 'color';
const scene = new THREE.Scene();
scene.background = new THREE.Color(mode === 'xray' ? 0x05080f : 0x0f1218);
const camera = new THREE.PerspectiveCamera(42, window.innerWidth / window.innerHeight, 0.05, 300);
const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.outputColorSpace = THREE.SRGBColorSpace;
document.body.appendChild(renderer.domElement);
scene.add(new THREE.HemisphereLight(0xf8fafc, 0x1e293b, 1.05));
const d1 = new THREE.DirectionalLight(0xffffff, 1.35); d1.position.set(12, 20, 14); scene.add(d1);
const d2 = new THREE.DirectionalLight(0x93c5fd, 0.45); d2.position.set(-14, 10, -12); scene.add(d2);
const grid = new THREE.GridHelper(24, 24, 0x1e293b, 0x141b27); grid.position.y = -0.15; scene.add(grid);
new GLTFLoader().load('/models/' + glb, (gltf) => {
  const root = gltf.scene;
  root.traverse((obj) => {
    if (!obj.isMesh) return;
    obj.geometry.computeVertexNormals();
    if (mode === 'color') {
      const hasVC = Boolean(obj.geometry.getAttribute('color'));
      obj.material = new THREE.MeshStandardMaterial({ color: hasVC ? 0xffffff : 0xdbe4ee, vertexColors: hasVC, roughness: 0.78, side: THREE.DoubleSide });
    } else if (mode === 'clay') {
      obj.material = new THREE.MeshStandardMaterial({ color: 0xdbe4ee, roughness: 0.7, metalness: 0.05, side: THREE.DoubleSide });
    } else {
      const isF = (obj.name || '').toLowerCase().includes('furniture');
      obj.material = new THREE.MeshBasicMaterial({ color: isF ? 0xef4444 : 0x38bdf8, transparent: true, opacity: isF ? 0.34 : 0.20, side: THREE.DoubleSide, depthWrite: false });
      const edges = new THREE.EdgesGeometry(obj.geometry, 18);
      obj.add(new THREE.LineSegments(edges, new THREE.LineBasicMaterial({ color: isF ? 0xf87171 : 0x7dd3fc, transparent: true, opacity: 0.80 })));
    }
  });
  const box = new THREE.Box3().setFromObject(root);
  const ctr = box.getCenter(new THREE.Vector3());
  const sz = box.getSize(new THREE.Vector3());
  const span = Math.max(sz.x, sz.y, sz.z, 3.0);
  scene.add(root);
  const dist = span * 1.42;
  camera.position.set(ctr.x + dist * 0.72, ctr.y + dist * 0.62, ctr.z + dist * 0.72);
  camera.lookAt(ctr);
  renderer.render(scene, camera);
  window.__READY = true;
}, undefined, () => { window.__READY = 'ERR'; });
</script></body></html>"""
(RES / "viewer.html").write_text(HTML, encoding="utf-8")

THREE_DIR = ROOT / "digital-twin-web" / "node_modules" / "three"
class H(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a): pass
    def translate_path(self, path):
        c = path.split("?", 1)[0]
        if c.startswith("/three/"): return str(THREE_DIR / c[len("/three/"):])
        if c.startswith("/models/"): return str(RES / c[len("/models/"):])
        return str(RES / c.lstrip("/"))

with socket.socket() as s:
    s.bind(("127.0.0.1", 0)); PORT = s.getsockname()[1]
httpd = socketserver.TCPServer(("127.0.0.1", PORT), H)
threading.Thread(target=httpd.serve_forever, daemon=True).start()

# Extract sample input frame for Row 1
IN_FRAMES = {}
with zipfile.ZipFile(BENCH / "batch_4buildings_2d.zip", "r") as zin:
    for b in ["kmitl_kllc_hall", "kmitl_kllc_atrium", "kmitl_eng_facade", "eth_cab_corridor"]:
        cand = f"{b}/frame_010.jpg"
        if cand in zin.namelist():
            fp = RES / f"{b}_input.jpg"
            fp.write_bytes(zin.read(cand))
            IN_FRAMES[b] = fp

COLS = [
    ("kmitl_kllc_hall", "1. KMITL KLLC Library Hall (สจล.)"),
    ("kmitl_kllc_atrium", "2. KMITL KLLC 2F Atrium (สจล.)"),
    ("kmitl_eng_facade", "3. KMITL Engineering Exterior (สจล.)"),
    ("eth_cab_corridor", "4. ETH Zurich CAB Corridor"),
]
SHOTS = ART / "scratch" / "kmitl_shots"
SHOTS.mkdir(parents=True, exist_ok=True)

la = ["--enable-webgl", "--ignore-gpu-blocklist"] + (["--use-gl=angle", "--use-angle=d3d11"] if os.name == "nt" else [])
with sync_playwright() as p:
    try: browser = p.chromium.launch(channel="chrome", headless=True, args=la)
    except Exception: browser = p.chromium.launch(headless=True, args=la)
    page = browser.new_page(viewport={"width": 640, "height": 420})

    def snap(glb_n, mode, out_p):
        if not glb_n or not (RES / glb_n).is_file(): return
        page.goto(f"http://127.0.0.1:{PORT}/viewer.html?glb={glb_n}&mode={mode}", wait_until="networkidle")
        page.wait_for_function("window.__READY !== undefined", timeout=15000)
        page.wait_for_timeout(140)
        page.screenshot(path=str(out_p))

    for b, _ in COLS:
        m = metrics.get(b, {})
        snap(m.get("tsdf_glb"), "color", SHOTS / f"{b}_r2.png")
        if m.get("exterior"):
            snap(m.get("tsdf_glb"), "clay", SHOTS / f"{b}_r3.png")
            snap(m.get("tsdf_glb"), "xray", SHOTS / f"{b}_r4.png")
        else:
            snap(m.get("slm_glb"), "xray", SHOTS / f"{b}_r3.png")
            snap(m.get("hybrid_glb"), "xray", SHOTS / f"{b}_r4.png")
    browser.close()
httpd.shutdown()

CW, CH, PAD, HEAD, SUB = 520, 330, 14, 54, 26
sheet = Image.new("RGB", (CW * 4 + PAD * 5, HEAD + (CH + SUB) * 4 + PAD * 5), (11, 14, 20))
draw = ImageDraw.Draw(sheet)
for ci, (b, title) in enumerate(COLS):
    m = metrics.get(b, {})
    x0 = PAD + ci * (CW + PAD)
    draw.rectangle([x0, PAD, x0 + CW, PAD + HEAD - 6], fill=(22, 28, 38))
    draw.text((x0 + 10, PAD + 8), title, fill=(244, 246, 250))
    if m.get("exterior"):
        st = f"VGGT {m.get('vggt_sec')}s | TSDF {m.get('tsdf_triangles',0):,} tris ({m.get('tsdf_mb')} MB)"
    else:
        st = f"VGGT {m.get('vggt_sec')}s | SLM {m.get('slm_walls',0)}W/{m.get('slm_openings',0)}O/{m.get('slm_furniture',0)}F | Hyb {m.get('shell_walls',0)}W"
    draw.text((x0 + 10, PAD + 28), st, fill=(148, 163, 184))

    rows = [
        (IN_FRAMES.get(b), "Row 1: Raw 2D Camera Frame (No LiDAR / No Pose)"),
        (SHOTS / f"{b}_r2.png", "Row 2: VGGT-1B + Textured TSDF 3D Mesh"),
        (SHOTS / f"{b}_r3.png", "Row 3: Clay Exterior 3D Mesh" if m.get("exterior") else "Row 3: SpatialLM1.1 AI CAD (X-Ray Blueprint)"),
        (SHOTS / f"{b}_r4.png", "Row 4: Exterior X-Ray Blueprint" if m.get("exterior") else "Row 4: Hybrid Manhattan CAD + Real 3D Furniture"),
    ]
    for ri, (img_p, rlbl) in enumerate(rows):
        y0 = PAD + HEAD + ri * (CH + SUB + PAD)
        draw.rectangle([x0, y0, x0 + CW, y0 + SUB], fill=(18, 23, 31))
        draw.text((x0 + 10, y0 + 6), rlbl, fill=(125, 211, 252) if "X-Ray" in rlbl or "Hybrid" in rlbl else (203, 213, 225))
        if img_p and Path(img_p).is_file():
            sheet.paste(Image.open(img_p).convert("RGB").resize((CW, CH), Image.LANCZOS), (x0, y0 + SUB))

for dst in [ART / "kmitl_multi_building_cad_showcase.png", ROOT / "experiments" / "visual_reports" / "kmitl_multi_building_cad_showcase.png"]:
    sheet.save(dst, quality=92)
print("Saved 4-building KMITL visual report ->", dst)

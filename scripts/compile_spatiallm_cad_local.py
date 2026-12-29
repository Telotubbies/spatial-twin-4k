"""
Compiles SpatialLM1.1-Qwen-0.5B CAD layout output (m3_spatiallm_layout.txt)
into clean human-CAD-spec solid polygon mesh (m3_spatiallm_cad.glb) + AutoCAD DXF (m3_spatiallm_cad.dxf)
and merges metrics into benchmark_metrics.json (0.00 CU local!).
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import ezdxf
import numpy as np
import trimesh

RES = Path(r"c:\Users\Gigabyte\Downloads\demo\outputs\cad_benchmark_t4\extracted")
TXT_P = RES / "m3_spatiallm_layout.txt"
MET_P = RES / "benchmark_metrics.json"
assert TXT_P.is_file(), f"Missing {TXT_P}"

layout_txt = TXT_P.read_text(encoding="utf-8")
min_shift = np.zeros(3, dtype=np.float64)
gen_sec = 0.0
for line in layout_txt.splitlines():
    m = re.match(r"#\s*min_shift:\s*([^,]+),\s*([^,]+),\s*([^,]+)", line)
    if m:
        min_shift = np.array([float(m.group(1)), float(m.group(2)), float(m.group(3))])
    m2 = re.match(r"#\s*gen_sec:\s*([0-9.]+)", line)
    if m2:
        gen_sec = float(m2.group(1))


def zup_to_yup_pts(pts: np.ndarray) -> np.ndarray:
    out = np.empty_like(pts, dtype=np.float32)
    out[..., 0] = pts[..., 0]
    out[..., 1] = pts[..., 2]
    out[..., 2] = -pts[..., 1]
    return out


def make_box(center_zup, size_xyz, yaw_rad=0.0, rgba=(226, 234, 244, 255)) -> trimesh.Trimesh:
    m = trimesh.creation.box(extents=size_xyz)
    T = np.eye(4)
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    T[0, 0], T[0, 1] = c, -s
    T[1, 0], T[1, 1] = s, c
    T[:3, 3] = center_zup
    m.apply_transform(T)
    m.visual.vertex_colors = np.tile(np.array(rgba, dtype=np.uint8), (len(m.vertices), 1))
    return m


def make_wall(ax, ay, bx, by, z0, height, thickness=0.14, openings=None, rgba=(226, 234, 244, 255)):
    dx, dy = bx - ax, by - ay
    L = math.hypot(dx, dy)
    if L < 0.08:
        return []
    yaw = math.atan2(dy, dx)
    ux, uy = dx / L, dy / L
    ops = []
    for op in (openings or []):
        s0 = max(0.05, min(L - 0.05, op["s0"]))
        s1 = max(s0 + 0.05, min(L - 0.05, op["s1"]))
        oz0 = max(0.0, min(height - 0.05, op["z0"]))
        oz1 = max(oz0 + 0.05, min(height, op["z1"]))
        ops.append((s0, s1, oz0, oz1))
    ops.sort(key=lambda x: x[0])

    meshes, cur_s = [], 0.0

    def add_sub(sa, sb, za, zb):
        w, h = sb - sa, zb - za
        if w < 0.03 or h < 0.03:
            return
        sm = 0.5 * (sa + sb)
        meshes.append(make_box([ax + ux * sm, ay + uy * sm, z0 + 0.5 * (za + zb)], [w, thickness, h], yaw_rad=yaw, rgba=rgba))

    for s0, s1, oz0, oz1 in ops:
        if s0 > cur_s + 0.03:
            add_sub(cur_s, s0, 0.0, height)
        if oz0 > 0.03:
            add_sub(s0, s1, 0.0, oz0)
        if oz1 < height - 0.03:
            add_sub(s0, s1, oz1, height)
        cur_s = max(cur_s, s1)
    if cur_s < L - 0.03:
        add_sub(cur_s, L, 0.0, height)
    return meshes


# SpatialLM1.1 uses exact 2.0 cm (0.02 m) integer coordinate bins!
BIN_M = 0.02
walls_dict, openings_by_wall, bboxes = {}, {}, []
for line in layout_txt.splitlines():
    line = line.strip()
    m_w = re.match(r"(\w+)\s*=\s*Wall\(([^)]+)\)", line)
    if m_w:
        vals = [float(v.strip()) for v in m_w.group(2).split(",")]
        if len(vals) >= 7:
            # Auto-detect quantized integer bins (values > 10) vs meters
            s_unit = BIN_M if max(abs(vals[0]), abs(vals[3]), abs(vals[6])) > 10.0 else 1.0
            walls_dict[m_w.group(1)] = {
                "ax": vals[0] * s_unit + min_shift[0], "ay": vals[1] * s_unit + min_shift[1], "az": vals[2] * s_unit + min_shift[2],
                "bx": vals[3] * s_unit + min_shift[0], "by": vals[4] * s_unit + min_shift[1], "bz": vals[5] * s_unit + min_shift[2],
                "height": vals[6] * s_unit, "thickness": max(0.14, (vals[7] * s_unit) if len(vals) > 7 else 0.14),
            }
    m_d = re.match(r"(\w+)\s*=\s*(Door|Window)\(([^)]+)\)", line)
    if m_d:
        parts = [v.strip() for v in m_d.group(3).split(",")]
        if len(parts) >= 6:
            wid = parts[0]
            px, py, pz, w_op, h_op = [float(x) for x in parts[1:6]]
            s_unit = BIN_M if max(abs(px), abs(py), abs(h_op)) > 10.0 else 1.0
            openings_by_wall.setdefault(wid, []).append({
                "kind": m_d.group(2), "px": px * s_unit + min_shift[0], "py": py * s_unit + min_shift[1],
                "pz": pz * s_unit + min_shift[2], "w": w_op * s_unit, "h": h_op * s_unit
            })
    m_b = re.match(r"(\w+)\s*=\s*Bbox\(([^)]+)\)", line)
    if m_b:
        parts = [v.strip() for v in m_b.group(2).split(",")]
        if len(parts) >= 8:
            cls_name = parts[0]
            px, py, pz, hd, sx, sy, sz = [float(x) for x in parts[1:8]]
            s_unit = BIN_M if max(abs(px), abs(py), abs(sx)) > 10.0 else 1.0
            # SpatialLM1.1 verified heading bins: 320 -> 0 deg, 480 -> +90 deg (640 bins = 360 deg)
            yaw_rad = ((hd - 320.0) / 640.0) * 2.0 * math.pi if abs(hd) > 6.5 else hd
            bboxes.append({
                "cls": cls_name, "px": px * s_unit + min_shift[0], "py": py * s_unit + min_shift[1],
                "pz": pz * s_unit + min_shift[2], "yaw": yaw_rad,
                "sx": sx * s_unit, "sy": sy * s_unit, "sz": sz * s_unit
            })

shell_meshes = []
furn_meshes = []
dxf = ezdxf.new("R2010")
msp = dxf.modelspace()
dxf.layers.add("WALLS", color=4)
dxf.layers.add("OPENINGS", color=3)
dxf.layers.add("FURNITURE", color=1)

wall_xy = []
for wid, w in walls_dict.items():
    ax, ay, bx, by = w["ax"], w["ay"], w["bx"], w["by"]
    wall_xy.extend([[ax, ay], [bx, by]])
    L = max(math.hypot(bx - ax, by - ay), 1e-4)
    ux, uy = (bx - ax) / L, (by - ay) / L
    local_ops = []
    for op in openings_by_wall.get(wid, []):
        s_ctr = (op["px"] - ax) * ux + (op["py"] - ay) * uy
        z_lo = max(0.0, op["pz"] - w["az"] - 0.5 * op["h"]) if op["kind"] == "Window" else 0.0
        local_ops.append({"s0": s_ctr - 0.5 * op["w"], "s1": s_ctr + 0.5 * op["w"], "z0": z_lo, "z1": z_lo + op["h"]})
        msp.add_circle((op["px"], op["py"]), radius=0.5 * op["w"], dxfattribs={"layer": "OPENINGS"})
    shell_meshes.extend(make_wall(ax, ay, bx, by, w["az"], w["height"], max(0.14, w["thickness"]), openings=local_ops))
    msp.add_line((ax, ay), (bx, by), dxfattribs={"layer": "WALLS"})

if len(wall_xy) >= 3:
    wxy = np.array(wall_xy)
    xmin, xmax = float(wxy[:, 0].min()), float(wxy[:, 0].max())
    ymin, ymax = float(wxy[:, 1].min()), float(wxy[:, 1].max())
    z_floor = float(min(w["az"] for w in walls_dict.values()))
    shell_meshes.append(make_box([0.5*(xmin+xmax), 0.5*(ymin+ymax), z_floor - 0.06],
                                 [max(0.5, xmax-xmin), max(0.5, ymax-ymin), 0.12], rgba=(178, 166, 152, 255)))

for b in bboxes:
    furn_meshes.append(make_box([b["px"], b["py"], b["pz"]],
                                [max(0.08, b["sx"]), max(0.08, b["sy"]), max(0.08, b["sz"])],
                                yaw_rad=b["yaw"], rgba=(214, 58, 52, 255)))
    msp.add_circle((b["px"], b["py"]), radius=0.25 * max(b["sx"], b["sy"]), dxfattribs={"layer": "FURNITURE"})

dxf.saveas(str(RES / "m3_spatiallm_cad.dxf"))
out_glb = RES / "m3_spatiallm_cad.glb"
if shell_meshes:
    out_scene = trimesh.Scene()
    shell_c = trimesh.util.concatenate(shell_meshes)
    shell_c.vertices = zup_to_yup_pts(np.asarray(shell_c.vertices, dtype=np.float32))
    out_scene.add_geometry(shell_c, node_name="cad_shell", geom_name="cad_shell")
    f_tris, f_verts = 0, 0
    if furn_meshes:
        furn_c = trimesh.util.concatenate(furn_meshes)
        furn_c.vertices = zup_to_yup_pts(np.asarray(furn_c.vertices, dtype=np.float32))
        out_scene.add_geometry(furn_c, node_name="interior_furniture", geom_name="interior_furniture")
        f_tris, f_verts = len(furn_c.faces), len(furn_c.vertices)
    out_scene.export(str(out_glb))
    info = {
        "glb": out_glb.name,
        "vertices": int(len(shell_c.vertices) + f_verts),
        "triangles": int(len(shell_c.faces) + f_tris),
        "watertight": bool(shell_c.is_watertight),
        "size_mb": round(out_glb.stat().st_size / 1e6, 2),
        "sec": round(gen_sec, 1),
        "walls": len(walls_dict),
        "doors_windows": sum(len(v) for v in openings_by_wall.values()),
        "furniture_boxes": len(bboxes),
        "wall_planarity_cm": 0.0,
        "dxf": "m3_spatiallm_cad.dxf",
        "status": "ok",
    }
else:
    info = {"status": "failed", "error": "No CAD primitives parsed from SpatialLM output"}

metrics = json.loads(MET_P.read_text(encoding="utf-8")) if MET_P.is_file() else {"methods": {}}
metrics["methods"]["m3_spatiallm_cad"] = info
MET_P.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
print("[M3 COMPILED]", json.dumps(info, indent=2))

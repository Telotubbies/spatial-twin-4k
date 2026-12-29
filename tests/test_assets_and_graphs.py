"""
CI Stage 1 — Asset, Graph & Metadata Integrity Tests.
Verifies every building registered in digital-twin-web/src/main.js has:
  - Valid twin_metadata.json & streetview_graph.json
  - Valid 2D floor plans (map_floor_*.png)
  - Existing, non-empty, 4096x2048 panoramas (WebP or JPEG) for every station
  - Valid neighbor IDs and connected walkable graph
  - Zero unreferenced orphan pano_* files left in public assets
"""
from __future__ import annotations

import json
import unittest
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT / "digital-twin-web" / "public"

BUILDINGS = {
    "mp3d_residence_full": (
        PUBLIC / "assets/buildings/mp3d_residence_full/twin_metadata.json",
        PUBLIC / "assets/buildings/mp3d_residence_full/streetview/streetview_graph.json",
    ),
    "mp3d_suite": (
        PUBLIC / "assets/buildings/mp3d_suite/twin_metadata.json",
        PUBLIC / "assets/buildings/mp3d_suite/streetview/streetview_graph.json",
    ),
    "eth_cab": (
        PUBLIC / "assets/twin_metadata.json",
        PUBLIC / "assets/streetview/streetview_graph.json",
    ),
}


class TestBuildingAssetsAndGraphs(unittest.TestCase):
    def test_cad_2d_house_glb_and_dxf_assets(self):
        cad_dir = PUBLIC / "assets/buildings/cad_2d_house"
        meta_p = cad_dir / "twin_metadata.json"
        self.assertTrue(meta_p.is_file(), f"Missing CAD metadata: {meta_p}")
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        self.assertTrue(meta.get("cad_mode"))
        for key in ("cad_glb_url", "cad_ai_glb_url", "dxf_url", "ai_dxf_url"):
            rel = meta.get(key)
            self.assertTrue(rel, f"Missing {key} in cad_2d_house metadata")
            f = PUBLIC / rel.lstrip("/")
            self.assertTrue(f.is_file() and f.stat().st_size > 1_000, f"Missing or tiny CAD file: {f}")

    def test_all_buildings_metadata_and_floorplans(self):
        for bid, (meta_p, graph_p) in BUILDINGS.items():
            with self.subTest(building=bid):
                self.assertTrue(meta_p.is_file(), f"Missing metadata: {meta_p}")
                self.assertTrue(graph_p.is_file(), f"Missing graph: {graph_p}")
                meta = json.loads(meta_p.read_text(encoding="utf-8"))
                self.assertGreaterEqual(len(meta.get("floors", [])), 1, f"{bid}: no floors")
                self.assertIn("minimap", meta, f"{bid}: missing minimap config")
                for fl in meta["floors"]:
                    img_url = meta["minimap"]["images"].get(fl["id"])
                    self.assertTrue(img_url, f"{bid}: missing floor plan for {fl['id']}")
                    img_file = PUBLIC / img_url.lstrip("/")
                    self.assertTrue(img_file.is_file(), f"{bid}: missing floor plan image {img_file}")
                if bid == "mp3d_residence_full":
                    dh = PUBLIC / meta["dollhouse_url"].split("?")[0].lstrip("/")
                    wl = PUBLIC / meta["walls_url"].split("?")[0].lstrip("/")
                    self.assertTrue(dh.is_file() and dh.stat().st_size > 100_000, f"Missing 3D dollhouse binary: {dh}")
                    self.assertTrue(wl.is_file() and wl.stat().st_size > 1_000, f"Missing X-Ray walls JSON: {wl}")

    def test_all_panoramas_4k_and_no_orphans(self):
        for bid, (_, graph_p) in BUILDINGS.items():
            with self.subTest(building=bid):
                graph = json.loads(graph_p.read_text(encoding="utf-8"))
                stations = graph.get("stations", [])
                self.assertGreater(len(stations), 0, f"{bid}: 0 stations")
                if bid == "mp3d_residence_full":
                    self.assertEqual(len(stations), 131, "Full residence must include all 131 viewpoints")

                referenced = set()
                for s in stations:
                    raw_url = s["pano_url"].split("?")[0]
                    pano_file = PUBLIC / raw_url.lstrip("/")
                    self.assertTrue(pano_file.is_file(), f"{bid}: missing pano {pano_file}")
                    self.assertGreater(pano_file.stat().st_size, 30_000, f"{bid}: corrupted/tiny pano {pano_file}")
                    with Image.open(pano_file) as im:
                        self.assertEqual(im.size, (4096, 2048), f"{bid}: {pano_file.name} not 4K ({im.size})")
                    referenced.add(pano_file.name)
                    if "preview_url" in s:
                        prev_f = PUBLIC / s["preview_url"].split("?")[0].lstrip("/")
                        self.assertTrue(prev_f.is_file(), f"{bid}: missing preview {prev_f}")
                    if "depth_url" in s:
                        dep_f = PUBLIC / s["depth_url"].split("?")[0].lstrip("/")
                        self.assertTrue(dep_f.is_file(), f"{bid}: missing metric depth {dep_f}")

                on_disk = {p.name for p in graph_p.parent.glob("pano_*.*")}
                orphans = on_disk - referenced
                self.assertEqual(orphans, set(), f"{bid}: unreferenced orphan panos found: {sorted(orphans)[:5]}")

    def test_walkable_graph_integrity_and_connectivity(self):
        for bid, (_, graph_p) in BUILDINGS.items():
            with self.subTest(building=bid):
                stations = json.loads(graph_p.read_text(encoding="utf-8"))["stations"]
                by_id = {s["id"]: s for s in stations}
                self.assertEqual(len(by_id), len(stations), f"{bid}: duplicate station IDs")

                for s in stations:
                    self.assertIn("pos", s)
                    self.assertEqual(len(s["pos"]), 3)
                    for nb in s["neighbors"]:
                        self.assertIn(nb["id"], by_id, f"{bid}: dangling neighbor {nb['id']} from {s['id']}")
                        self.assertNotEqual(nb["id"], s["id"], f"{bid}: self-loop on {s['id']}")

                if bid == "mp3d_residence_full":
                    # Entire 3-floor building (corridors + staircases) must be 1 single connected graph!
                    vis, q = {stations[0]["id"]}, [stations[0]["id"]]
                    while q:
                        cur = q.pop(0)
                        for nb in by_id[cur]["neighbors"]:
                            if nb["id"] not in vis:
                                vis.add(nb["id"])
                                q.append(nb["id"])
                    self.assertEqual(len(vis), len(stations), f"{bid}: disconnected building ({len(vis)}/{len(stations)})")
                    stair_cnt = sum(1 for s in stations for nb in s["neighbors"] if nb.get("stair"))
                    self.assertGreater(stair_cnt, 0, f"{bid}: expected real inter-floor stair links")
                else:
                    floors = sorted({s["floor"] for s in stations})
                    for fl in floors:
                        fl_ids = [s["id"] for s in stations if s["floor"] == fl]
                        vis, q = {fl_ids[0]}, [fl_ids[0]]
                        while q:
                            cur = q.pop(0)
                            for nb in by_id[cur]["neighbors"]:
                                nid = nb["id"]
                                if nid not in vis and by_id[nid]["floor"] == fl:
                                    vis.add(nid)
                                    q.append(nid)
                        self.assertEqual(len(vis), len(fl_ids), f"{bid} floor {fl}: disconnected ({len(vis)}/{len(fl_ids)})")


if __name__ == "__main__":
    unittest.main()

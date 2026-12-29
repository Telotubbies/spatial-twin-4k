"""
CI Stage 1 — Asset, Graph & Metadata Integrity Tests.
Verifies every building registered in digital-twin-web/src/main.js has:
  - Valid twin_metadata.json & streetview_graph.json
  - Valid 2D floor plans (map_floor_*.png)
  - Existing, non-empty, 4096x2048 panoramas for every station
  - Valid neighbor IDs and single connected component per floor
  - Zero unreferenced orphan pano_*.jpg files left in public assets
"""
from __future__ import annotations

import json
import unittest
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT / "digital-twin-web" / "public"

BUILDINGS = {
    "mp3d_residence": (
        PUBLIC / "assets/buildings/mp3d_residence/twin_metadata.json",
        PUBLIC / "assets/buildings/mp3d_residence/streetview/streetview_graph.json",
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

    def test_all_panoramas_4k_and_no_orphans(self):
        for bid, (_, graph_p) in BUILDINGS.items():
            with self.subTest(building=bid):
                graph = json.loads(graph_p.read_text(encoding="utf-8"))
                stations = graph.get("stations", [])
                self.assertGreater(len(stations), 0, f"{bid}: 0 stations")

                referenced = set()
                for s in stations:
                    raw_url = s["pano_url"].split("?")[0]
                    pano_file = PUBLIC / raw_url.lstrip("/")
                    self.assertTrue(pano_file.is_file(), f"{bid}: missing pano {pano_file}")
                    self.assertGreater(pano_file.stat().st_size, 40_000, f"{bid}: corrupted/tiny pano {pano_file}")
                    with Image.open(pano_file) as im:
                        self.assertEqual(im.size, (4096, 2048), f"{bid}: {pano_file.name} not 4K ({im.size})")
                    referenced.add(pano_file.name)

                # Zero orphan pano_*.jpg files left behind in deployment directory
                on_disk = {p.name for p in graph_p.parent.glob("pano_*.jpg")}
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

                # Verify single connected walkable component per floor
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
                    self.assertEqual(
                        len(vis),
                        len(fl_ids),
                        f"{bid} floor {fl}: disconnected stations ({len(vis)}/{len(fl_ids)} reachable)",
                    )


if __name__ == "__main__":
    unittest.main()

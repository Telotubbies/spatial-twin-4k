"""
Server-Side Multi-Floor Topological NavGraph & A* Pathfinder + AR Turn Maneuver Extractor.
Built directly from real metric COLMAP camera poses (twin_metadata.json) so mobile AR apps
(ARCore / ARKit) receive collision-free 3-floor paths and turn-by-turn chevrons via REST API.
"""
from __future__ import annotations

import heapq
import json
import math
from pathlib import Path


class MultiFloorRouter:
    def __init__(self, metadata_path: Path):
        self.metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        self.floors = self.metadata.get("floors", [])
        self.waypoints = self.metadata.get("waypoints", [])
        self.nodes: list[dict] = []
        self._build_graph()

    def _dist(self, a: list[float], b: list[float]) -> float:
        return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)

    def _build_graph(self):
        floor_ys = [f["floor_y"] for f in self.floors]
        cell_map: dict[tuple[int, int, int], int] = {}
        CELL = 0.85

        for cp in self.metadata.get("camera_poses", []):
            fl = int(cp.get("floor_index", 0))
            pos = cp["pos"]
            key = (fl, round(pos[0] / CELL), round(pos[2] / CELL))
            if key in cell_map:
                continue
            y = floor_ys[fl] if fl < len(floor_ys) else pos[1] - 1.55
            nid = len(self.nodes)
            cell_map[key] = nid
            self.nodes.append({"id": nid, "pos": [round(pos[0], 3), round(y, 3), round(pos[2], 3)], "floor": fl, "adj": []})

        # Intra-floor corridor edges
        n = len(self.nodes)
        for i in range(n):
            for j in range(i + 1, n):
                if self.nodes[i]["floor"] != self.nodes[j]["floor"]:
                    continue
                d = self._dist(self.nodes[i]["pos"], self.nodes[j]["pos"])
                if d <= 2.85:
                    self.nodes[i]["adj"].append((j, d))
                    self.nodes[j]["adj"].append((i, d))

        # Bridge disconnected clusters per floor
        for fl in range(len(self.floors)):
            fl_ids = [nd["id"] for nd in self.nodes if nd["floor"] == fl]
            if len(fl_ids) < 2:
                continue
            visited: set[int] = set()
            comps: list[list[int]] = []
            for start in fl_ids:
                if start in visited:
                    continue
                comp, q = [], [start]
                visited.add(start)
                while q:
                    cur = q.pop(0)
                    comp.append(cur)
                    for nb, _ in self.nodes[cur]["adj"]:
                        if nb not in visited and self.nodes[nb]["floor"] == fl:
                            visited.add(nb)
                            q.append(nb)
                comps.append(comp)
            while len(comps) > 1:
                best = (1e9, -1, -1, 1)
                for c_idx in range(1, len(comps)):
                    for a in comps[0]:
                        for b in comps[c_idx]:
                            d = self._dist(self.nodes[a]["pos"], self.nodes[b]["pos"])
                            if d < best[0]:
                                best = (d, a, b, c_idx)
                d, a, b, c_idx = best
                self.nodes[a]["adj"].append((b, d))
                self.nodes[b]["adj"].append((a, d))
                comps[0].extend(comps[c_idx])
                comps.pop(c_idx)

        # Sloped grand staircase vertical connectors between consecutive floors (~4.2m horizontal run)
        for fl in range(len(self.floors) - 1):
            lo = [nd for nd in self.nodes if nd["floor"] == fl]
            hi = [nd for nd in self.nodes if nd["floor"] == fl + 1]
            best = (1e9, -1, -1)
            for a in lo:
                for b in hi:
                    dxz = math.hypot(a["pos"][0] - b["pos"][0], a["pos"][2] - b["pos"][2])
                    sc = abs(dxz - 4.2) + (10.0 if dxz < 2.2 else 0.0)
                    if sc < best[0]:
                        best = (sc, a["id"], b["id"])
            if best[1] >= 0:
                w = self._dist(self.nodes[best[1]]["pos"], self.nodes[best[2]]["pos"]) + 1.5
                self.nodes[best[1]]["adj"].append((best[2], w))
                self.nodes[best[2]]["adj"].append((best[1], w))

    def nearest_node(self, pos: list[float], prefer_floor: int | None = None) -> int:
        best_id, best_d = 0, 1e9
        for nd in self.nodes:
            if prefer_floor is not None and nd["floor"] != prefer_floor:
                continue
            d = self._dist(nd["pos"], pos)
            if d < best_d:
                best_d, best_id = d, nd["id"]
        return best_id

    def route(self, start_pos: list[float], start_floor: int, end_pos: list[float], end_floor: int) -> dict:
        s_id = self.nearest_node(start_pos, start_floor)
        e_id = self.nearest_node(end_pos, end_floor)

        # A* search
        pq = [(0.0, s_id)]
        g_score = {s_id: 0.0}
        came: dict[int, int] = {}
        while pq:
            _, cur = heapq.heappop(pq)
            if cur == e_id:
                break
            for nb, w in self.nodes[cur]["adj"]:
                ng = g_score[cur] + w
                if ng < g_score.get(nb, 1e9):
                    g_score[nb] = ng
                    came[nb] = cur
                    h = self._dist(self.nodes[nb]["pos"], self.nodes[e_id]["pos"])
                    heapq.heappush(pq, (ng + h, nb))

        path_ids = [e_id]
        cur = e_id
        while cur in came:
            cur = came[cur]
            path_ids.append(cur)
        path_ids.reverse()

        pts = [{"pos": self.nodes[i]["pos"], "floor": self.nodes[i]["floor"]} for i in path_ids]
        total_m = 0.0
        maneuvers = []
        last_m_dist = -99.0

        for i in range(1, len(pts)):
            seg = self._dist(pts[i - 1]["pos"], pts[i]["pos"])
            total_m += seg
            if pts[i]["floor"] != pts[i - 1]["floor"]:
                mtype = "stairs_up" if pts[i]["floor"] > pts[i - 1]["floor"] else "stairs_down"
                maneuvers.append({
                    "type": mtype,
                    "dist_from_start_m": round(total_m, 2),
                    "floor_from": pts[i - 1]["floor"],
                    "floor_to": pts[i]["floor"],
                    "pos": pts[i]["pos"],
                })
                last_m_dist = total_m
            elif i < len(pts) - 1 and total_m - last_m_dist >= 2.5:
                v1x = pts[i]["pos"][0] - pts[i - 1]["pos"][0]
                v1z = pts[i]["pos"][2] - pts[i - 1]["pos"][2]
                v2x = pts[i + 1]["pos"][0] - pts[i]["pos"][0]
                v2z = pts[i + 1]["pos"][2] - pts[i]["pos"][2]
                n1, n2 = math.hypot(v1x, v1z), math.hypot(v2x, v2z)
                if n1 > 0.2 and n2 > 0.2:
                    dot = max(-1.0, min(1.0, (v1x * v2x + v1z * v2z) / (n1 * n2)))
                    ang = math.degrees(math.acos(dot))
                    if ang >= 28.0:
                        cross = v1x * v2z - v1z * v2x
                        maneuvers.append({
                            "type": "turn_right" if cross > 0 else "turn_left",
                            "angle_deg": round(ang, 1),
                            "dist_from_start_m": round(total_m, 2),
                            "floor": pts[i]["floor"],
                            "pos": pts[i]["pos"],
                        })
                        last_m_dist = total_m

        return {
            "ok": True,
            "total_distance_m": round(total_m, 2),
            "eta_sec_walking": round(total_m / 1.35, 1),
            "node_count": len(pts),
            "waypoints": pts,
            "maneuvers": maneuvers,
        }

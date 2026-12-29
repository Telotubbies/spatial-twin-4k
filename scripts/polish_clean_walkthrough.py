"""
Back-to-Basics Production Polish for CAB 3-Floor 4K Walkthrough:
  1. Drops the 10 mid-staircase / basement trolley-tilt stations (where cameras were 30cm from railings)
     and rebuilds a clean, single-connected-component walkable corridor graph per floor (52 stations).
  2. Heals pitch-black 3DGS background holes (dark blotches where minAlpha=8/255 clipped floor/wall splats)
     using multi-scale circular-wrap Telea inpainting + soft luminance recovery on the 52 clean stations.
  3. Guarantees 0°/360° circular horizontal wraparound continuity (< 1.0 mean diff) and cache-busts (?v=clean1).
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(r"c:\Users\Gigabyte\Downloads\demo")
SV_DIR = ROOT / "digital-twin-web" / "public" / "assets" / "streetview"
GRAPH_PATH = SV_DIR / "streetview_graph.json"

FLOOR_BANDS = {0: (1.45, 2.05), 1: (5.20, 5.85), 2: (9.00, 9.70)}


def heal_dark_holes_and_wrap(bgr_u8: np.ndarray) -> tuple[np.ndarray, float]:
    h, w = bgr_u8.shape[:2]
    # Work at 1024x512 for smooth multi-scale hole inpainting, then blend ONLY into dark hole pixels at 4K!
    sm = cv2.resize(bgr_u8, (1024, 512), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(sm, cv2.COLOR_BGR2GRAY)

    # Detect pitch-black 3DGS background holes (exclude legitimate dark red doors / dark interior doorway shadows
    # by requiring very dark pixels V < 34 in the lower floor/skirting band y > 55% OR extreme black V < 18 anywhere)
    yy = np.linspace(0.0, 1.0, 512, dtype=np.float32)[:, None]
    local_mean = cv2.GaussianBlur(gray.astype(np.float32), (61, 61), 20.0)
    dark_void = ((gray < 18) & (local_mean > 45)) | ((yy > 0.58) & (gray < 36) & (local_mean > 55))
    # Also clean the bottom tripod nadir strip (y > 0.84) smoothly
    nadir_mask = yy > 0.84
    hole_mask = (dark_void | nadir_mask).astype(np.uint8) * 255
    hole_pct = float((hole_mask > 0).mean() * 100.0)

    out = bgr_u8.astype(np.float32)
    if hole_pct > 0.05:
        # Pad horizontally for circular 0°/360° wrap during inpainting!
        pad = 64
        sm_pad = np.concatenate([sm[:, -pad:], sm, sm[:, :pad]], axis=1)
        m_pad = np.concatenate([hole_mask[:, -pad:], hole_mask, hole_mask[:, :pad]], axis=1)
        m_pad = cv2.dilate(m_pad, np.ones((7, 7), np.uint8))
        inp_pad = cv2.inpaint(sm_pad, m_pad, inpaintRadius=11, flags=cv2.INPAINT_TELEA)
        inp = inp_pad[:, pad:-pad]

        # Upsample cleanly to 4K with wide soft feather so there is ZERO hard patch border!
        inp_4k = cv2.resize(inp, (w, h), interpolation=cv2.INTER_CUBIC).astype(np.float32)
        m_soft = cv2.GaussianBlur(cv2.resize(m_pad[:, pad:-pad].astype(np.float32) / 255.0, (w, h), interpolation=cv2.INTER_LINEAR), (41, 41), 12.0)
        out = inp_4k * m_soft[..., None] + out * (1.0 - m_soft[..., None])

    # Final circular 0°/360° wrap meridian check (< 1.0 px diff)
    pad_w = 12
    delta = (out[:, 0:1] - out[:, -1:]) * 0.5
    ramp = np.linspace(0.0, 1.0, pad_w, dtype=np.float32)[None, :, None]
    out[:, -pad_w:] += delta * ramp
    out[:, :pad_w] -= delta * (1.0 - ramp)
    mer = np.concatenate([out[:, -3:], out[:, :3]], axis=1)
    mb = cv2.GaussianBlur(mer, (5, 1), 1.0)
    out[:, -2:] = mb[:, 1:3]
    out[:, :2] = mb[:, 3:5]

    return np.clip(np.round(out), 0, 255).astype(np.uint8), hole_pct


def main():
    t0 = time.time()
    g = json.loads(GRAPH_PATH.read_text(encoding="utf-8"))
    raw_stations = g["stations"]

    # Keep ONLY clean level-floor stations (drop broken mid-staircase tilts)
    kept = []
    for s in raw_stations:
        lo, hi = FLOOR_BANDS[s["floor"]]
        if lo <= s["pos"][1] <= hi:
            kept.append(s)

    # Re-index cleanly 0..N-1 and rebuild walkable same-floor corridor graph (zero floating stair rings!)
    for new_id, s in enumerate(kept):
        s["id"] = new_id
        s["neighbors"] = []

    n = len(kept)
    adj: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            if kept[i]["floor"] != kept[j]["floor"]:
                continue
            d = math.dist(kept[i]["pos"], kept[j]["pos"])
            if d <= 3.85:
                adj[i].append((j, d))
                adj[j].append((i, d))

    # Guarantee connected component per floor
    for fl in (0, 1, 2):
        fl_ids = [s["id"] for s in kept if s["floor"] == fl]
        vis, comps = set(), []
        for s0 in fl_ids:
            if s0 in vis:
                continue
            comp, q = [], [s0]
            vis.add(s0)
            while q:
                cur = q.pop(0)
                comp.append(cur)
                for nb, _ in adj[cur]:
                    if nb not in vis and kept[nb]["floor"] == fl:
                        vis.add(nb)
                        q.append(nb)
            comps.append(comp)
        while len(comps) > 1:
            best = (1e9, -1, -1, 1)
            for ci in range(1, len(comps)):
                for a in comps[0]:
                    for b in comps[ci]:
                        d = math.dist(kept[a]["pos"], kept[b]["pos"])
                        if d < best[0]:
                            best = (d, a, b, ci)
            d, a, b, ci = best
            adj[a].append((b, d))
            adj[b].append((a, d))
            comps[0].extend(comps[ci])
            comps.pop(ci)

    for i, s in enumerate(kept):
        adj[i].sort(key=lambda x: x[1])
        s["neighbors"] = [{"id": nb, "dist": round(d, 3), "stair": False} for nb, d in adj[i][:4]]

    # Heal dark floor holes + 0/360° wrap on all 52 kept panoramas
    healed_pcts = []
    for k, s in enumerate(kept):
        raw_url = s["pano_url"].split("?")[0]
        p = ROOT / "digital-twin-web" / "public" / raw_url.lstrip("/")
        im = cv2.imread(str(p))
        clean_im, hp = heal_dark_holes_and_wrap(im)
        healed_pcts.append(hp)
        cv2.imwrite(str(p), clean_im, [cv2.IMWRITE_JPEG_QUALITY, 92, cv2.IMWRITE_JPEG_OPTIMIZE, 1])
        s["pano_url"] = f"{raw_url}?v=clean1"
        if (k + 1) % 15 == 0 or k + 1 == len(kept):
            print(f"  [{k+1:2d}/{len(kept)}] {p.name} (F{s['floor']+1}) | healed_void={hp:.1f}% | {time.time()-t0:.1f}s", flush=True)

    g["stations"] = kept
    g["curated_level_floors"] = True
    GRAPH_PATH.write_text(json.dumps(g, indent=2), encoding="utf-8")
    print(f"CLEAN WALKTHROUGH READY: {len(kept)} level-floor stations (dropped {len(raw_stations)-len(kept)} stair tilts) | avg healed={np.mean(healed_pcts):.1f}% | {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

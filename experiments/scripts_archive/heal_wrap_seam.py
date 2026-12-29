import json, cv2, numpy as np
from pathlib import Path

ROOT = Path(r"c:\Users\Gigabyte\Downloads\demo")
GRAPH = ROOT / "digital-twin-web/public/assets/streetview/streetview_graph.json"
g = json.loads(GRAPH.read_text(encoding="utf-8"))

diffs_before, diffs_after = [], []
for st in g["stations"]:
    raw_url = st["pano_url"].split("?")[0]
    p = ROOT / "digital-twin-web/public" / raw_url.lstrip("/")
    im = cv2.imread(str(p)).astype(np.float32)
    d0 = float(np.mean(np.abs(im[:, 0] - im[:, -1])))
    diffs_before.append(d0)

    # Check if there's also a 1-2px bright/dark edge artifact on column 0 or w-1 from prior Sobel/pyrDown!
    # Replace extreme 2-pixel border linearly from col -3 and col +2 across the circular wrap, then smooth delta over +-12px
    left_ref = im[:, 2:3]
    right_ref = im[:, -3:-2]
    im[:, -2:-1] = right_ref * 0.8 + left_ref * 0.2
    im[:, -1:] = right_ref * 0.6 + left_ref * 0.4
    im[:, 0:1] = right_ref * 0.4 + left_ref * 0.6
    im[:, 1:2] = right_ref * 0.2 + left_ref * 0.8

    pad = 14
    delta = (im[:, 0:1] - im[:, -1:]) * 0.5
    ramp = np.linspace(0.0, 1.0, pad, dtype=np.float32)[None, :, None]
    im[:, -pad:] += delta * ramp
    im[:, :pad] -= delta * (1.0 - ramp)

    mer = np.concatenate([im[:, -4:], im[:, :4]], axis=1)
    mer_blur = cv2.GaussianBlur(mer, (5, 1), 1.0)
    im[:, -2:] = mer_blur[:, 2:4]
    im[:, :2] = mer_blur[:, 4:6]

    d1 = float(np.mean(np.abs(im[:, 0] - im[:, -1])))
    diffs_after.append(d1)
    cv2.imwrite(str(p), np.clip(np.round(im), 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 93, cv2.IMWRITE_JPEG_OPTIMIZE, 1])
    st["pano_url"] = f"{raw_url}?v=mit2"

GRAPH.write_text(json.dumps(g, indent=2), encoding="utf-8")
n = len(g["stations"])
print(f"Healed 0/360 wrap seam across {n} panos | mean diff: {np.mean(diffs_before):.2f} -> {np.mean(diffs_after):.2f} | max: {np.max(diffs_before):.2f} -> {np.max(diffs_after):.2f}")

from pathlib import Path
import time
from playwright.sync_api import sync_playwright

OUT = Path(r"c:\Users\Gigabyte\Downloads\demo\outputs\viz_clean")
OUT.mkdir(parents=True, exist_ok=True)
URL = "http://localhost:5173/"

console_errors = []
page_errors = []

with sync_playwright() as p:
    browser = p.chromium.launch(
        channel="chrome",
        headless=True,
        args=[
            "--use-gl=angle",
            "--use-angle=d3d11",
            "--enable-webgl",
            "--ignore-gpu-blocklist",
            "--window-size=1440,900",
        ],
    )
    page = browser.new_page(viewport={"width": 1440, "height": 900}, device_scale_factor=1)
    page.on("console", lambda m: console_errors.append(m.text) if m.type == "error" else None)
    page.on("pageerror", lambda e: page_errors.append(str(e)))

    page.goto(URL, wait_until="networkidle", timeout=60000)
    # Wait until loading overlay fades out
    page.wait_for_function(
        "() => { const el = document.getElementById('loading-overlay'); return !el || el.classList.contains('fade-out'); }",
        timeout=60000,
    )
    # Wait for SparkJS initial splat sort & crisp frames
    time.sleep(2.5)
    page.screenshot(path=str(OUT / "01_clean_floor1_atrium.png"))
    print("Captured 01_clean_floor1_atrium.png")

    # Floor 2 Photo 3D
    page.locator("#floor-buttons button", has_text="2F").click()
    time.sleep(2.0)
    page.screenshot(path=str(OUT / "02_clean_floor2_corridor.png"))
    print("Captured 02_clean_floor2_corridor.png")

    # Floor 3 Photo 3D
    page.locator("#floor-buttons button", has_text="3F").click()
    time.sleep(2.0)
    page.screenshot(path=str(OUT / "03_clean_floor3_gallery.png"))
    print("Captured 03_clean_floor3_gallery.png")

    # Floor 1 + Map Popover
    page.locator("#floor-buttons button", has_text="1F").click()
    time.sleep(1.4)
    page.locator("#btn-map-toggle").click()
    time.sleep(0.6)
    page.screenshot(path=str(OUT / "04_clean_map_popover.png"))
    print("Captured 04_clean_map_popover.png")
    page.locator("#btn-map-toggle").click()
    time.sleep(0.3)

    # Polygon Solid Mesh (Floor 2)
    page.locator("#floor-buttons button", has_text="2F").click()
    time.sleep(0.8)
    page.locator("#view-buttons button[data-view='mesh']").click()
    time.sleep(3.2)  # wait for GLB load
    page.screenshot(path=str(OUT / "05_clean_polygon_mesh.png"))
    print("Captured 05_clean_polygon_mesh.png")

    # Dollhouse 3-Floor Clean Cutaway
    page.locator("#view-buttons button[data-view='dollhouse']").click()
    time.sleep(2.0)
    page.screenshot(path=str(OUT / "06_clean_dollhouse.png"))
    print("Captured 06_clean_dollhouse.png")

    browser.close()

print(f"CONSOLE_ERRORS: {len(console_errors)}")
for e in console_errors:
    print("  ERR:", e)
print(f"PAGE_ERRORS: {len(page_errors)}")
for e in page_errors:
    print("  PAGEERR:", e)
assert len(console_errors) == 0 and len(page_errors) == 0, "Runtime errors detected!"

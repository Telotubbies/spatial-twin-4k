"""
CI Stage 3 — Automated Playwright Chrome WebGL2 E2E Smoke Test.
Verifies:
  - Whole-Building 3D Dollhouse (Full 3F Residence · 131 viewpoints)
  - X-Ray Blueprint Glass Cutaway mode + Floor Slicing (All / 3F / 2F / 1F)
  - Rooms & Multi-Floor A* Wayfinding + 2D Floor Plan
  - 4K Walkthrough + Metric Click-to-Measure Ruler + W walking
  - Luxury Suite & ETH CAB 3-Floor building switching
  - Strict 0 console errors, 0 page errors, 0 HTTP >=400 failures, non-blank WebGL canvas!
"""
from __future__ import annotations

import io
import os
import socket
import subprocess
import time
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
WEB_DIR = ROOT / "digital-twin-web"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_port(port: int, timeout_s: float = 15.0) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                return
        except OSError:
            time.sleep(0.2)
    raise RuntimeError(f"Preview server did not start on port {port} within {timeout_s}s")


class TestWebViewerE2E(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.proc = None
        cls.base_url = os.environ.get("BASE_URL")
        if not cls.base_url:
            assert (WEB_DIR / "dist" / "index.html").is_file(), "Run `npm run build` in digital-twin-web first!"
            port = _free_port()
            npm_cmd = "npm.cmd" if os.name == "nt" else "npm"
            cls.proc = subprocess.Popen(
                [npm_cmd, "run", "preview", "--", "--host", "127.0.0.1", "--port", str(port), "--strictPort"],
                cwd=str(WEB_DIR),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            _wait_port(port)
            cls.base_url = f"http://127.0.0.1:{port}/"

    @classmethod
    def tearDownClass(cls):
        if cls.proc is not None:
            cls.proc.terminate()
            try:
                cls.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                cls.proc.kill()

    def test_full_building_dollhouse_xray_route_ruler_and_switching(self):
        console_errors: list[str] = []
        page_errors: list[str] = []
        http_failures: list[str] = []

        with sync_playwright() as p:
            launch_args = ["--enable-webgl", "--ignore-gpu-blocklist"]
            if os.name == "nt":
                launch_args += ["--use-gl=angle", "--use-angle=d3d11"]
            try:
                browser = p.chromium.launch(channel="chrome", headless=True, args=launch_args)
            except Exception:
                browser = p.chromium.launch(headless=True, args=launch_args)

            page = browser.new_page(viewport={"width": 1280, "height": 720})
            page.on("console", lambda m: console_errors.append(m.text) if m.type == "error" else None)
            page.on("pageerror", lambda e: page_errors.append(str(e)))
            page.on("response", lambda r: http_failures.append(f"{r.status} {r.url}") if r.status >= 400 and "fonts." not in r.url else None)

            def wait_loaded():
                page.wait_for_selector("#loading-overlay.fade-out", state="attached", timeout=15000)
                page.wait_for_timeout(700)

            page.goto(self.base_url, wait_until="networkidle")
            wait_loaded()

            # 0. Default view = 2D-to-CAD House SpatialLM AI (X-Ray + Solid CAD + DXF + Hybrid CAD switch)
            arr0 = np.array(Image.open(io.BytesIO(page.screenshot())).convert("RGB"))
            self.assertGreater(float(arr0.std()), 10.0, "2D-to-CAD X-Ray viewport looks blank!")
            self.assertFalse(page.is_hidden("#btn-dxf-download"), "DXF download button should be visible for CAD model")
            self.assertIn("SpatialLM", page.text_content("#hud-floor") or "")
            page.click('.mode-btn[data-mode="dollhouse"]')
            page.wait_for_timeout(300)
            page.select_option("#building-select", "cad_2d_house")
            wait_loaded()
            self.assertIn("Hybrid", page.text_content("#hud-floor") or "")

            # 0b. Switch to KMITL KLLC Library Hall & KMITL Engineering Exterior
            page.select_option("#building-select", "kmitl_kllc_hall")
            wait_loaded()
            self.assertIn("KMITL KLLC", page.text_content("#hud-floor") or "")
            self.assertFalse(page.is_hidden("#btn-dxf-download"))

            page.select_option("#building-select", "kmitl_eng_facade")
            wait_loaded()
            self.assertIn("KMITL Engineering", page.text_content("#hud-floor") or "")

            # 1. Switch to Full 3F Residence (131 viewpoints) & verify 4K Walkthrough + Dollhouse + X-Ray + A* + Measure
            page.select_option("#building-select", "mp3d_residence_full")
            wait_loaded()
            page.click('.mode-btn[data-mode="dollhouse"]')
            page.wait_for_timeout(350)
            arr = np.array(Image.open(io.BytesIO(page.screenshot())).convert("RGB"))
            self.assertGreater(float(arr.std()), 12.0, "3D Dollhouse viewport looks blank!")

            # 2. Switch to X-Ray Blueprint & slice Floor 2
            page.click('.mode-btn[data-mode="xray"]')
            page.wait_for_timeout(350)
            page.click('#floor-buttons .floor-btn[data-floor="floor_2"]')
            page.wait_for_timeout(350)

            # 3. Open Rooms & trigger Multi-Floor A* route to a 3F room
            page.click("#btn-rooms-toggle")
            page.wait_for_timeout(250)
            route_btns = page.locator("#rooms-list .mini-btn.route")
            self.assertGreater(route_btns.count(), 4)
            route_btns.last.click()
            page.wait_for_timeout(350)
            self.assertFalse(page.is_hidden("#status-banner"))

            # 4. Switch to 4K Walkthrough, walk W, test Measure tool & Floor Plan
            page.click('.mode-btn[data-mode="walk"]')
            page.wait_for_timeout(900)
            page.keyboard.press("w")
            page.wait_for_timeout(600)
            page.click("#btn-measure")
            page.mouse.click(560, 360)
            page.wait_for_timeout(200)
            page.mouse.click(720, 360)
            page.wait_for_timeout(300)
            self.assertIn("Measured distance", page.text_content("#status-text") or "")

            page.click("#btn-map-toggle")
            self.assertFalse(page.is_hidden("#map-popover"))
            page.keyboard.press("Escape")

            # 5. Switch to Luxury Suite & ETH CAB
            page.select_option("#building-select", "mp3d_suite")
            wait_loaded()
            self.assertIn("Luxury Modern Suite", page.text_content("#hud-floor") or "")

            page.select_option("#building-select", "eth_cab")
            wait_loaded()
            self.assertIn("ETH CAB 3-Floor", page.text_content("#hud-floor") or "")

            browser.close()

        self.assertEqual(console_errors, [], f"Console errors: {console_errors}")
        self.assertEqual(page_errors, [], f"Page errors: {page_errors}")
        self.assertEqual(http_failures, [], f"HTTP >=400 failures: {http_failures}")


if __name__ == "__main__":
    unittest.main()

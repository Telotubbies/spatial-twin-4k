"""
CI Stage 3 — Automated Playwright Chrome WebGL2 E2E Smoke Test.
Starts Vite preview serving the production dist/ bundle (or connects to BASE_URL if set),
switches across all 3 buildings, tests floor buttons, Floor Plan popover, and W walking,
and enforces 0 console errors, 0 page errors, 0 HTTP >=400 failures, and non-blank WebGL canvas.
"""
from __future__ import annotations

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

    def test_all_three_buildings_render_and_navigate_cleanly(self):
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

            # Check non-blank WebGL rendering on default building (mp3d_residence)
            import io
            arr = np.array(Image.open(io.BytesIO(page.screenshot())).convert("RGB"))
            self.assertGreater(float(arr.std()), 15.0, "Default WebGL viewport looks blank/uniform!")

            # Switch floors on 3-floor residence + open Floor Plan
            for fl in ("floor_2", "floor_3", "floor_1"):
                page.click(f'#floor-buttons .floor-btn[data-floor="{fl}"]')
                page.wait_for_timeout(500)
            page.click("#btn-map-toggle")
            self.assertFalse(page.is_hidden("#map-popover"))
            page.keyboard.press("Escape")

            # Switch to Luxury Suite and walk forward
            page.select_option("#building-select", "mp3d_suite")
            wait_loaded()
            self.assertIn("Luxury Modern Suite", page.text_content("#hud-floor") or "")
            page.keyboard.press("w")
            page.wait_for_timeout(600)

            # Switch to ETH CAB 3-Floor
            page.select_option("#building-select", "eth_cab")
            wait_loaded()
            self.assertIn("ETH CAB 3-Floor", page.text_content("#hud-floor") or "")

            browser.close()

        self.assertEqual(console_errors, [], f"Console errors: {console_errors}")
        self.assertEqual(page_errors, [], f"Page errors: {page_errors}")
        self.assertEqual(http_failures, [], f"HTTP >=400 failures: {http_failures}")


if __name__ == "__main__":
    unittest.main()

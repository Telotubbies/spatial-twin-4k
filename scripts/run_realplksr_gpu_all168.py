"""
Exports Phips/4xNomosWebPhoto_RealPLKSR to ONNX and runs all 168 Difix3D+ views
(768x768 -> 384x384 -> 4x RealPLKSR -> native 1536x1536 supersampled 4K!)
on the local AMD Radeon RX 7800 XT GPU via ONNX Runtime DirectML (DmlExecutionProvider).
"""
from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import spandrel
import torch
from huggingface_hub import hf_hub_download

ROOT = Path(r"c:\Users\Gigabyte\Downloads\demo")
WORK_DIR = ROOT / "outputs" / "plan_a_difix"
IN_DIR = WORK_DIR / "restored"
OUT_DIR = WORK_DIR / "restored_realplksr_1536"
ONNX_PATH = WORK_DIR / "realplksr_4x_384.onnx"

IN_SZ = 384
OUT_SZ = 1536  # 4x -> 1536x1536 (1.3x supersampled above 4K 1,183px for 104° FOV!)


def ensure_onnx() -> Path:
    if ONNX_PATH.is_file() and ONNX_PATH.stat().st_size > 1_000_000:
        return ONNX_PATH
    print("[ONNX] Loading Phips/4xNomosWebPhoto_RealPLKSR via Spandrel...", flush=True)
    wpath = hf_hub_download(repo_id="Phips/4xNomosWebPhoto_RealPLKSR", filename="4xNomosWebPhoto_RealPLKSR.safetensors")
    desc = spandrel.ModelLoader(device=torch.device("cpu")).load_from_file(wpath)
    model = desc.model.eval()
    dummy = torch.randn(1, 3, IN_SZ, IN_SZ, dtype=torch.float32)
    print(f"[ONNX] Exporting static {IN_SZ}x{IN_SZ} -> {OUT_SZ}x{OUT_SZ} graph to {ONNX_PATH.name}...", flush=True)
    torch.onnx.export(
        model,
        dummy,
        str(ONNX_PATH),
        input_names=["input"],
        output_names=["output"],
        opset_version=17,
        dynamo=False,
    )
    # Self-check: verify ONNX output matches PyTorch reference (< 1e-3 MAE)
    with torch.no_grad():
        ref = model(dummy).numpy()
    sess_cpu = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
    got = sess_cpu.run(None, {"input": dummy.numpy()})[0]
    mae = float(np.abs(ref - got).mean())
    print(f"[ONNX] Parity check vs PyTorch: MAE = {mae:.6f}", flush=True)
    assert mae < 1e-3, f"ONNX parity mismatch: {mae}"
    return ONNX_PATH


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    onnx_file = ensure_onnx()

    so = ort.SessionOptions()
    so.enable_mem_pattern = False  # required by DirectML for stable VRAM reuse
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    sess = ort.InferenceSession(
        str(onnx_file),
        sess_options=so,
        providers=[("DmlExecutionProvider", {"device_id": 0}), "CPUExecutionProvider"],
    )
    print(f"[GPU] Active ONNX providers: {sess.get_providers()}", flush=True)

    files = sorted(IN_DIR.glob("*.jpg"))
    assert len(files) == 168, f"Expected 168 restored Difix views, found {len(files)}"

    # Warmup GPU shader compilation
    _ = sess.run(None, {"input": np.zeros((1, 3, IN_SZ, IN_SZ), dtype=np.float32)})
    print(f"[GPU] DirectML warmup done in {time.time()-t0:.1f}s — upscaling {len(files)} views to {OUT_SZ}x{OUT_SZ}...", flush=True)

    t_loop = time.time()
    for i, p in enumerate(files):
        out_p = OUT_DIR / p.name
        if out_p.is_file() and out_p.stat().st_size > 20_000:
            continue
        bgr = cv2.imread(str(p))
        sm = cv2.resize(bgr, (IN_SZ, IN_SZ), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(sm, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        inp = np.transpose(rgb, (2, 0, 1))[None, ...]
        out = sess.run(None, {"input": inp})[0][0]
        out_rgb = np.clip(np.transpose(out, (1, 2, 0)) * 255.0, 0.0, 255.0).round().astype(np.uint8)
        out_bgr = cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(out_p), out_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95, cv2.IMWRITE_JPEG_OPTIMIZE, 1])

        if (i + 1) % 24 == 0 or i + 1 == len(files):
            dt = time.time() - t_loop
            rate = (i + 1) / max(dt, 1e-3)
            eta = (len(files) - (i + 1)) / max(rate, 1e-3)
            print(f"  [{i+1:3d}/{len(files)}] {rate:.2f} img/s | elapsed={dt:.1f}s | ETA={eta:.1f}s", flush=True)

    print(f"[DONE] All {len(files)} views restored to {OUT_SZ}x{OUT_SZ} via AMD RX 7800 XT DirectML in {time.time()-t0:.1f}s!")


if __name__ == "__main__":
    main()

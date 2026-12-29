"""
Stage 2 of Local NVIDIA Difix3D+ 3DGS Distillation (runs in .venv_difix):
Runs NVIDIA Difix3D+ (nvidia/difix_ref, single-step SD-Turbo diffusion @ timesteps=[199]) on:
  - All 80 novel corridor views (512x640) -> outputs/difix3d_distill/novel_fixed/
  - All 3 Reality View Chase-Cam views (896x512) -> side-by-side Before/After strips in artifacts!
Resumable: skips any image already saved on disk.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
from PIL import Image, ImageDraw

ROOT = Path(r"c:\Users\Gigabyte\Downloads\demo")
sys.path.insert(0, str(ROOT / "tools" / "Difix3D" / "src"))
from pipeline_difix import DifixPipeline  # noqa: E402

OUT_DIR = ROOT / "outputs" / "difix3d_distill"
FIXED_DIR = OUT_DIR / "novel_fixed"
CHASE_OUT = OUT_DIR / "chase_fixed"
ART_DIR = Path(r"C:\Users\Gigabyte\.gemini\antigravity\brain\43c540a5-aa76-44d0-b77b-3e77188c7c4e")
FIXED_DIR.mkdir(parents=True, exist_ok=True)
CHASE_OUT.mkdir(parents=True, exist_ok=True)


def main():
    t0 = time.time()
    manifest = json.loads((OUT_DIR / "manifest.json").read_text(encoding="utf-8"))
    torch.set_num_threads(min(16, torch.get_num_threads() * 2))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    print(f"[Stage 2] Loading cached nvidia/difix_ref on {device} ({dtype}, threads={torch.get_num_threads()})...", flush=True)
    pipe = DifixPipeline.from_pretrained("nvidia/difix_ref", torch_dtype=dtype, local_files_only=True)
    pipe.set_progress_bar_config(disable=True)
    pipe.to(device)
    print(f"          Loaded in {time.time() - t0:.1f}s", flush=True)

    # 1. Restore the 3 wide Reality View Chase-Cam frames first & export labeled Before/After strips!
    for ch in manifest["chase_views"]:
        out_fx = CHASE_OUT / f"{ch['tag']}_difix.png"
        in_im = Image.open(ch["raw_path"]).convert("RGB")
        w, h = in_im.size
        ref_im = Image.open(ch["ref_path"]).convert("RGB").resize((w, h), Image.Resampling.LANCZOS)
        if not out_fx.exists():
            tc = time.time()
            with torch.no_grad():
                fx = pipe(
                    prompt="remove degradation",
                    image=in_im,
                    ref_image=ref_im,
                    num_inference_steps=1,
                    timesteps=[199],
                    guidance_scale=0.0,
                    height=h,
                    width=w,
                ).images[0]
            fx.save(out_fx)
            print(f"  [Chase] {ch['tag']} ({w}x{h}) restored in {time.time() - tc:.1f}s", flush=True)
        else:
            fx = Image.open(out_fx).convert("RGB")
        # Save side-by-side comparison strip into artifacts
        hdr = 34
        strip = Image.new("RGB", (w * 2 + 8, h + hdr), (14, 17, 23))
        draw = ImageDraw.Draw(strip)
        strip.paste(in_im, (0, hdr))
        strip.paste(fx, (w + 8, hdr))
        draw.text((10, 9), f"CAB 3DGS Reality View Chase-Cam ({ch['tag']})", fill=(255, 195, 120))
        draw.text((w + 18, 9), "NVIDIA Difix3D+ (1-step Diffusion Restored)", fill=(105, 245, 175))
        strip.save(ART_DIR / f"difix3d_{ch['tag']}.png")

    # 2. Restore all 80 novel corridor views for 3DGS distillation
    novels = manifest["novel_poses"]
    t_loop = time.time()
    done_new = 0
    for rec in novels:
        out_p = FIXED_DIR / rec["filename"]
        if out_p.exists() and out_p.stat().st_size > 10_000:
            continue
        in_im = Image.open(rec["raw_path"]).convert("RGB")
        w, h = rec["width"], rec["height"]
        ref_im = Image.open(rec["ref_path"]).convert("RGB").resize((w, h), Image.Resampling.LANCZOS)
        t1 = time.time()
        with torch.no_grad():
            fx = pipe(
                prompt="remove degradation",
                image=in_im,
                ref_image=ref_im,
                num_inference_steps=1,
                timesteps=[199],
                guidance_scale=0.0,
                height=h,
                width=w,
            ).images[0]
        fx.save(out_p)
        done_new += 1
        avg = (time.time() - t_loop) / done_new
        rem = (len(novels) - (rec["idx"] + 1)) * avg
        if (rec["idx"] + 1) % 5 == 0 or rec["idx"] == 0:
            print(
                f"  [Difix {rec['idx']+1:2d}/{len(novels)}] F{rec['floor']} {rec['filename']} | "
                f"{time.time()-t1:.1f}s (avg {avg:.1f}s, ETA {rem/60:.1f} min)",
                flush=True,
            )

    print(f"\n[Stage 2 DONE] All {len(novels)} novel corridor views restored in {(time.time()-t0)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()

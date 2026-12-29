"""
Prepare & validate a 100% InstantGS-compatible COLMAP dataset from
data/cab_3floor_colmap -> data/cab_3floor_instantgs + outputs/cab_3floor_instantgs.zip.

Fixes InstantGS's strict flat-filename requirement in tools/InstantGS/utils/colmap.py:
  "image name must be a file name without folders"
"""
from __future__ import annotations

import shutil
import sys
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(r"c:\Users\Gigabyte\Downloads\demo")
SRC = ROOT / "data" / "cab_3floor_colmap"
DST = ROOT / "data" / "cab_3floor_instantgs"
ZIP_OUT = ROOT / "outputs" / "cab_3floor_instantgs.zip"

sys.path.insert(0, str(ROOT / "scripts"))
from colmap_io import read_images_binary, write_images_binary  # noqa: E402


def flatten_name(rel_name: str) -> str:
    return rel_name.replace("\\", "/").replace("/", "__")


def main() -> None:
    if DST.exists():
        shutil.rmtree(DST)
    (DST / "images").mkdir(parents=True, exist_ok=True)
    (DST / "sparse" / "0").mkdir(parents=True, exist_ok=True)

    # Copy cameras.bin and points3D.bin unchanged
    for fname in ("cameras.bin", "points3D.bin"):
        shutil.copy2(SRC / "sparse" / "0" / fname, DST / "sparse" / "0" / fname)

    # Rewrite images.bin with flat unique image filenames & copy RGB frames
    images = read_images_binary(SRC / "sparse" / "0" / "images.bin", read_points2d=True)
    new_stems = []
    for img in images.values():
        src_img = SRC / "images" / img.name
        if not src_img.is_file():
            raise FileNotFoundError(f"Missing image: {src_img}")
        flat = flatten_name(img.name)
        shutil.copy2(src_img, DST / "images" / flat)
        img.name = flat
        new_stems.append(Path(flat).stem)

    dups = [k for k, v in Counter(new_stems).items() if v > 1]
    if dups:
        raise ValueError(f"Duplicate flattened stems found: {dups[:5]}")

    write_images_binary(images, DST / "sparse" / "0" / "images.bin")

    # Validate directly using official InstantGS utils/colmap.py!
    sys.path.insert(0, str(ROOT / "tools" / "InstantGS"))
    from utils.colmap import (  # noqa: E402
        read_extrinsics_binary,
        read_intrinsics_binary,
        read_points3d_binary,
    )

    cams = read_intrinsics_binary(str(DST / "sparse" / "0" / "cameras.bin"))
    extr = read_extrinsics_binary(str(DST / "sparse" / "0" / "images.bin"))
    xyz, rgb = read_points3d_binary(str(DST / "sparse" / "0" / "points3D.bin"))
    missing = [im.name for im in extr.values() if not (DST / "images" / im.name).is_file()]
    assert len(missing) == 0, f"Missing flattened images: {missing[:5]}"
    models = sorted({c.model for c in cams.values()})
    assert set(models).issubset({"PINHOLE", "SIMPLE_PINHOLE"}), f"Unsupported camera models: {models}"

    print(
        f"[OK] Official InstantGS reader verified: {len(extr)} images, "
        f"{len(xyz):,} SfM points, camera models={models}, 0 missing"
    )

    # Package clean ZIP (stored without re-compressing JPEGs for fast upload/unzip)
    ZIP_OUT.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ZIP_OUT, "w", compression=zipfile.ZIP_STORED) as zf:
        for p in sorted(DST.rglob("*")):
            if p.is_file():
                zf.write(p, p.relative_to(DST))
    print(f"[OK] Packaged {ZIP_OUT} ({ZIP_OUT.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()

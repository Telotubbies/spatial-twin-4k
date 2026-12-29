#!/usr/bin/env bash
set -euo pipefail

cleanup() {
  echo "=== Guaranteed Cleanup: colab stop --all ==="
  /home/gigabyte/.local/bin/colab stop --all </dev/null 2>&1 || true
  /home/gigabyte/.local/bin/colab usage </dev/null 2>&1 || true
}
trap cleanup EXIT

IN_ZIP="/mnt/c/Users/Gigabyte/Downloads/demo/outputs/full_building_t4/t4_inputs.zip"
OUT_ZIP="/mnt/c/Users/Gigabyte/Downloads/demo/outputs/full_building_t4/t4_outputs.zip"
SCRIPT="/mnt/c/Users/Gigabyte/Downloads/demo/scripts/remote_t4_depth_dollhouse.py"

test -f "$IN_ZIP"
echo "=== 1. Starting Colab Tesla T4 session ==="
/home/gigabyte/.local/bin/colab new -s t4_dollhouse --gpu T4 </dev/null 2>&1

echo "=== 2. Uploading t4_inputs.zip to Colab T4 ==="
/home/gigabyte/.local/bin/colab upload -s t4_dollhouse "$IN_ZIP" /content/t4_inputs.zip </dev/null 2>&1

echo "=== 3. Running Depth-Anything-V2 Metric + 3D Dollhouse + X-Ray Walls + DINOv2 VPS on T4 ==="
/home/gigabyte/.local/bin/colab exec -s t4_dollhouse --timeout 300 -f "$SCRIPT" </dev/null 2>&1

echo "=== 4. Downloading t4_outputs.zip back to local machine ==="
/home/gigabyte/.local/bin/colab download -s t4_dollhouse /content/t4_outputs.zip "$OUT_ZIP" </dev/null 2>&1
ls -lh "$OUT_ZIP"

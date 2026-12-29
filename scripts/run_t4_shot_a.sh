#!/usr/bin/env bash
set -euo pipefail

cleanup() {
  echo "=== Guaranteed Cleanup: colab stop --all ==="
  timeout 30 /home/gigabyte/.local/bin/colab stop --all </dev/null 2>&1 || true
  timeout 20 /home/gigabyte/.local/bin/colab usage </dev/null 2>&1 || true
}
trap cleanup EXIT

IN_ZIP="/mnt/c/Users/Gigabyte/Downloads/demo/outputs/cad_benchmark_t4/input_2d_photos.zip"
OUT_NPZ="/mnt/c/Users/Gigabyte/Downloads/demo/outputs/cad_benchmark_t4/vggt_bundle.npz"
SCRIPT="/mnt/c/Users/Gigabyte/Downloads/demo/scripts/remote_t4_shot_a_vggt.py"

USAGE_OUT=$(timeout 20 /home/gigabyte/.local/bin/colab usage </dev/null 2>&1)
echo "$USAGE_OUT"
BAL=$(echo "$USAGE_OUT" | grep -oE '[0-9]+\.[0-9]+' | head -n1)
awk -v b="${BAL:-0}" 'BEGIN { if (b < 150.0) { print "ABORT: balance below 150 CU!"; exit 1 } }'

timeout 90 /home/gigabyte/.local/bin/colab new -s t4_vggt --gpu T4 </dev/null 2>&1
timeout 60 /home/gigabyte/.local/bin/colab upload -s t4_vggt "$IN_ZIP" /content/input_2d_photos.zip </dev/null 2>&1
timeout 300 /home/gigabyte/.local/bin/colab exec -s t4_vggt --timeout 280 -f "$SCRIPT" </dev/null 2>&1
timeout 90 /home/gigabyte/.local/bin/colab download -s t4_vggt /content/vggt_bundle.npz "$OUT_NPZ" </dev/null 2>&1
ls -lh "$OUT_NPZ"

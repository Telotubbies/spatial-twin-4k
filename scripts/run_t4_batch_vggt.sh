#!/usr/bin/env bash
set -euo pipefail

cleanup() {
  echo "=== Guaranteed Cleanup: colab stop --all ==="
  timeout 30 /home/gigabyte/.local/bin/colab stop --all </dev/null 2>&1 || true
  timeout 20 /home/gigabyte/.local/bin/colab usage </dev/null 2>&1 || true
}
trap cleanup EXIT

IN_ZIP="/mnt/c/Users/Gigabyte/Downloads/demo/outputs/kmitl_multi_bench/batch_4buildings_2d.zip"
OUT_ZIP="/mnt/c/Users/Gigabyte/Downloads/demo/outputs/kmitl_multi_bench/batch_vggt_bundles.zip"
SCRIPT="/mnt/c/Users/Gigabyte/Downloads/demo/scripts/remote_t4_batch_vggt.py"

test -f "$IN_ZIP"
USAGE_OUT=$(timeout 20 /home/gigabyte/.local/bin/colab usage </dev/null 2>&1)
echo "$USAGE_OUT"
BAL=$(echo "$USAGE_OUT" | grep -oE '[0-9]+\.[0-9]+' | head -n1)
awk -v b="${BAL:-0}" 'BEGIN { if (b < 150.0) { print "ABORT: balance below 150 CU!"; exit 1 } }'

timeout 90 /home/gigabyte/.local/bin/colab new -s t4_kmitl_vggt --gpu T4 </dev/null 2>&1
timeout 60 /home/gigabyte/.local/bin/colab upload -s t4_kmitl_vggt "$IN_ZIP" /content/batch_4buildings_2d.zip </dev/null 2>&1
timeout 360 /home/gigabyte/.local/bin/colab exec -s t4_kmitl_vggt --timeout 340 -f "$SCRIPT" </dev/null 2>&1
timeout 90 /home/gigabyte/.local/bin/colab download -s t4_kmitl_vggt /content/batch_vggt_bundles.zip "$OUT_ZIP" </dev/null 2>&1
ls -lh "$OUT_ZIP"

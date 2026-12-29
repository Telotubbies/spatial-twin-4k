#!/usr/bin/env bash
set -euo pipefail

cleanup() {
  echo "=== Guaranteed Cleanup: colab stop --all ==="
  timeout 30 /home/gigabyte/.local/bin/colab stop --all </dev/null 2>&1 || true
  timeout 20 /home/gigabyte/.local/bin/colab usage </dev/null 2>&1 || true
}
trap cleanup EXIT

IN_PLY="/mnt/c/Users/Gigabyte/Downloads/demo/outputs/cad_benchmark_t4/vggt_scene_45k.ply"
OUT_TXT="/mnt/c/Users/Gigabyte/Downloads/demo/outputs/cad_benchmark_t4/extracted/m3_spatiallm_layout.txt"
SCRIPT="/mnt/c/Users/Gigabyte/Downloads/demo/scripts/remote_t4_shot_b_spatiallm.py"

test -f "$IN_PLY"
USAGE_OUT=$(timeout 20 /home/gigabyte/.local/bin/colab usage </dev/null 2>&1)
echo "$USAGE_OUT"
BAL=$(echo "$USAGE_OUT" | grep -oE '[0-9]+\.[0-9]+' | head -n1)
awk -v b="${BAL:-0}" 'BEGIN { if (b < 150.0) { print "ABORT: balance below 150 CU!"; exit 1 } }'

timeout 90 /home/gigabyte/.local/bin/colab new -s t4_slm --gpu T4 </dev/null 2>&1
timeout 60 /home/gigabyte/.local/bin/colab upload -s t4_slm "$IN_PLY" /content/vggt_scene_45k.ply </dev/null 2>&1
timeout 260 /home/gigabyte/.local/bin/colab exec -s t4_slm --timeout 240 -f "$SCRIPT" </dev/null 2>&1
timeout 60 /home/gigabyte/.local/bin/colab download -s t4_slm /content/m3_spatiallm_layout.txt "$OUT_TXT" </dev/null 2>&1
ls -lh "$OUT_TXT"

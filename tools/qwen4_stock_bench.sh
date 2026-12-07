#!/usr/bin/env bash
# Stock Q5 run for a clean TTY session. Refuses to start when the desktop/apps
# still hold the RAM or the GPU, because a clamped run is not a stock number.
#
#   bash tools/qwen4_stock_bench.sh
#
# The 8-run chat result lands in bench/speed/results/qwen4-q5-chat.json and
# appends rows to bench/speed/runs.log; the engine log is
# strata-qwen4-ud-q5_k_xl.log.
set -euo pipefail
cd "$(dirname "$0")/.."

need_gib=26.0
avail_kib=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
avail_gib=$(awk -v k="$avail_kib" 'BEGIN {printf "%.1f", k/1048576}')
echo "MemAvailable: ${avail_gib} GiB (need >= ${need_gib})"
if awk -v a="$avail_gib" -v n="$need_gib" 'BEGIN {exit !(a < n)}'; then
  echo "Refusing: a clamped run would not be a stock number." >&2
  echo "Log out of the desktop (Ctrl+Alt+F3), log in on the text console, run this again." >&2
  exit 1
fi

gpu_mib=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
if [ -n "${gpu_mib:-}" ] && [ "$gpu_mib" -gt 400 ]; then
  echo "WARNING: ${gpu_mib} MiB already used on the GPU; the desktop is probably still attached." >&2
fi

gov=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo unknown)
echo "CPU governor: ${gov}"
[ "$gov" = "performance" ] || echo "WARNING: governor is ${gov}, not performance" >&2

if (exec 3<>/dev/tcp/127.0.0.1/8080) 2>/dev/null; then
  echo "Refusing: port 8080 is already in use (an old server?)." >&2
  exit 1
fi

exec .venv/bin/python bench/speed/run.py \
  --config strata-qwen4-ud-q5_k_xl.json \
  --model qwen4-q5 --task chat --runs 8 "$@"

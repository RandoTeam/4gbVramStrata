#!/bin/sh
# Build the Qwen4-35B-A3B shape of the `strata` engine on Linux/CUDA.
#
# This is deliberately a second build directory and a second binary: the shipped `strata`
# (flash_next / Qwen3.8) and `strata-fourgbvram` are never reconfigured or overwritten.
#
#   ./tools/build_qwen4.sh
#   STRATA_QWEN4_BUILD_DIR=build-qwen4-tests STRATA_QWEN4_BUILD_TESTS=ON ./tools/build_qwen4.sh
#
# Output:
#   build-qwen4/strata
#   build-dev/strata-qwen4
set -eu

ROOT=$(CDPATH= cd -- "$(dirname "$0")/.." && pwd)
cd "$ROOT"

CMAKE=${CMAKE:-}
NINJA=${NINJA:-}
if [ -z "$CMAKE" ] && [ -x .venv/bin/cmake ]; then CMAKE=$(readlink -f .venv/bin/cmake); fi
if [ -z "$NINJA" ] && [ -x .venv/bin/ninja ]; then NINJA=$(readlink -f .venv/bin/ninja); fi
CMAKE=${CMAKE:-$(command -v cmake || true)}
NINJA=${NINJA:-$(command -v ninja || true)}
if [ -z "$CMAKE" ] || [ -z "$NINJA" ]; then
  echo "[ERROR] cmake and ninja are needed: run ./setup.sh once, or install them (pip install cmake ninja)" >&2
  exit 1
fi
# CMake runs the make program from the build directory: absolute paths only.
case "$CMAKE" in /*) ;; *) CMAKE=$(readlink -f "$CMAKE");; esac
case "$NINJA" in /*) ;; *) NINJA=$(readlink -f "$NINJA");; esac

ARCHS=${STRATA_CUDA_ARCHS:-}
if [ -z "$ARCHS" ]; then
  ARCHS=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d '. ')
fi
if ! printf '%s\n' "$ARCHS" | grep -Eq '^[0-9]+([;,][0-9]+)*$'; then
  echo "[ERROR] could not read a CUDA architecture from nvidia-smi; set STRATA_CUDA_ARCHS to numeric compute capabilities (for example 86 or 75,86)" >&2
  exit 1
fi
ARCHS=$(printf '%s' "$ARCHS" | tr ',' ';')

NVCC=${NVCC:-$(command -v nvcc || true)}
if [ -z "$NVCC" ]; then
  for c in /usr/local/cuda*/bin/nvcc /opt/cuda*/bin/nvcc; do
    [ -x "$c" ] && NVCC=$c
  done
fi
if [ -z "$NVCC" ] || [ ! -x "$NVCC" ]; then
  echo "[ERROR] nvcc was not found: install the CUDA Toolkit (./setup.sh installs it when it has to)" >&2
  exit 1
fi

BUILD_DIR=${STRATA_QWEN4_BUILD_DIR:-build-qwen4}
TESTS=${STRATA_QWEN4_BUILD_TESTS:-OFF}
OUT=${STRATA_QWEN4_OUT:-build-dev/strata-qwen4}
OLD_BIN=${STRATA_QWEN4_OLD_BIN:-build-dev/strata}
OLD_HASH_BEFORE=""
if [ -f "$OLD_BIN" ]; then
  OLD_HASH_BEFORE=$(sha256sum "$OLD_BIN" | awk '{print $1}')
fi

echo "==================================================="
echo "Building strata-qwen4 (q4_lite) with CUDA on Linux"
echo "  nvcc:  $NVCC"
echo "  archs: $ARCHS"
echo "  build: $BUILD_DIR"
echo "  tests: $TESTS"
echo "==================================================="

"$CMAKE" -B "$BUILD_DIR" -G Ninja \
  -DCMAKE_MAKE_PROGRAM="$NINJA" \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON \
  -DSTRATA_BUILD_POLY=OFF \
  -DSTRATA_BUILD_TESTS="$TESTS" \
  -DSTRATA_GEOMETRY=q4_lite \
  -DCMAKE_CUDA_ARCHITECTURES="$ARCHS" \
  -DCMAKE_CUDA_COMPILER="$NVCC" \
  -DSTRATA_Q6K_EXPERTS=ON \
  -DSTRATA_NATIVE_EXPERTS=ON \
  -DSTRATA_OWN_CPU_QUANT=ON

"$NINJA" -C "$BUILD_DIR" strata

mkdir -p "$(dirname "$OUT")"
cp "$BUILD_DIR/strata" "$OUT"
chmod +x "$OUT"

NEW_HASH=$(sha256sum "$BUILD_DIR/strata" | awk '{print $1}')
OUT_HASH=$(sha256sum "$OUT" | awk '{print $1}')
if [ "$NEW_HASH" != "$OUT_HASH" ]; then
  echo "[ERROR] $OUT does not match $BUILD_DIR/strata" >&2
  exit 1
fi
if [ -n "$OLD_HASH_BEFORE" ]; then
  OLD_HASH_AFTER=$(sha256sum "$OLD_BIN" | awk '{print $1}')
  if [ "$OLD_HASH_BEFORE" != "$OLD_HASH_AFTER" ]; then
    echo "[ERROR] $OLD_BIN changed during the Qwen4 build" >&2
    exit 1
  fi
fi
GEO=$("$OUT" --geometry)
VER=$("$OUT" --version)
if [ "$GEO" != "q4_lite" ]; then
  echo "[ERROR] $OUT --geometry = '$GEO', expected 'q4_lite'" >&2
  exit 1
fi
echo "[SUCCESS] $OUT"
printf '  sha256: %s\n' "$OUT_HASH"
printf '  geometry: %s\n' "$GEO"
printf '  version: %s\n' "$VER"
if [ -n "$OLD_HASH_BEFORE" ]; then
  printf '  old %s: %s (unchanged)\n' "$OLD_BIN" "$OLD_HASH_BEFORE"
fi

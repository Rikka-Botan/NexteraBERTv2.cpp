#!/usr/bin/env bash
# Quantize every NexteraBERT v2 model on the Hub in one go (Linux, e.g. a cloud machine).
#
#   export HF_TOKEN=...                      # write access, to upload the -gguf repos
#   bash scripts/quantize_all.sh             # build, convert, quantize, verify, upload
#
#   ONLY=JaEn-tiny bash scripts/quantize_all.sh        # repos whose name contains this
#   UPLOAD=0 VERIFY=0 bash scripts/quantize_all.sh     # local files only, no comparison
#   TYPES="Q8_0 Q4_K_M" WORKERS=8 bash scripts/quantize_all.sh
#
#   TYPES     file types besides F32      (default: F16 Q8_0 Q6_K Q5_K_M Q4_K_M)
#   WORKERS   repos processed at once     (default: 4; each holds one model on disk)
#   VERIFY    1 (default) runs every file in the C++ runtime, compares it with the
#             PyTorch fp32 model and puts the table on the card; a file fails its
#             repo below MIN_COSINE (0.97; encoders, embedders, regression) or
#             MIN_AGREEMENT (0.95; classifiers)
#   VERIFY_RUNTIME  cpp (default) or torch (the dequantized weights in PyTorch)
#   UPLOAD    1 (default) pushes <repo>-gguf; PUBLIC=1 creates them public
#   FORCE     1 redoes repos whose -gguf repo is already complete
#   DEVICE    device of the comparison    (default: cuda if available)
#   PYTHON    interpreter                 (default: python3; a venv is created in .venv)
#
# Interrupted runs can be started again: finished repos are skipped.
set -euo pipefail
cd "$(dirname "$0")/.."

ONLY="${ONLY:-}"
TYPES="${TYPES:-F16 Q8_0 Q6_K Q5_K_M Q4_K_M}"
WORKERS="${WORKERS:-4}"
VERIFY="${VERIFY:-1}"
VERIFY_LIMIT="${VERIFY_LIMIT:-500}"
MIN_COSINE="${MIN_COSINE:-0.97}"
MIN_AGREEMENT="${MIN_AGREEMENT:-0.95}"
UPLOAD="${UPLOAD:-1}"
PUBLIC="${PUBLIC:-0}"
FORCE="${FORCE:-0}"
DEVICE="${DEVICE:-}"
PYTHON="${PYTHON:-python3}"

if [ "$UPLOAD" = "1" ] && [ -z "${HF_TOKEN:-}" ] && [ ! -f "${HF_HOME:-$HOME/.cache/huggingface}/token" ]; then
    echo "ERROR: UPLOAD=1 needs HF_TOKEN (or 'hf auth login')" >&2
    exit 1
fi

# -- quantizer ------------------------------------------------------------------
# A build/ directory copied from another machine (or another path) cannot be reused:
# CMake refuses a cache made elsewhere, and its binaries are for that machine.
if [ -f build/CMakeCache.txt ] && ! grep -qxF "CMAKE_HOME_DIRECTORY:INTERNAL=$(pwd)" build/CMakeCache.txt; then
    echo "build/ was made in another directory or on another machine: rebuilding" >&2
    rm -rf build
fi
if [ ! -x build/bin/nexterabertv2-quantize ]; then
    command -v cmake >/dev/null || { echo "ERROR: cmake is not installed (apt install cmake build-essential git)" >&2; exit 1; }
    cmake -B build -DCMAKE_BUILD_TYPE=Release
    cmake --build build --config Release -j
fi

# -- python ---------------------------------------------------------------------
if [ ! -d .venv ]; then
    "$PYTHON" -m venv .venv
    .venv/bin/pip install -q --upgrade pip
    .venv/bin/pip install -q numpy safetensors "gguf>=0.10" huggingface_hub tokenizers
    if [ "$VERIFY" = "1" ]; then
        .venv/bin/pip install -q torch "transformers>=5.10" datasets scipy
    fi
fi

ARGS=(--types $TYPES --workers "$WORKERS" --verify_limit "$VERIFY_LIMIT" --verify_runtime "${VERIFY_RUNTIME:-cpp}" --min_cosine "$MIN_COSINE" --min_agreement "$MIN_AGREEMENT")
[ -n "$ONLY" ]       && ARGS+=(--only "$ONLY")
[ "$VERIFY" = "1" ]  && ARGS+=(--verify)
[ "$UPLOAD" = "1" ]  && ARGS+=(--upload)
[ "$PUBLIC" = "1" ]  && ARGS+=(--public)
[ "$FORCE" = "1" ]   && ARGS+=(--force)
[ -n "$DEVICE" ]     && ARGS+=(--device "$DEVICE")

exec .venv/bin/python python/quantize_all.py "${ARGS[@]}"

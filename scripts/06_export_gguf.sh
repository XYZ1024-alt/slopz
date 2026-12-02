#!/usr/bin/env bash
set -euo pipefail

MODEL_DIR="${1:-saves/slopz-0.6b-dpo}"
DIST_DIR="${2:-dist}"
LLAMA_CPP_DIR="${LLAMA_CPP_DIR:-./llama.cpp}"
mkdir -p "${DIST_DIR}"

# Auto-clone and build llama.cpp quantize + imatrix tools if not present
if [ ! -x "${LLAMA_CPP_DIR}/build/bin/llama-quantize" ] || [ ! -x "${LLAMA_CPP_DIR}/build/bin/llama-imatrix" ]; then
  echo "[06_export_gguf] Building llama.cpp tools (llama-quantize, llama-imatrix) ..."
  if [ ! -d "${LLAMA_CPP_DIR}" ]; then
    git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "${LLAMA_CPP_DIR}"
  fi
  if command -v nvcc >/dev/null 2>&1; then
    cmake -S "${LLAMA_CPP_DIR}" -B "${LLAMA_CPP_DIR}/build" -DGGML_CUDA=ON -DLLAMA_CURL=OFF
  else
    cmake -S "${LLAMA_CPP_DIR}" -B "${LLAMA_CPP_DIR}/build" -DLLAMA_CURL=OFF
  fi
  cmake --build "${LLAMA_CPP_DIR}/build" --config Release --target llama-quantize llama-imatrix -j "$(nproc 2>/dev/null || echo 4)"
fi

pip install -q gguf sentencepiece protobuf

# 1. Convert HuggingFace weights to FP16 GGUF
echo "[06_export_gguf] Step 1/3: Converting ${MODEL_DIR} -> FP16 GGUF ..."
python "${LLAMA_CPP_DIR}/convert_hf_to_gguf.py" "${MODEL_DIR}" \
  --outfile "${DIST_DIR}/slopz-0.6b-f16.gguf" \
  --outtype f16

# 2. Export desktop high-fidelity Q8_0 (~640MB)
echo "[06_export_gguf] Step 2/3: Quantizing Q8_0 ..."
"${LLAMA_CPP_DIR}/build/bin/llama-quantize" \
  "${DIST_DIR}/slopz-0.6b-f16.gguf" \
  "${DIST_DIR}/slopz-0.6b-q8_0.gguf" Q8_0

# 3. Compute imatrix & export ultra-lightweight Q4_K_M (~380MB)
echo "[06_export_gguf] Step 3/3: Computing imatrix and quantizing Q4_K_M ..."
IMATRIX_GPU_ARGS=()
if command -v nvidia-smi >/dev/null 2>&1; then
  IMATRIX_GPU_ARGS=(-ngl 99)
fi

"${LLAMA_CPP_DIR}/build/bin/llama-imatrix" \
  -m "${DIST_DIR}/slopz-0.6b-f16.gguf" \
  -f "data/imatrix_calib.txt" \
  -o "${DIST_DIR}/slopz.imatrix" \
  --chunks 64 \
  "${IMATRIX_GPU_ARGS[@]}"

"${LLAMA_CPP_DIR}/build/bin/llama-quantize" \
  --imatrix "${DIST_DIR}/slopz.imatrix" \
  "${DIST_DIR}/slopz-0.6b-f16.gguf" \
  "${DIST_DIR}/slopz-0.6b-q4_k_m.gguf" Q4_K_M

ls -lh "${DIST_DIR}"/*.gguf
echo "[06_export_gguf] Done!"

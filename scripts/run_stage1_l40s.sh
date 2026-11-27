#!/usr/bin/env bash
# =============================================================================
# Stage 1 Runner (L40S 48GB): Pre-flight Checks + Phase 1 Baselines & Spectra
#
# Runs independently of Stage 2/3/4:
#   1. Environment & CUDA/L40S sanity check
#   2. Unit + E2E test suite (pytest tests/ -v)
#   3. Phase 1 baseline reproduction + thin QR+SVD spectral extraction
#      (zeroshot, oracle, seqft, olora x 3 orders x 3 seeds = 36 runs)
#      using configs/phase1_baseline.yaml + configs/compute/l40s_48gb.yaml
#
# Usage (recommended inside tmux):
#   bash scripts/run_stage1_l40s.sh              # Full Stage 1 (resumable)
#   bash scripts/run_stage1_l40s.sh --smoke      # 1-order, 1-seed sanity check
#   bash scripts/run_stage1_l40s.sh --install    # Install deps first, then run
#   bash scripts/run_stage1_l40s.sh --help       # Show all options
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

# Defaults
DO_INSTALL=false
SKIP_TESTS=false
SMOKE_ONLY=false
INCLUDE_BOUNDS=true
BENCHMARK=""
DEVICE=""
OUTPUT_DIR=""

usage() {
    cat <<'EOF'
Usage: bash scripts/run_stage1_l40s.sh [OPTIONS]

Independent Stage 1 runner for NVIDIA L40S (48 GB VRAM).

Options:
  --smoke           Run only order=0, seed=42 (4 runs: zeroshot, oracle, seqft, olora)
                    as a fast sanity check before launching the full 36-run matrix.
  --install         Run `pip install -r requirements.txt` and `pip install -e . --no-deps`
                    in the active Python environment before starting.
  --skip-tests      Skip `pytest tests/ -v` pre-flight verification.
  --no-bounds       Run only seqft + olora (18 runs), omitting zeroshot & oracle bounds.
  --benchmark NAME  Override benchmark (default: standard_cl_4task; e.g. standard_cl_5task).
  --device DEV      Override compute.device (e.g. cuda:0, cuda:1).
  --output DIR      Override output root (default: experiments/phase1_diagnostic).
  -h, --help        Show this help message and exit.

Environment overrides:
  PYTHON_BIN        Python executable to use (defaults to active venv/conda python, or python3).
  CUDA_VISIBLE_DEVICES  Pin specific GPU(s), e.g. CUDA_VISIBLE_DEVICES=0.
  HF_HOME           HuggingFace cache directory (optional, if /tmp or home quota is small).
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --smoke)
            SMOKE_ONLY=true
            shift
            ;;
        --install)
            DO_INSTALL=true
            shift
            ;;
        --skip-tests)
            SKIP_TESTS=true
            shift
            ;;
        --no-bounds)
            INCLUDE_BOUNDS=false
            shift
            ;;
        --benchmark)
            BENCHMARK="${2:?Missing value for --benchmark}"
            shift 2
            ;;
        --device)
            DEVICE="${2:?Missing value for --device}"
            shift 2
            ;;
        --output)
            OUTPUT_DIR="${2:?Missing value for --output}"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "[ERROR] Unknown option: $1" >&2
            usage >&2
            exit 1
            ;;
    esac
done

# Select Python executable (prefer active virtualenv / conda env)
if [[ -z "${PYTHON_BIN:-}" ]]; then
    if [[ -n "${VIRTUAL_ENV:-}" || -n "${CONDA_PREFIX:-}" ]] && command -v python >/dev/null 2>&1; then
        PYTHON_BIN="python"
    elif command -v python3 >/dev/null 2>&1; then
        PYTHON_BIN="python3"
    elif command -v python >/dev/null 2>&1; then
        PYTHON_BIN="python"
    else
        echo "[ERROR] Neither python3 nor python was found on PATH." >&2
        exit 1
    fi
fi

# Prevent Python stdout buffering (live output in tmux + log) and tokenizer fork warnings
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"

mkdir -p logs
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="logs/stage1_l40s_${TIMESTAMP}.log"

# Mirror all stdout and stderr to the timestamped log file
exec > >(tee -a "${LOG_FILE}") 2>&1

echo "======================================================================"
echo " Stage 1: Baseline Reproduction + Spectral Extraction (L40S 48GB)"
echo "======================================================================"
echo "Started at   : $(date -Is)"
echo "Host         : $(hostname)"
echo "Project root : ${PROJECT_ROOT}"
echo "Python       : $(command -v "${PYTHON_BIN}") ($("${PYTHON_BIN}" --version 2>&1))"
echo "Log file     : ${PROJECT_ROOT}/${LOG_FILE}"
if [[ -z "${TMUX:-}" ]]; then
    echo "[WARN] Not running inside tmux. If SSH drops, this job could be interrupted."
    echo "       Recommended: tmux new -s stage1"
else
    echo "tmux session : ${TMUX}"
fi
echo "======================================================================"

# Optional dependency installation
if [[ "${DO_INSTALL}" == "true" ]]; then
    echo ""
    echo "[1/4] Installing dependencies..."
    "${PYTHON_BIN}" -m pip install -r requirements.txt
    "${PYTHON_BIN}" -m pip install -e . --no-deps
else
    echo ""
    echo "[1/4] Skipping pip install (pass --install if dependencies are not installed yet)."
fi

# Hardware & dependency pre-flight check
echo ""
echo "[2/4] Checking GPU and Python dependencies..."
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=index,name,memory.total,memory.free,driver_version --format=csv,noheader
else
    echo "[WARN] nvidia-smi not found on PATH."
fi

"${PYTHON_BIN}" - <<'PY'
import importlib
import sys

required = ["torch", "transformers", "peft", "datasets", "numpy", "scipy", "yaml", "pytest"]
missing = []
for pkg in required:
    try:
        importlib.import_module(pkg)
    except ImportError:
        missing.append(pkg)

if missing:
    print(f"[ERROR] Missing required Python packages: {missing}", file=sys.stderr)
    print("Run `pip install -r requirements.txt && pip install -e . --no-deps` or pass `--install`.", file=sys.stderr)
    sys.exit(1)

import datasets
import peft
import torch
import transformers

print(
    f"Versions     : torch={torch.__version__}, transformers={transformers.__version__}, "
    f"peft={peft.__version__}, datasets={datasets.__version__}"
)

if not torch.cuda.is_available():
    print("[ERROR] torch.cuda.is_available() is False. Aborting L40S Stage 1 run.", file=sys.stderr)
    sys.exit(1)

gpu_name = torch.cuda.get_device_name(0)
vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
bf16_ok = torch.cuda.is_bf16_supported()
print(f"CUDA GPU[0]  : {gpu_name} ({vram_gb:.1f} GB VRAM), bf16_supported={bf16_ok}")
PY

# Pre-flight unit & E2E tests
if [[ "${SKIP_TESTS}" == "false" ]]; then
    echo ""
    echo "[3/4] Running pre-flight test suite (pytest tests/ -v)..."
    "${PYTHON_BIN}" -m pytest tests/ -v
else
    echo ""
    echo "[3/4] Skipping pytest (--skip-tests)."
fi

# Build Phase 1 command
CMD=(
    "${PYTHON_BIN}" "scripts/run_phase1.py"
    "--config" "configs/phase1_baseline.yaml"
    "--compute" "configs/compute/l40s_48gb.yaml"
    "--skip-existing"
)

if [[ "${INCLUDE_BOUNDS}" == "true" ]]; then
    CMD+=("--include-bounds")
fi

if [[ "${SMOKE_ONLY}" == "true" ]]; then
    CMD+=("--order" "0" "--seed" "42")
fi

if [[ -n "${BENCHMARK}" ]]; then
    CMD+=("--benchmark" "${BENCHMARK}")
fi

if [[ -n "${DEVICE}" ]]; then
    CMD+=("--device" "${DEVICE}")
fi

if [[ -n "${OUTPUT_DIR}" ]]; then
    CMD+=("--output" "${OUTPUT_DIR}")
fi

echo ""
echo "[4/4] Launching Phase 1..."
echo "Command: ${CMD[*]}"
echo "----------------------------------------------------------------------"
"${CMD[@]}"

FINAL_OUT="${OUTPUT_DIR:-experiments/phase1_diagnostic}"
echo ""
echo "======================================================================"
echo " Stage 1 Complete!"
echo " Finished at : $(date -Is)"
echo " Outputs     : ${PROJECT_ROOT}/${FINAL_OUT}"
echo " Summary JSON: ${PROJECT_ROOT}/${FINAL_OUT}/all_results.json"
echo " Full log    : ${PROJECT_ROOT}/${LOG_FILE}"
echo "======================================================================"

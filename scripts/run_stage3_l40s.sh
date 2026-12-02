#!/usr/bin/env bash
# =============================================================================
# Stage 3 Runner (L40S 48GB): Phase 3 Main Factorial Spectral Balancing
#
# Runs independently of Stage 1/2/4 (uses --skip-none by default because
# the 18 baseline 'none' runs are already completed in Phase 1):
#   1. Environment & CUDA/L40S sanity check
#   2. Pre-flight test suite (pytest tests/ -v, skippable via --skip-tests)
#   3. Phase 3 main factorial:
#        {seqft, olora} x {spectral_reg, post_equalize} x 3 orders x 3 seeds = 36 runs
#      using configs/phase3_intervention.yaml + configs/compute/l40s_48gb.yaml
#   4. Lightweight summary archive (phase3_light_results.tar.gz, < 1 MB)
#
# Usage (recommended inside tmux):
#   bash scripts/run_stage3_l40s.sh              # Full 36-run main factorial (resumable)
#   bash scripts/run_stage3_l40s.sh --smoke      # 4 runs (order=0, seed=42) sanity check
#   bash scripts/run_stage3_l40s.sh --help       # Show all options
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

# Defaults
DO_INSTALL=false
SKIP_TESTS=false
SMOKE_ONLY=false
SKIP_NONE=true
MAKE_BUNDLE=true
METHOD=""
BALANCE_MODE=""
ORDER=""
SEED=""
DEVICE=""
OUTPUT_DIR=""

usage() {
    cat <<'EOF'
Usage: bash scripts/run_stage3_l40s.sh [OPTIONS]

Independent Stage 3 (Main Factorial) runner for NVIDIA L40S (48 GB VRAM).

Options:
  --smoke              Run only order=0, seed=42 (4 runs: {seqft, olora} x
                       {spectral_reg, post_equalize} when --skip-none is active).
  --include-none       Also run the 18 'none' baseline cells inside Phase 3
                       (54 runs total instead of 36).
  --method NAME        Run only one base method: seqft | olora (useful for
                       splitting across 2 GPUs with CUDA_VISIBLE_DEVICES=0/1).
  --balance-mode MODE  Run only one mode: spectral_reg | post_equalize | none.
  --order N            Run only a single task order index (0 | 1 | 2).
  --seed S             Run only a single seed (e.g. 42).
  --install            Run `pip install -r requirements.txt` and `pip install -e . --no-deps`
                       before starting.
  --skip-tests         Skip `pytest tests/ -v` pre-flight verification.
  --no-bundle          Skip creating phase3_light_results.tar.gz at the end.
  --device DEV         Override compute.device (e.g. cuda:0, cuda:1).
  --output DIR         Override output root (default: experiments/phase3_intervention).
  -h, --help           Show this help message and exit.

Environment overrides:
  PYTHON_BIN            Python executable (defaults to active venv/conda python, or python3).
  CUDA_VISIBLE_DEVICES  Pin specific GPU(s), e.g. CUDA_VISIBLE_DEVICES=0.
  HF_HOME               HuggingFace cache directory (optional).
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --smoke)
            SMOKE_ONLY=true
            shift
            ;;
        --include-none)
            SKIP_NONE=false
            shift
            ;;
        --method)
            METHOD="${2:?Missing value for --method}"
            shift 2
            ;;
        --balance-mode)
            BALANCE_MODE="${2:?Missing value for --balance-mode}"
            shift 2
            ;;
        --order)
            ORDER="${2:?Missing value for --order}"
            shift 2
            ;;
        --seed)
            SEED="${2:?Missing value for --seed}"
            shift 2
            ;;
        --install)
            DO_INSTALL=true
            shift
            ;;
        --skip-tests)
            SKIP_TESTS=true
            shift
            ;;
        --no-bundle)
            MAKE_BUNDLE=false
            shift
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

# Unbuffered live output in tmux + log, deterministic cublas workspace
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"

mkdir -p logs
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="logs/stage3_l40s${METHOD:+_${METHOD}}_${TIMESTAMP}.log"

# Mirror all stdout and stderr to the timestamped log file
exec > >(tee -a "${LOG_FILE}") 2>&1

echo "======================================================================"
echo " Stage 3: Phase 3 Main Factorial Spectral Balancing (L40S 48GB)"
echo "======================================================================"
echo "Started at   : $(date -Is)"
echo "Host         : $(hostname)"
echo "Project root : ${PROJECT_ROOT}"
echo "Python       : $(command -v "${PYTHON_BIN}") ($("${PYTHON_BIN}" --version 2>&1))"
echo "Skip 'none'  : ${SKIP_NONE}"
echo "Log file     : ${PROJECT_ROOT}/${LOG_FILE}"
if [[ -z "${TMUX:-}" ]]; then
    echo "[WARN] Not running inside tmux. If SSH drops, this job could be interrupted."
    echo "       Recommended: tmux new -s stage3"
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
    echo "[1/4] Skipping pip install (pass --install if needed)."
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
    print("[ERROR] torch.cuda.is_available() is False. Aborting L40S Stage 3 run.", file=sys.stderr)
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

# Build Phase 3 main factorial command
CMD=(
    "${PYTHON_BIN}" "scripts/run_phase3_intervention.py"
    "--config" "configs/phase3_intervention.yaml"
    "--compute" "configs/compute/l40s_48gb.yaml"
    "--skip-existing"
)

if [[ "${SKIP_NONE}" == "true" && -z "${BALANCE_MODE}" ]]; then
    CMD+=("--skip-none")
fi

if [[ -n "${METHOD}" ]]; then
    CMD+=("--method" "${METHOD}")
fi

if [[ -n "${BALANCE_MODE}" ]]; then
    CMD+=("--balance-mode" "${BALANCE_MODE}")
fi

if [[ "${SMOKE_ONLY}" == "true" ]]; then
    CMD+=("--order" "${ORDER:-0}" "--seed" "${SEED:-42}")
else
    if [[ -n "${ORDER}" ]]; then
        CMD+=("--order" "${ORDER}")
    fi
    if [[ -n "${SEED}" ]]; then
        CMD+=("--seed" "${SEED}")
    fi
fi

if [[ -n "${DEVICE}" ]]; then
    CMD+=("--device" "${DEVICE}")
fi

if [[ -n "${OUTPUT_DIR}" ]]; then
    CMD+=("--output" "${OUTPUT_DIR}")
fi

echo ""
echo "[4/4] Launching Phase 3 Main Factorial..."
echo "Command: ${CMD[*]}"
echo "----------------------------------------------------------------------"
"${CMD[@]}"

FINAL_OUT="${OUTPUT_DIR:-experiments/phase3_intervention}"
echo ""
echo "======================================================================"
echo " Stage 3 Complete!"
echo " Finished at : $(date -Is)"
echo " Outputs     : ${PROJECT_ROOT}/${FINAL_OUT}"
echo " Summary JSON: ${PROJECT_ROOT}/${FINAL_OUT}/phase3_all_results.json"
echo " Full log    : ${PROJECT_ROOT}/${LOG_FILE}"

# Create lightweight tarball (< 1 MB) excluding heavy spectral_data/*.pt tensors
if [[ "${MAKE_BUNDLE}" == "true" ]]; then
    BUNDLE_PATH="phase3_light_results${METHOD:+_${METHOD}}.tar.gz"
    "${PYTHON_BIN}" - "${FINAL_OUT}" "${LOG_FILE}" "${BUNDLE_PATH}" <<'PY'
import pathlib
import sys
import tarfile

out_root = pathlib.Path(sys.argv[1])
log_file = pathlib.Path(sys.argv[2])
bundle_path = pathlib.Path(sys.argv[3])

patterns = [
    "phase3_all_results.json",
    "phase3*.log",
    "*/final_results.json",
    "*/cka_drift.json",
    "*/resolved_config.yaml",
    "*/env.json",
    "*/results/metrics_after_task_*.json",
]

files: list[pathlib.Path] = []
for pat in patterns:
    files.extend(sorted(out_root.glob(pat)))
if log_file.exists():
    files.append(log_file)

seen = set()
with tarfile.open(bundle_path, "w:gz") as tar:
    for f in files:
        if f.is_file() and f not in seen:
            seen.add(f)
            tar.add(f)

size_kb = bundle_path.stat().st_size / 1024.0
print(f" Light bundle: {bundle_path} ({len(seen)} files, {size_kb:.1f} KB)")
PY
fi
echo "======================================================================"

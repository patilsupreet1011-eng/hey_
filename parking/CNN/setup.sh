#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${PROJECT_ROOT}/venv"
PYTHON_BIN="${PYTHON_BIN:-python3.12}"
DATA_PATH="${PARKING_DATA:-}"

usage() {
  echo "Usage: bash setup.sh /path/to/dataset"
  echo "       bash setup.sh --data /path/to/dataset"
  echo "       PARKING_DATA=/path/to/dataset bash setup.sh"
}

detect_mac_tensorflow_stack() {
  local system_name
  local python_machine

  system_name="$(uname -s)"
  python_machine="$("${PYTHON_BIN}" - <<'PY'
import platform
print(platform.machine())
PY
)"

  if [[ "${system_name}" != "Darwin" ]]; then
    echo "This setup is intended for macOS; detected ${system_name}."
    exit 1
  fi

  case "${python_machine}" in
    arm64|aarch64)
      echo "Detected Apple Silicon Python (${python_machine}); installing tensorflow-macos + tensorflow-metal via requirements.txt."
      ;;
    x86_64)
      echo "Detected Intel Python (${python_machine}); installing standard tensorflow via requirements.txt."
      ;;
    *)
      echo "Unsupported macOS Python architecture: ${python_machine}"
      exit 1
      ;;
  esac
}

while [[ $# -gt 0 ]]; do
  case "${1}" in
    --data)
      if [[ $# -lt 2 ]]; then
        usage
        exit 1
      fi
      DATA_PATH="${2}"
      shift 2
      ;;
    *)
      DATA_PATH="${1}"
      shift
      ;;
  esac
done

if [[ -z "${DATA_PATH}" ]]; then
  usage
  exit 1
fi

if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
  echo "${PYTHON_BIN} was not found. Install Python 3.12 first or set PYTHON_BIN."
  exit 1
fi

cd "${PROJECT_ROOT}"
detect_mac_tensorflow_stack

"${PYTHON_BIN}" -m venv "${VENV_DIR}"
source "${VENV_DIR}/bin/activate"

python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt

python - <<'PY'
import tensorflow as tf
print(f"TensorFlow import OK: {tf.__version__}")
print(f"Physical GPUs: {tf.config.list_physical_devices('GPU')}")
PY

python src/prepare_data.py --data "${DATA_PATH}"
python src/train.py
python src/evaluate.py

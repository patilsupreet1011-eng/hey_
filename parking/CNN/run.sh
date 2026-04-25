#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${PROJECT_ROOT}/venv"
PYTHON_BIN="${PYTHON_BIN:-python3.12}"
STEP="${1:-}"

usage() {
  cat <<'USAGE'
Usage:
  bash run.sh setup /path/to/dataset
  bash run.sh setup --data /path/to/dataset
  bash run.sh prepare /path/to/dataset
  bash run.sh prepare --data /path/to/dataset
  PARKING_DATA=/path/to/dataset bash run.sh prepare
  bash run.sh train
  bash run.sh train --data /path/to/dataset
  bash run.sh evaluate
  bash run.sh predict /path/to/image.jpg

Steps: setup, prepare, train, evaluate, predict
USAGE
}

detect_mac_tensorflow_stack() {
  local system_name
  local python_machine

  system_name="$(uname -s)"
  python_machine="$(python - <<'PY'
import platform
print(platform.machine())
PY
)"

  if [[ "${system_name}" != "Darwin" ]]; then
    echo "This runner is intended for macOS; detected ${system_name}."
    exit 1
  fi

  case "${python_machine}" in
    arm64|aarch64)
      echo "Apple Silicon Python detected (${python_machine})."
      ;;
    x86_64)
      echo "Intel Python detected (${python_machine})."
      ;;
    *)
      echo "Unsupported macOS Python architecture: ${python_machine}"
      exit 1
      ;;
  esac
}

activate_venv() {
  if [[ ! -d "${VENV_DIR}" ]]; then
    echo "Virtual environment not found at ${VENV_DIR}."
    echo "Run: bash run.sh setup /path/to/dataset"
    exit 1
  fi

  source "${VENV_DIR}/bin/activate"
  detect_mac_tensorflow_stack
}

require_data_path() {
  local data_path="${1:-${PARKING_DATA:-}}"
  if [[ -z "${data_path}" ]]; then
    echo "Dataset path missing. Pass it as an argument or set PARKING_DATA."
    exit 1
  fi
  echo "${data_path}"
}

if [[ -z "${STEP}" ]]; then
  usage
  exit 1
fi

shift || true
cd "${PROJECT_ROOT}"

case "${STEP}" in
  setup)
    bash "${PROJECT_ROOT}/setup.sh" "$@"
    ;;
  prepare)
    activate_venv
    if [[ "${1:-}" == "--data" ]]; then
      python src/prepare_data.py "$@"
    else
      DATA_PATH="$(require_data_path "${1:-}")"
      python src/prepare_data.py --data "${DATA_PATH}"
    fi
    ;;
  train)
    activate_venv
    python src/train.py "$@"
    ;;
  evaluate)
    activate_venv
    python src/evaluate.py "$@"
    ;;
  predict)
    activate_venv
    if [[ $# -eq 0 ]]; then
      echo "Image path missing."
      usage
      exit 1
    fi
    if [[ "${1}" == --* ]]; then
      python src/predict.py "$@"
    else
      IMAGE_PATH="${1}"
      shift
      python src/predict.py --image "${IMAGE_PATH}" "$@"
    fi
    ;;
  *)
    echo "Unknown step: ${STEP}"
    usage
    exit 1
    ;;
esac

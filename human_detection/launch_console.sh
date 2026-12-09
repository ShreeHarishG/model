#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_ROOT"

SETUP_ONLY=0
FORCE_SETUP=0
for arg in "$@"; do
  case "$arg" in
    --setup-only) SETUP_ONLY=1 ;;
    --force-setup) FORCE_SETUP=1 ;;
  esac
done

PYTHON_EXE=""
if [ -x "$PROJECT_ROOT/.venv/bin/python" ]; then
  PYTHON_EXE="$PROJECT_ROOT/.venv/bin/python"
elif [ -x "$PROJECT_ROOT/venv/bin/python" ]; then
  PYTHON_EXE="$PROJECT_ROOT/venv/bin/python"
else
  SYS_PY="$(command -v python3 || command -v python || true)"
  if [ -z "$SYS_PY" ]; then
    echo "Error: python3 not found on PATH. Install Python 3.10+ and Node.js 18+ first." >&2
    exit 1
  fi
  echo "[setup] Creating virtual environment at $PROJECT_ROOT/.venv ..."
  "$SYS_PY" -m venv "$PROJECT_ROOT/.venv"
  PYTHON_EXE="$PROJECT_ROOT/.venv/bin/python"
  FORCE_SETUP=1
fi

if [ "$FORCE_SETUP" -eq 1 ] || [ ! -f "$PROJECT_ROOT/.venv/.hum01_ready" ]; then
  echo "[setup] Installing Python dependencies into $PYTHON_EXE ..."
  "$PYTHON_EXE" -m pip install --upgrade pip
  if command -v nvidia-smi >/dev/null 2>&1; then
    echo "[setup] NVIDIA GPU detected — installing CUDA-enabled PyTorch (cu124)..."
    "$PYTHON_EXE" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124 || true
  fi
  "$PYTHON_EXE" -m pip install -r "$PROJECT_ROOT/requirements.txt"
  touch "$PROJECT_ROOT/.venv/.hum01_ready"
fi

if ! command -v npm >/dev/null 2>&1; then
  echo "Error: npm not found on PATH. Install Node.js 18+ first." >&2
  exit 1
fi

cd "$PROJECT_ROOT/desktop"
if [ "$FORCE_SETUP" -eq 1 ] || [ ! -d "$PROJECT_ROOT/desktop/node_modules/electron" ]; then
  echo "[setup] Installing Electron desktop dependencies..."
  npm install
fi

if [ "$SETUP_ONLY" -eq 1 ]; then
  echo "[setup] Environment ready."
  exit 0
fi

export HUM01_PYTHON="$PYTHON_EXE"
npm start

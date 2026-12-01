#!/usr/bin/env bash
# Run MuJoCo inference viewer on a given .onnx policy using the existing .venv.
# Usage:
#   ./scripts/infer.sh path/to/policy.onnx [--standing] [--model_path ...] [--reference_data ...]
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="$REPO_ROOT/.venv/bin/python"
SCRIPT="playground/my_duck_mini/mujoco_infer.py"

usage() {
  echo "Usage: $0 <path/to/model.onnx> [extra mujoco_infer.py args...]"
  echo ""
  echo "Examples:"
  echo "  $0 ONNX.onnx"
  echo "  $0 checkpoints/2026_11_23_174751_100000000_final.onnx"
  echo "  $0 checkpoints/my_policy.onnx --standing"
  echo ""
  echo "Recent .onnx files in checkpoints/:"
  ls -t "$REPO_ROOT"/checkpoints/*.onnx 2>/dev/null | head -n 5 | sed "s|$REPO_ROOT/||; s|^|  |" || echo "  (none found)"
}

if [ $# -lt 1 ] || [ "$1" = "-h" ] || [ "$1" = "--help" ]; then
  usage
  exit 0
fi

# Resolve the ONNX path relative to the caller's working directory before cd'ing to REPO_ROOT
ONNX_ARG="$1"
shift

if [ -f "$ONNX_ARG" ]; then
  ONNX_PATH="$(realpath "$ONNX_ARG")"
elif [ -f "$REPO_ROOT/$ONNX_ARG" ]; then
  ONNX_PATH="$(realpath "$REPO_ROOT/$ONNX_ARG")"
else
  echo "Error: ONNX file not found: $ONNX_ARG" >&2
  exit 1
fi

cd "$REPO_ROOT"
export UV_NO_SYNC=1
export PYTHONUNBUFFERED=1

echo "Running MuJoCo inference with: $ONNX_PATH"
exec "$PY" "$SCRIPT" -o "$ONNX_PATH" "$@"

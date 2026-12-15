#!/usr/bin/env bash
# (team12) 기준 SmolVLA + 손끝 잔차 RL (train / check / record). 사용법은 vla_lab/scripts/residual_rl.py 머리말.
set -euo pipefail
RBY_PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$RBY_PROJECT_DIR/vla_lab/scripts${PYTHONPATH:+:$PYTHONPATH}"
exec "$RBY_PROJECT_DIR/run_python.sh" "$RBY_PROJECT_DIR/vla_lab/scripts/residual_rl.py" "$@"

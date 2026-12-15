#!/usr/bin/env bash
# (team12) collect_oracle.sh 와 같되 물체 파지에 확인 구간·재파지를 끼워 넣은 수집기를 부른다. 원본은 고치지 않는다.
#   ./vla_lab/collect_oracle_grasp.sh --check [--regrasp] --task T3 --num-demos 50 --seed-start 0 --output <폴더>
set -euo pipefail
RBY_PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$RBY_PROJECT_DIR/vla_lab/scripts${PYTHONPATH:+:$PYTHONPATH}"
exec "$RBY_PROJECT_DIR/run_python.sh" "$RBY_PROJECT_DIR/vla_lab/scripts/collect_oracle_grasp.py" "$@"

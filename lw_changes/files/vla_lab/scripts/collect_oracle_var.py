"""collect_oracle.py 를 그대로 돌리되 오라클 계획의 값 하나만 바꾼다 (team12, 원본 파일은 고치지 않는다).

  ./run_python.sh vla_lab/scripts/collect_oracle_var.py --t4-pull 0.18 --task T4 --num-demos 50 --seed-start 0 --output <폴더>

--t4-pull <m> : T4 서랍을 당기는 거리 (원본 0.14). 나머지 인자는 collect_oracle.py 에 그대로 넘어간다.
바꾼 값은 <output>_raw/variant.json 에 남는다. 인자를 주지 않으면 원본과 같은 시범이 나온다.
"""
import argparse
import importlib.abc
import importlib.util
import json
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
vp = argparse.ArgumentParser(add_help=False)
vp.add_argument("--t4-pull", type=float)
V, REST = vp.parse_known_args()


def apply(oracle):
    if V.t4_pull is not None:
        def plan_T4(o):
            yield from oracle.pull_drawer(o, "left", "Drawer001", pull=V.t4_pull)
            yield from o.home("left")
        oracle.PLANS["T4"] = plan_T4
    print(f"ORACLE_VARIANT {json.dumps(vars(V))}", flush=True)


class _PatchOracle(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """`import oracle` 이 끝난 직후 PLANS 를 바꾼다 (oracle 은 Isaac Sim 이 뜬 뒤에만 import 할 수 있다)."""

    def find_spec(self, name, path, target=None):
        if name != "oracle":
            return None
        spec = importlib.util.spec_from_file_location("oracle", HERE / "oracle.py")
        self._orig = spec.loader
        spec.loader = self
        return spec

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        self._orig.exec_module(module)
        apply(module)


out = None
for i, x in enumerate(REST):
    if x == "--output" and i + 1 < len(REST):
        out = Path(REST[i + 1]).expanduser().resolve()
if out is not None and any(v is not None for v in vars(V).values()):
    raw = out.with_name(out.name + "_raw")
    raw.mkdir(parents=True, exist_ok=True)
    (raw / "variant.json").write_text(json.dumps(vars(V), indent=1))
sys.meta_path.insert(0, _PatchOracle())
sys.argv = [str(HERE / "collect_oracle.py")] + REST
runpy.run_path(str(HERE / "collect_oracle.py"), run_name="__main__")

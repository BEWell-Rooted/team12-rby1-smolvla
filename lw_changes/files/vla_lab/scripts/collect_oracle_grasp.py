"""collect_oracle.py 를 그대로 돌리되 물체 파지에 "확인 구간" 과 "재파지" 를 끼워 넣는다 (team12, 원본 파일은 고치지 않는다).

  ./vla_lab/collect_oracle_grasp.sh --check [--regrasp] --task T3 --num-demos 50 --seed-start 0 --output <폴더>

--check    : 물체를 닫은 뒤 3cm 만 들고 0.6초 멈춘 다음 원래 계획대로 들어 올린다 (조건 N, G).
--regrasp  : seed % 5 ∈ {0, 2} 인 시도에서 첫 파지를 잡는 점에서 비켜 닫아 빈손을 만들고 → 확인 구간 → 그리퍼를 열고
             → 잡는 점(물체가 밀렸으면 밀린 만큼) 위로 옮겨 → 원래 계획대로 다시 잡는다 (조건 G). --check 와 같이 쓴다.
--miss-top a,b : 위에서 집는 파지(캔·케첩)의 비키는 거리 범위 m. 손가락 닫힘 축에 수직인 수평 방향, 쪽은 seed 로 정함.
--miss-rim a,b : 그릇 가장자리 파지의 비키는 거리 범위 m. 그릇 바깥쪽 (그릇 중심 → 잡는 점 방향).
빈손 확인: 비켜 닫은 뒤 손가락 열림값(측정값)이 --miss-open-max 를 넘으면 (= 무언가를 잡음) 그 시도는 계획을 멈춰
실패로 끝낸다 (단계 이름 "miss_grabbed"). 저장되지 않으므로 재파지 시범에는 항상 빈손 닫힘이 들어 있다.
적용 범위: T1·T2·T3·T7·T8·T9·T10 의 물체 파지 (단계 이름이 "pregrasp"/"grasp" 이고 "drawer:" 로 시작하지 않음).
설정은 <output>_raw/variant.json 에, 시도별로 한 일은 oracle 의 move 기록(단계 이름)에 남는다.
"""
import argparse
import importlib.abc
import importlib.util
import json
import runpy
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
vp = argparse.ArgumentParser(add_help=False)
vp.add_argument("--check", action="store_true")
vp.add_argument("--regrasp", action="store_true")
vp.add_argument("--miss-top", default="0.03,0.06")
vp.add_argument("--miss-rim", default="0.05,0.07")
vp.add_argument("--miss-open-max", type=float, default=0.05)
vp.add_argument("--miss-up-tasks", default="", help="이 task 들은 수평 대신 잡는 점 위 --miss-up m 에서 닫는다 (예: T9)")
vp.add_argument("--miss-up", type=float, default=0.05)
vp.add_argument("--check-up", type=float, default=0.03)
vp.add_argument("--check-hold", type=float, default=0.6)
V, REST = vp.parse_known_args()
if V.regrasp and not V.check:
    sys.exit("--regrasp 는 --check 와 같이 쓴다 (조건 G = 확인 구간 + 재파지)")
MISS_TOP = tuple(float(x) for x in V.miss_top.split(","))
MISS_RIM = tuple(float(x) for x in V.miss_rim.split(","))

GRASP_TASKS = {"T1", "T2", "T3", "T7", "T8", "T9", "T10"}
# 단계 접두어 → 물체, 파지 방식 (top: 위에서 집기, rim: 그릇 가장자리)
OBJ = {"T1": {"": ("bowl", "rim")}, "T2": {"": ("bowl", "rim")}, "T3": {"": ("ketchup", "top")},
       "T7": {"bowl:": ("bowl", "rim")}, "T8": {"": ("middle_bowl", "rim")}, "T9": {"bowl:": ("bowl", "rim")},
       "T10": {"alphabet_soup:": ("alphabet_soup", "top"), "tomato_sauce:": ("tomato_sauce", "top")}}
UP = np.array([0.0, 0.0, 1.0])
FINGER_OPEN_M = 0.045


RAWLOG = None   # <output>_raw/grasp_variant.jsonl (아래에서 정함)


def log_event(row):
    if RAWLOG is not None:
        with RAWLOG.open("a") as f:
            f.write(json.dumps(row) + "\n")


def split_stage(stage):
    i = stage.rfind(":")
    return (stage[:i + 1], stage[i + 1:]) if i >= 0 else ("", stage)


def apply(oracle):
    Oracle = oracle.Oracle
    orig_move, orig_grip, orig_step = Oracle.move, Oracle.grip, Oracle.step
    orig_init = Oracle.__init__

    def init(self, env):
        orig_init(self, env)
        seed = int(env.seed)
        self.g_obj = OBJ.get(self.task, {})
        self.g_miss_on = None
        if V.regrasp and self.task in GRASP_TASKS and seed % 5 in (0, 2):
            prefixes = list(self.g_obj)
            self.g_miss_on = prefixes[seed % 2] if len(prefixes) > 1 else prefixes[0]   # T10: 짝수 수프, 홀수 토마토소스
        self.g_rng = np.random.default_rng(seed + 12345)
        self.g_abort = False
        self.notes["grasp_variant"] = {"check": V.check, "miss_on": self.g_miss_on, "misses": []}
        self.g_seed = seed
        log_event({"seed": seed, "event": "start", "miss_on": self.g_miss_on})

    def opening(self, side):
        q = np.asarray(self.env.robot.get_joint_positions())
        a, b = self.env.fingers[side]
        return float(np.clip(((q[b] - q[a]) / 2) / FINGER_OPEN_M, 0.0, 1.0))

    def check(self, side, prefix):
        p, R = self.desired[side]
        yield from orig_move(self, side, p + V.check_up * UP, R, speed=0.05, settle=0.3, stage=prefix + "check_lift")
        self.stage = prefix + "check_hold"
        for _ in range(int(V.check_hold * oracle.FPS)):
            yield

    def is_object(self, prefix):
        return self.task in GRASP_TASKS and prefix in self.g_obj

    def move(self, side, p, R=None, speed=0.12, wspeed=0.9, tol=0.012, settle=1.0, stage=None):
        prefix, name = split_stage(stage or "")
        if name == "pregrasp" and is_object(self, prefix) and self.g_miss_on == prefix:
            self.g_miss_on = None
            obj, kind = self.g_obj[prefix]
            R = self.desired[side][1] if R is None else R
            g = np.asarray(p, dtype=float)
            c0 = np.asarray(self.env.object_center(obj)[:3], dtype=float)
            if self.task in V.miss_up_tasks.split(","):   # 잡는 점 바로 위에서 닫음
                u = UP.copy()
                d = V.miss_up
            elif kind == "rim":   # 그릇 바깥쪽 = 그릇 중심 → 잡는 점 (수평)
                u = np.r_[g[:2] - c0[:2], 0.0]
                d = self.g_rng.uniform(*MISS_RIM)
            else:               # 손가락 닫힘 축(TCP x)에 수직인 수평 방향, 쪽은 seed 로
                x = R[:, 0]
                u = np.array([-x[1], x[0], 0.0]) * (1 if self.g_rng.random() < 0.5 else -1)
                d = self.g_rng.uniform(*MISS_TOP)
            u = u / max(np.linalg.norm(u), 1e-9)
            d = float(d)
            gm = g + d * u
            yield from orig_move(self, side, gm, R, speed=speed, wspeed=wspeed, tol=tol, settle=settle, stage=prefix + "miss_pregrasp")
            yield from orig_grip(self, side, True, 1.2, stage=prefix + "miss_grasp")
            c_closed = np.asarray(self.env.object_center(obj), dtype=float)
            yield from check(self, side, prefix + "miss_")
            op = opening(self, side)
            self.notes["grasp_variant"]["misses"].append({"obj": obj, "d": round(float(d), 4), "dir": np.round(u, 3).tolist(),
                                                          "open_after_close": round(op, 3)})
            log_event({"seed": self.g_seed, "event": "miss_close", **self.notes["grasp_variant"]["misses"][-1]})
            if op > V.miss_open_max:      # 빈손이 아니다 → 이 시도는 재파지 시범이 될 수 없다
                self.g_abort = True
                self.stage = prefix + "miss_grabbed"
                while True:
                    yield
            yield from orig_grip(self, side, False, 0.8, stage=prefix + "miss_release")
            c1 = np.asarray(self.env.object_center(obj)[:3], dtype=float)
            shift = np.r_[c1[:2] - c0[:2], 0.0]
            self.notes["grasp_variant"]["misses"][-1]["obj_shift"] = round(float(np.linalg.norm(shift)), 4)
            log_event({"seed": self.g_seed, "event": "miss_release", "obj_shift": round(float(np.linalg.norm(shift)), 4),
                       "c0": np.round(c0, 4).tolist(), "c_closed": np.round(c_closed, 4).tolist(),
                       "c1": np.round(np.asarray(self.env.object_center(obj), dtype=float), 4).tolist(),
                       "g": np.round(g, 4).tolist(), "tcp": np.round(self.tcp(side)[0], 4).tolist()})
            p_now = self.desired[side][0]
            yield from orig_move(self, side, np.r_[p_now[:2], max(p_now[2], g[2] + 0.06)], R, speed=0.08, settle=0.2, stage=prefix + "regrasp_up")
            yield from orig_move(self, side, g + shift + 0.06 * UP, R, speed=0.08, settle=0.3, stage=prefix + "regrasp_approach")
            p = g + shift
        yield from orig_move(self, side, p, R, speed=speed, wspeed=wspeed, tol=tol, settle=settle, stage=stage)

    def grip(self, side, close, secs=1.0, stage=None):
        yield from orig_grip(self, side, close, secs, stage=stage)
        prefix, name = split_stage(stage or "")
        if V.check and close and name == "grasp" and is_object(self, prefix):
            yield from check(self, side, prefix)
            log_event({"seed": self.g_seed, "event": "check", "obj": self.g_obj[prefix][0], "open": round(opening(self, side), 3),
                       "c": np.round(np.asarray(self.env.object_center(self.g_obj[prefix][0]), dtype=float), 4).tolist(),
                       "tcp": np.round(self.tcp(side)[0], 4).tolist()})

    def step(self):
        if self.g_abort:
            self.done = True
        return orig_step(self)

    Oracle.__init__, Oracle.move, Oracle.grip, Oracle.step = init, move, grip, step
    print(f"ORACLE_VARIANT {json.dumps(vars(V))}", flush=True)


class _PatchOracle(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """`import oracle` 이 끝난 직후 Oracle 을 감싼다 (oracle 은 Isaac Sim 이 뜬 뒤에만 import 할 수 있다)."""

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
if out is not None and (V.check or V.regrasp):
    raw = out.with_name(out.name + "_raw")
    raw.mkdir(parents=True, exist_ok=True)
    (raw / "variant.json").write_text(json.dumps(vars(V), indent=1))
    RAWLOG = raw / "grasp_variant.jsonl"
sys.meta_path.insert(0, _PatchOracle())
sys.argv = [str(HERE / "collect_oracle.py")] + REST
runpy.run_path(str(HERE / "collect_oracle.py"), run_name="__main__")

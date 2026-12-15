"""(team12) 기준 SmolVLA 정책 + 손끝 잔차 정책 (SAC). 평가 스크립트·sim_env·오라클은 고치지 않는다.

  ./vla_lab/residual_rl.sh train  --task T3 --policy-path <ckpt> --out <폴더> [--steps 60000]
  ./vla_lab/residual_rl.sh check  --task T3 --policy-path <ckpt> --out <폴더> --seeds 5000:5050 [--actor <pt> | --base-only]
  ./vla_lab/residual_rl.sh record --task T3 --policy-path <ckpt> --actor <pt> --num-demos 50 --seed-start 6000 --output <시범 폴더>
  ./vla_lab/residual_rl.sh record --task T3 --policy-path <ckpt> --scripted-xy --num-demos 50 --seed-start 7000 --output <시범 폴더>   (조건 R′)

- 기준 정책은 평가와 같은 방식으로 돈다: 16-D 행동의 팔 관절 목표를 그대로 쓰고, 그리퍼는 0.5 기준으로 열고 닫는다.
  50 step 묶음이 비었을 때만 카메라 3대를 찍어 새 묶음을 받는다 (n_action_steps 50, 평가와 같다).
- 잔차는 손끝(TCP)이 잡을 물체의 잡는 점(오라클 grasp_top 과 같은 점: 물체 윗면 3 cm 아래) 10 cm 안에 들어온 뒤부터
  물체를 들어 올릴 때까지만 켜진다. 잔차 = 손끝 위치 보정 (±5 cm, 기준 관절 목표에서 DLS 로 관절로 바꿈) + 그리퍼 명령 보정 (±0.6).
- 잔차는 시뮬레이터 참값(손끝·물체 위치)만 본다. 평가 때는 잔차가 없다: record 모드로 만든 성공 궤적을 시범으로 SmolVLA 를 다시 학습한다.
- train/check 는 렌더를 묶음 경계에서만 한다 (물리만 진행, 약 7배 빠름). record 는 매 step 렌더·캡처하고 수집기와 같은 raw 형식으로 쓴다.
- seed 는 학습 범위 0~9999 안만 받는다.
- v3 (`train --ref scripted`, 12/08): ROBOTIS AI Worker × GR00T N1.7 글 (RL Token, arXiv 2604.23073) 의 순서를 따른다.
  기준 보정(고정 xy 보정)을 관측에 넣고 잔차 정책이 행동 전체를 낸다. ① warmup 동안 기준 보정(+작은 잡음)으로 모은 전이로 critic 만 학습,
  ② warmup 끝에 actor 를 기준 보정에 행동 복제(BC)로 맞춤, ③ SAC + 성공(들어 올림) 구간의 실제 행동에 대한 BC 항 (λ), critic 2번에 actor 1번.
  보상은 들어 올림 1 만 (거리 보상 없음). 10% 구간은 기준 보정만 써서 비교용으로 남긴다 (기록의 on=False).
"""
import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import project_paths as paths

GRASPS = {"T3": [("left", "ketchup")], "T10": [("left", "alphabet_soup"), ("right", "tomato_sauce")]}
DEPTH = 0.03            # oracle grasp_top: TCP 3 cm below the object's top
WIN_IN, WIN_OUT = 0.10, 0.20
LIFT, HOLD = 0.05, 0.05  # lifted: centre 5 cm above its height at window start, grasp point within 5 cm of the TCP
SEG_MAX, TRIES = 120, 2  # steps per window segment (8 s), segments per object per episode (train: 1, then the episode ends)
DP, DG = 0.05, 0.6
ACT_DIM = 4
GAMMA = 0.99   # per residual decision
REPEAT = 5     # a residual decision is held for this many control steps (1/3 s)
NO_WINDOW = 200  # train: end the episode if no window opens within this many steps
MAX_SECONDS = {"T3": 35, "T10": 65}  # collector's cap; record mode uses the eval horizon instead (policy is slower)

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("mode", choices=["train", "check", "record"])
p.add_argument("--task", choices=sorted(GRASPS), required=True)
p.add_argument("--policy-path", type=Path, required=True)
p.add_argument("--out", type=Path, help="train/check: output folder (must not hold earlier results)")
p.add_argument("--actor", type=Path, help="check/record: residual actor .pt")
p.add_argument("--base-only", action="store_true", help="check: base policy only")
p.add_argument("--scripted-xy", action="store_true", help="check/record (조건 R′): instead of the actor, shift the TCP target horizontally onto the true grasp point (bounded by DP)")
p.add_argument("--steps", type=int, default=60000, help="train: residual-window steps")
p.add_argument("--warmup", type=int, default=2000, help="train: window steps with residual 0 before learning")
p.add_argument("--ramp", type=int, default=10000, help="train: window steps over which the residual's share goes 0 -> 1")
p.add_argument("--seed-start", type=int, default=1000)
p.add_argument("--seed-end", type=int, default=4999)
p.add_argument("--seeds", default="5000:5050", help="check: a:b (b excluded)")
p.add_argument("--num-demos", type=int, default=50)
p.add_argument("--max-attempts", type=int)
p.add_argument("--output", type=Path, help="record: LeRobot output folder; raw episodes go to <output>_raw")
p.add_argument("--ref", choices=["none", "scripted"], default="none", help="train (v3): reference corrector given to the actor as input, BC warm start and BC anchor")
p.add_argument("--bc-lambda", type=float, default=0.5, help="train (v3): weight of the BC term on lifted segments")
p.add_argument("--rl-seed", type=int, default=0)
p.add_argument("--device", default="cuda")
a = p.parse_args()

if a.mode == "check":
    s0, s1 = map(int, a.seeds.split(":"))
    seed_list = list(range(s0, s1))
    assert sum([a.base_only, bool(a.actor), a.scripted_xy]) == 1, "check: --actor, --base-only, --scripted-xy 중 하나"
elif a.mode == "train":
    seed_list = list(range(a.seed_start, a.seed_end + 1))
else:
    assert a.output and (bool(a.actor) != a.scripted_xy), "record: --output 과 (--actor 또는 --scripted-xy 중 하나) 필요"
    a.max_attempts = a.max_attempts or 10 * a.num_demos
    seed_list = list(range(a.seed_start, a.seed_start + a.max_attempts))
assert seed_list and min(seed_list) >= 0 and max(seed_list) <= 9999, "학습 seed 범위(0~9999) 밖"
if a.mode in ("train", "check"):
    assert a.out, "--out 필요"
    a.out = a.out.expanduser().resolve()
    tag = "train" if a.mode == "train" else ("check_base" if a.base_only else ("check_scripted_xy" if a.scripted_xy else "check_resid"))
    assert not (a.out / f"{tag}_summary.json").exists(), f"{a.out} 에 이미 {tag} 결과가 있다 (덮어쓰지 않는다)"
    a.out.mkdir(parents=True, exist_ok=True)

horizon = int(json.loads((paths.ROOT / "vla_lab/eval_horizons.json").read_text())[a.task])
paths.prepare_assets()

import pinocchio as pin  # noqa: E402  (import before Isaac Sim, as in the collector)
from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True, "width": 1440, "height": 900, "renderer": "RayTracedLighting"})
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from isaacsim.core.utils.types import ArticulationAction  # noqa: E402
from lerobot.policies.factory import make_pre_post_processors  # noqa: E402
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy  # noqa: E402
import rby1_format as R  # noqa: E402
import sim_env  # noqa: E402

env = sim_env.TaskEnv(app, a.task, front_video_size=None)
instruction = env.meta["Language Instruction"]
arm_idx, fingers = R._idx(env.names)
policy = SmolVLAPolicy.from_pretrained(str(a.policy_path))
policy.to(a.device).eval()
pre, post = make_pre_post_processors(policy.config, pretrained_path=str(a.policy_path),
                                     preprocessor_overrides={"device_processor": {"device": a.device}})
print(f"POLICY {a.policy_path}; chunk {policy.config.chunk_size}, n_action_steps {policy.config.n_action_steps}; "
      f"horizon {horizon}; mode {a.mode}", flush=True)

kmodel = env.model.model
kdata = pin.Data(kmodel)
VIDS = {s: np.array([kmodel.joints[kmodel.getJointId(f"{s}_arm_{i}")].idx_v for i in range(7)]) for s in ("left", "right")}


def tcp_jac(q18, side):
    """TCP position and 3x7 position Jacobian of one arm at joint vector q18 (own pinocchio data)."""
    mq = env.model.q_from_dict(dict(zip(env.names, q18)))
    pin.computeJointJacobians(kmodel, kdata, mq)
    pin.updateFramePlacements(kmodel, kdata)
    fid = env.model.frame[side]
    J = pin.getFrameJacobian(kmodel, kdata, fid, pin.LOCAL_WORLD_ALIGNED)[:3, VIDS[side]]
    return kdata.oMf[fid].translation.copy(), J


def shift_tcp(target18, side, dp):
    _, J = tcp_jac(target18, side)
    dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(3), dp)
    ids = env.arms[side]
    target18[ids] = np.clip(target18[ids] + dq, env.limits[ids, 0], env.limits[ids, 1])


# ------------------------------------------------------------------ base policy (as in eval_smolvla.py)
def base_reset(seed):
    policy.reset()
    torch.manual_seed(seed)


def base_needs_images():
    return len(policy._queues["action"]) == 0


def base_act(images, q):
    with torch.inference_mode():
        if base_needs_images():
            batch = {"observation.state": torch.from_numpy(R.state16(q[None], env.names)).float(), "task": [instruction]}
            for cam, key in R.CAMERA_KEYS.items():
                img = torch.from_numpy(np.ascontiguousarray(images[cam])).permute(2, 0, 1).float() / 255.0
                batch[f"observation.images.{key}"] = img[None]
            act = post(policy.select_action(pre(batch)))
        else:  # same as select_action with a non-empty queue
            act = post(policy._queues["action"].popleft())
    return act.float().cpu().numpy().reshape(-1)


def physics_step(act18):
    """env.apply without the per-step render."""
    env.robot.apply_action(ArticulationAction(joint_positions=act18))
    env._contacts, env._scene = {}, {}
    for _ in range(sim_env.SUBSTEPS):
        env.world.step(render=False)
    env.self_contact, env.scene_contact = env._contacts, env._scene
    env.time = float(env.world.current_time) - env.time_origin


# ------------------------------------------------------------------ residual policy (SAC)
def mlp(i, o, h=256):
    return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, o))


class Actor(nn.Module):
    def __init__(self, od):
        super().__init__()
        self.body = mlp(od, 2 * ACT_DIM)
        last = self.body[-1]
        nn.init.uniform_(last.weight, -1e-3, 1e-3)
        nn.init.zeros_(last.bias)
        with torch.no_grad():
            last.bias[ACT_DIM:] = -1.6  # initial std ~0.2 before tanh

    def forward(self, o, deterministic=False):
        mu, ls = self.body(o).chunk(2, -1)
        if deterministic:
            return torch.tanh(mu), None
        std = ls.clamp(-5, 1).exp()
        u = mu + std * torch.randn_like(mu)
        act = torch.tanh(u)
        logp = (-0.5 * ((u - mu) / std) ** 2 - std.log() - 0.5 * np.log(2 * np.pi)).sum(-1) - torch.log(1 - act ** 2 + 1e-6).sum(-1)
        return act, logp


class Critic(nn.Module):
    def __init__(self, od):
        super().__init__()
        self.q1, self.q2 = mlp(od + ACT_DIM, 1), mlp(od + ACT_DIM, 1)

    def forward(self, o, act):
        x = torch.cat([o, act], -1)
        return self.q1(x).squeeze(-1), self.q2(x).squeeze(-1)


OBS_SCALE = None  # set on first observation


def observe(k, side, obj, seg, q, base_tcp):
    tcp = env.tcp(side)[0]
    c = env.object_center(obj)
    gp = np.r_[c[0], c[1], c[3] - DEPTH]
    onehot = np.eye(2)[k]
    o = np.r_[tcp * 2.0, (gp - tcp) * 10.0, (c[2] - seg["z0"]) * 10.0, (base_tcp - tcp) * 10.0,
              R.opening(q, fingers, side), seg["base_grip"], seg["t"] / SEG_MAX, onehot, (c[:2] - seg["xy0"]) * 10.0]
    return o.astype(np.float32), float(np.linalg.norm(gp - tcp)), c


OBS_DIM = 3 + 3 + 1 + 3 + 1 + 1 + 1 + 2 + 2
dev = torch.device(a.device)
torch.manual_seed(a.rl_seed)
rng = np.random.default_rng(a.rl_seed)
_ck = torch.load(a.actor, map_location=dev) if a.actor else None
USE_REF = (a.ref == "scripted") if a.mode == "train" else bool(_ck and _ck.get("ref") == "scripted")
if USE_REF:
    OBS_DIM += ACT_DIM  # the reference correction is part of the actor's input
actor = Actor(OBS_DIM).to(dev)
if _ck:
    actor.load_state_dict(_ck["actor"])
actor.eval()
REF_NOISE = 0.1  # v3 warmup: exploration around the reference


def scripted_ref(c, base_tcp):
    gp = np.r_[c[0], c[1], c[3] - DEPTH]
    return np.r_[np.clip((gp - base_tcp)[:2] / DP, -1, 1), 0.0, 0.0].astype(np.float32)


def residual_sample(o, deterministic):
    with torch.no_grad():
        act, _ = actor(torch.from_numpy(o)[None].to(dev), deterministic)
    return act[0].cpu().numpy()


class SAC:
    def __init__(self):
        self.critic, self.critic_t = Critic(OBS_DIM).to(dev), Critic(OBS_DIM).to(dev)
        self.critic_t.load_state_dict(self.critic.state_dict())
        self.log_alpha = torch.tensor(np.log(0.05), device=dev, requires_grad=True)
        self.oa = torch.optim.Adam(actor.parameters(), 3e-4)
        self.oc = torch.optim.Adam(self.critic.parameters(), 3e-4)
        self.oal = torch.optim.Adam([self.log_alpha], 3e-4)
        n = a.steps + 10
        self.O, self.A = np.zeros((n, OBS_DIM), np.float32), np.zeros((n, ACT_DIM), np.float32)
        self.Rw, self.O2, self.D = np.zeros(n, np.float32), np.zeros((n, OBS_DIM), np.float32), np.zeros(n, np.float32)
        self.REF, self.S = np.zeros((n, ACT_DIM), np.float32), np.zeros(n, np.float32)  # v3: reference action, segment lifted
        self.n = 0
        self.updates = 0

    def add(self, o, act, r, o2, d, ref=None):
        i = self.n % len(self.O)
        self.O[i], self.A[i], self.Rw[i], self.O2[i], self.D[i] = o, act, r, o2, d
        self.S[i] = 0.0
        if ref is not None:
            self.REF[i] = ref
        self.n += 1
        return i

    def bc_init(self, iters=3000, batch=256):
        """v3 step 2: fit the actor's mean to the reference correction on the warmup observations."""
        m = min(self.n, len(self.O))
        actor.train()
        for _ in range(iters):
            idx = rng.integers(0, m, batch)
            o, ref = torch.from_numpy(self.O[idx]).to(dev), torch.from_numpy(self.REF[idx]).to(dev)
            mu, _ = actor(o, deterministic=True)
            loss = F.mse_loss(mu, ref.clamp(-0.98, 0.98))
            self.oa.zero_grad(); loss.backward(); self.oa.step()
        actor.eval()
        return float(loss)

    def update(self, actor_too, batch=256):
        idx = rng.integers(0, min(self.n, len(self.O)), batch)
        t = lambda x: torch.from_numpy(x[idx]).to(dev)
        o, act, r, o2, d = t(self.O), t(self.A), t(self.Rw), t(self.O2), t(self.D)
        alpha = self.log_alpha.exp().detach()
        actor.train()
        with torch.no_grad():
            a2, lp2 = actor(o2)
            q1t, q2t = self.critic_t(o2, a2)
            y = r + GAMMA * (1 - d) * (torch.min(q1t, q2t) - alpha * lp2)
        q1, q2 = self.critic(o, act)
        lc = F.mse_loss(q1, y) + F.mse_loss(q2, y)
        self.oc.zero_grad(); lc.backward(); self.oc.step()
        info = {"q": float(q1.mean()), "lc": float(lc)}
        if actor_too:
            an, lp = actor(o)
            qa = torch.min(*self.critic(o, an))
            la = (alpha * lp - qa).mean()
            if USE_REF:  # BC anchor on actions that led to a lift (RLT: imitation term on successful rows only)
                s_ = t(self.S)
                mu, _ = actor(o, deterministic=True)
                la = la + a.bc_lambda * (s_ * ((mu - act) ** 2).sum(-1)).sum() / s_.sum().clamp(min=1.0)
            self.oa.zero_grad(); la.backward(); self.oa.step()
            lal = -(self.log_alpha * (lp.detach() - ACT_DIM).mean())  # target entropy -ACT_DIM
            self.oal.zero_grad(); lal.backward(); self.oal.step()
            info.update(la=float(la), alpha=float(alpha), ent=float(-lp.mean()))
        with torch.no_grad():
            for p_, pt in zip(self.critic.parameters(), self.critic_t.parameters()):
                pt.mul_(0.995).add_(0.005 * p_)
        actor.eval()
        self.updates += 1
        return info


# ------------------------------------------------------------------ one episode
def run_episode(seed, mode, sac=None, rec=None, apply_prob=1.0, stop_early=False, abort_on_miss=False):
    """mode: train (sample, learn) | det (mean residual) | base (residual off). Returns a record dict."""
    env.reset(seed)
    if rec is not None:
        rec.start(env.initial_state())
    base_reset(seed)
    grasps = GRASPS[a.task]
    done_k, tries = [False] * len(grasps), [0] * len(grasps)
    max_tries = 1 if mode == "train" else TRIES
    seg, segs, success, steps, aborted = None, [], False, 0, False
    last_event = 0  # train: step of the episode start or of the last window end
    self_contacts, frames = {}, 0
    t0 = time.monotonic()
    for steps in range(1, horizon + 1):
        env.success.update()
        if rec is None and env.success.success_original:
            success = True
            break
        q = env.get_q()
        images = cam_t = None
        if rec is not None or base_needs_images():
            if rec is None:
                env.world.render()
            images, cam_t = env.capture()
        a16 = base_act(images, q)
        env.target[arm_idx] = a16[:14]
        grip = {"right": float(a16[14]), "left": float(a16[15])}
        ee = env.fk(q)
        # --- residual window
        k = next((i for i in range(len(grasps)) if not done_k[i] and tries[i] < max_tries), None)
        if seg is not None:
            k = seg["k"]
        if k is not None:
            side, obj = grasps[k]
            base_tcp, _ = tcp_jac(env.target, side)
            if seg is None:
                c = env.object_center(obj)
                d = np.linalg.norm(np.r_[c[0], c[1], c[3] - DEPTH] - env.tcp(side)[0])
                if d < WIN_IN:
                    if USE_REF and mode == "train":
                        on = sac.n >= a.warmup and rng.random() < 0.9  # off = reference only (warmup: with noise)
                    else:
                        on = mode != "base" and (mode != "train" or rng.random() < apply_prob)
                    seg = {"k": k, "t": 0, "z0": float(c[2]), "xy0": c[:2].copy(), "on": on, "base_grip": grip[side],
                           "prev": None, "res": None, "acc": 0.0, "pd": None, "lifted": False, "end": None, "start_step": steps,
                           "idx": [], "ref": None}
            if seg is not None:
                seg["base_grip"] = grip[side]
                o, d, c = observe(k, side, obj, seg, q, base_tcp)
                ref_now = scripted_ref(c, base_tcp)
                if USE_REF:
                    o = np.r_[o, ref_now].astype(np.float32)
                lifted = (c[2] - seg["z0"]) >= LIFT and d < HOLD
                end = "lifted" if lifted else ("left" if d > WIN_OUT else ("timeout" if seg["t"] >= SEG_MAX else None))
                if seg["prev"] is not None:
                    seg["acc"] += (1.0 if lifted else 0.0) + (0.0 if USE_REF else 0.1 * (-min(d, WIN_IN) / WIN_IN - (-min(seg["pd"], WIN_IN) / WIN_IN)))
                    seg["pd"] = d
                    if sac is not None and (end is not None or seg["t"] % REPEAT == 0):
                        po, pa = seg["prev"]
                        seg["idx"].append(sac.add(po, pa, seg["acc"], o, float(end is not None), ref=seg["ref"]))
                        seg["acc"] = 0.0
                if end is not None:
                    seg.update(lifted=bool(lifted), end=end)
                    if sac is not None and lifted:
                        sac.S[seg["idx"]] = 1.0
                    segs.append({k_: seg[k_] for k_ in ("k", "t", "on", "lifted", "end", "start_step")})
                    tries[k] += 1
                    last_event = steps
                    done_k[k] = done_k[k] or lifted
                    seg = None
                else:
                    if seg["t"] % REPEAT == 0:
                        if not seg["on"] and USE_REF and mode == "train":
                            res = ref_now.copy()
                            if sac.n < a.warmup:
                                res = np.clip(res + REF_NOISE * rng.standard_normal(ACT_DIM), -1, 1).astype(np.float32)
                        elif not seg["on"]:
                            res = np.zeros(ACT_DIM, np.float32)
                        elif mode == "scripted":
                            res = ref_now.copy()
                        else:
                            res = residual_sample(o, deterministic=(mode != "train")).astype(np.float32)
                        seg["res"] = res
                        seg["ref"] = ref_now
                        seg["prev"] = (o, res)
                    if seg["prev"] is None or seg["t"] == 0:
                        seg["pd"] = d
                    res = seg["res"]
                    shift_tcp(env.target, side, DP * res[:3])
                    grip[side] = grip[side] + DG * float(res[3])
                    seg["t"] += 1
        env.grip_open["right"], env.grip_open["left"] = grip["right"] > 0.5, grip["left"] > 0.5
        env.finger_step()
        act18 = env.target.copy()
        if rec is not None:
            side_now = grasps[seg["k"]][0] if seg is not None else grasps[0][0]
            rec.append({
                "success_original": np.array([env.success.success_original], dtype=np.int64),
                "observation.state": q.astype(np.float32),
                "observation.velocity": np.asarray(env.robot.get_joint_velocities(), dtype=np.float32),
                "action": act18.astype(np.float32),
                "observation.ee_pose": ee,
                "teleop.command": np.r_[np.zeros(6), float(side_now == "right"), float(env.grip_open[side_now])].astype(np.float32),
                "observation.sim_time": np.array([env.time], dtype=np.float64),
                "observation.camera_time": cam_t,
            }, images, env.success.snapshot())
            frames += 1
            if env.success.success_original and frames >= 2:
                success = True
                break
            env.apply(act18)
            for pair, imp in env.self_contact.items():
                if pair not in (("ee_finger_l1", "ee_finger_l2"), ("ee_finger_r1", "ee_finger_r2")):
                    self_contacts["|".join(pair)] = self_contacts.get("|".join(pair), 0) + 1
        else:
            physics_step(act18)
        if sac is not None and seg is not None and sac.n >= a.warmup:
            sac.update(actor_too=sac.n >= a.warmup + 1000 and (not USE_REF or sac.updates % 2 == 0))
        if abort_on_miss and seg is None and any(tries[i] >= max_tries and not done_k[i] for i in range(len(grasps))):
            aborted = True  # record: a grasp failed every try -> this attempt cannot become a demonstration
            break
        if stop_early and seg is None and steps - last_event > NO_WINDOW:
            break  # train: the base never brought the hand to the next object
        if stop_early and seg is None and (any(tries[i] >= max_tries and not done_k[i] for i in range(len(grasps)))
                                           or all(done_k)):
            break
    if seg is not None:  # episode ended inside a window
        segs.append({k_: seg[k_] for k_ in ("k", "t", "on", "lifted", "start_step")} | {"end": "episode_end"})
        if seg["prev"] is not None and sac is not None:
            po, pa = seg["prev"]
            sac.add(po, pa, seg["acc"], po, 1.0, ref=seg["ref"])
    return {"seed": seed, "success": success, "steps": steps, "wall_s": round(time.monotonic() - t0, 1),
            "lifted": [bool(x) for x in done_k], "aborted": aborted, "segments": segs, "self_contact": self_contacts,
            "raw_predicate": bool(env.success.raw_predicate) if rec is not None else None}


def jsonl(path, row):
    with open(path, "a") as f:
        f.write(json.dumps(row, default=lambda x: x.item() if hasattr(x, "item") else str(x)) + "\n")


def save_actor(path, extra=None):
    torch.save({"actor": actor.state_dict(), "obs_dim": OBS_DIM, "task": a.task, "dp": DP, "dg": DG,
                "ref": "scripted" if USE_REF else None, **(extra or {})}, path)


crashed = False
try:
    if a.mode == "train":
        sac = SAC()
        cfg = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()}
        cfg.update(GRASPS=GRASPS[a.task], REPEAT=REPEAT, DEPTH=DEPTH, WIN_IN=WIN_IN, WIN_OUT=WIN_OUT, LIFT=LIFT, HOLD=HOLD, SEG_MAX=SEG_MAX,
                   TRIES=TRIES, DP=DP, DG=DG, GAMMA=GAMMA, OBS_DIM=OBS_DIM)
        (a.out / "train_config.json").write_text(json.dumps(cfg, indent=1))
        t_all, ep, next_save, recent = time.monotonic(), 0, 5000, []
        bc_done = not USE_REF
        seeds = iter(seed_list * 100)
        while sac.n < a.steps:
            seed = next(seeds)
            share = 0.0 if sac.n < a.warmup else min(1.0, (sac.n - a.warmup) / max(a.ramp, 1))
            r = run_episode(seed, "train", sac=sac, apply_prob=share, stop_early=True)
            ep += 1
            if not bc_done and sac.n >= a.warmup:
                bc_loss = sac.bc_init()
                bc_done = True
                save_actor(a.out / "actor_bc.pt", {"window_steps": sac.n, "bc_loss": bc_loss})
                print(f"[{a.task}] BC warm start on {sac.n} reference decisions: mse {bc_loss:.4f}", flush=True)
            r.update(ep=ep, window_steps=sac.n, updates=sac.updates, share=round(share, 3),
                     elapsed_min=round((time.monotonic() - t_all) / 60, 1))
            jsonl(a.out / "train_episodes.jsonl", r)
            for s in r["segments"]:
                recent.append((s["on"], s["lifted"]))
            recent = recent[-100:]
            on = [l for o_, l in recent if o_]
            off = [l for o_, l in recent if not o_]
            print(f"[{a.task}] ep {ep} seed {seed} | win steps {sac.n}/{a.steps} | lifted {r['lifted']} | "
                  f"last100 segs: resid {sum(on)}/{len(on)} base {sum(off)}/{len(off)} | {r['steps']} st {r['wall_s']} s", flush=True)
            if sac.n >= next_save:
                save_actor(a.out / f"actor_{next_save:06d}.pt", {"window_steps": sac.n})
                next_save += 5000
        save_actor(a.out / "actor_final.pt", {"window_steps": sac.n})
        summary = {"task": a.task, "episodes": ep, "window_steps": sac.n, "updates": sac.updates,
                   "wall_minutes": round((time.monotonic() - t_all) / 60, 1), "seeds_used": [seed_list[0], seed]}
        (a.out / "train_summary.json").write_text(json.dumps(summary, indent=2))
        print("TRAIN_SUMMARY", json.dumps(summary), flush=True)

    elif a.mode == "check":
        rows, t_all = [], time.monotonic()
        for seed in seed_list:
            r = run_episode(seed, "base" if a.base_only else ("scripted" if a.scripted_xy else "det"))
            rows.append(r)
            jsonl(a.out / f"{tag}.jsonl", r)
            print(f"[{a.task}] {tag} seed {seed}: {'SUCCESS' if r['success'] else 'fail'} lifted {r['lifted']} "
                  f"({r['steps']} st, {r['wall_s']} s) | {sum(x['success'] for x in rows)}/{len(rows)}", flush=True)
        summary = {"task": a.task, "tag": tag, "actor": str(a.actor) if a.actor else None, "seeds": [seed_list[0], seed_list[-1]],
                   "episodes": len(rows), "successes": sum(r["success"] for r in rows),
                   "lifted_per_object": [sum(r["lifted"][i] for r in rows) for i in range(len(GRASPS[a.task]))],
                   "wall_minutes": round((time.monotonic() - t_all) / 60, 1)}
        (a.out / f"{tag}_summary.json").write_text(json.dumps(summary, indent=2))
        print("CHECK_SUMMARY", json.dumps(summary), flush=True)

    else:  # record
        import fcntl
        from keyboard_recorder import EpisodeRecorder
        output = a.output.expanduser().resolve()
        rawroot = output.with_name(output.name + "_raw")
        rawroot.mkdir(parents=True, exist_ok=True)
        lock = (rawroot / ".collection.lock").open("w")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        log_path = rawroot / "oracle_attempts.jsonl"
        previous = [json.loads(x) for x in log_path.read_text().splitlines()] if log_path.exists() else []
        metadata = env.recorder_metadata(teleop_device="residual_rl", extra={"residual_rl": {
            "script": "vla_lab/scripts/residual_rl.py", "base_policy": str(a.policy_path), "actor": str(a.actor) if a.actor else None,
            "corrector": "scripted_xy" if a.scripted_xy else "sac_actor",
            "window": [WIN_IN, WIN_OUT], "bounds": [DP, DG], "note": "base SmolVLA + TCP residual inside the grasp window"}})
        rec = EpisodeRecorder(rawroot, metadata)
        saved = sum(1 for x in previous if x["saved"])
        seed = (previous[-1]["seed"] + 1) if previous else a.seed_start
        attempts, t_all = len(previous), time.monotonic()
        try:
            while saved < a.num_demos and attempts < a.max_attempts:
                assert seed <= 9999
                r = run_episode(seed, "scripted" if a.scripted_xy else "det", rec=rec, abort_on_miss=True)
                ok = r["success"] and not r["self_contact"] and r["raw_predicate"]
                stage = None if ok else ("grasp_missed" if r["aborted"] else "self_contact" if r["success"] and r["self_contact"] else
                                         ("latched_then_undone" if r["success"] else "policy_fail"))
                raw = rec.save(success_original=True) if ok else None
                if not ok:
                    rec.discard()
                attempts += 1
                saved += bool(ok)
                jsonl(log_path, {"task": a.task, "seed": seed, "saved": bool(ok), "frames": r["steps"],
                                 "seconds": round(r["steps"] / sim_env.FPS, 2), "failure_stage": stage, "raw": raw.name if raw else None,
                                 "wall_s": r["wall_s"], "lifted": r["lifted"], "segments": r["segments"], "self_contacts": r["self_contact"]})
                print(f"[{a.task}] attempt {attempts} seed {seed}: {'SAVED' if ok else 'FAILED ' + stage} "
                      f"({r['steps']} frames, {r['wall_s']} s) | saved {saved}/{a.num_demos}", flush=True)
                seed += 1
        finally:
            rec.close()
            rows = [json.loads(x) for x in log_path.read_text().splitlines()] if log_path.exists() else []
            fails = {}
            for x in rows:
                if not x["saved"]:
                    fails[x["failure_stage"]] = fails.get(x["failure_stage"], 0) + 1
            ok_rows = [x for x in rows if x["saved"]]
            summary = {"task": a.task, "source": "residual_rl_scripted_xy" if a.scripted_xy else "residual_rl", "attempts": len(rows), "saved": len(ok_rows),
                       "oracle_success_rate": round(len(ok_rows) / max(len(rows), 1), 4),
                       "seeds": [rows[0]["seed"], rows[-1]["seed"]] if rows else None, "failures_by_stage": fails,
                       "mean_seconds_saved": round(float(np.mean([x["seconds"] for x in ok_rows])), 2) if ok_rows else None,
                       "wall_minutes_this_run": round((time.monotonic() - t_all) / 60, 1),
                       "output": str(output), "raw": str(rawroot), "actor": str(a.actor), "base_policy": str(a.policy_path)}
            (rawroot / "oracle_summary.json").write_text(json.dumps(summary, indent=2))
            print("SUMMARY", json.dumps(summary), flush=True)
except Exception:
    traceback.print_exc()
    crashed = True
finally:
    if crashed:
        sys.stderr.flush()
        os._exit(1)
    app.close()

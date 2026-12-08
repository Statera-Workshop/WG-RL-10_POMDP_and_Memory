# -*- coding: utf-8 -*-
"""M05. R2D3  ·  MountainCarNoVelocity   (단일 파일: 다른 모듈을 import하지 않음)

계보     : R2D2  →  R2D3
바뀐 것   : R2D2 + 시연 replay
게임     : MountainCar-v0 
실행     : python MountainCarNoVelocity/M05_R2D3.py --seed 10          (결과: runs/R2D3_MountainCarNoVelocity/seed<k>/)
읽는 법  : train() 안의 `# [PC] ...` 주석은 아래 의사코드의 같은 줄이다. 의사코드 순서대로 내려간다.
           train() 앞: 공통 도구 → replay memory → 신경망 정의.
규칙     : 학습 목표에는 terminated만 종료로 쓰고 시간 절단(truncated)은 bootstrap한다.
           시드는 첫 reset에만 준다. 판정 = 학습 episode 100개 이동 평균 >= reward_threshold.
생성     : tools/build_single.py   (이 파일을 직접 고치지 말고 생성기를 고친 뒤 다시 만든다)

Pseudocode — R2D3   (◀ = 기준 알고리즘 대비 바뀐 줄, 들여쓰기 1단계 = 공백 4칸)
Input  : recurrent Q-network Q(o_t, h_{t−1}; θ) with an LSTM state h, velocities hidden
Target : Q(s, a; θ_targ),  θ_targ ← θ
Parameters : α, γ, sequence length L, burn-in m, n-step n, priority exponent α_p, mixing η, |B|   (single actor)
Initialize prioritized sequence memories D (agent) and D_demo (expert episodes, velocities hidden)   ◀
total_step ← 0,  policy_update_freq ← C
trial_step ← T
Set ε_max, ε_min and the ε decay schedule
for episode = 1, M do
    done ← False
    Reset the environment, observe o_1, h_0 ← 0   (seed only at the first episode)
    for t = 1, T do   (or while not done)
        With probability ε a random action, otherwise a_t ← argmax_a Q(o_t, h_{t−1}; θ);  h_t ← LSTM(o_t, h_{t−1})
        Execute a_t in the environment
        Observe r_t, o_{t+1} and d_t   (o = s without velocities: partial observation)
        Store (o_t, a_t, r_t, o_{t+1}, d_t, h_{t−1}) in D   (the recurrent state used to act is stored)
        s_t ← s_{t+1}
        if it is time to update then
            for j = 1, (number of updates) do
                Take each sequence from D_demo with probability ρ, otherwise from D (both prioritized);   ◀
                    h ← stored state (zeros for demonstrations);  burn-in m steps without gradient
                Double n-step targets on the remaining L steps:
                    y_t ← Σ_{k<n} γ^k r_{t+k} + γ^n Q(o_{t+n}, argmax_a Q(o_{t+n}, a; θ); θ_targ)   (cut at episode ends)
                Reset gradient dθ ← 0
                Take a gradient descent step on Σ_t mask_t (y_t − Q(o_t, a_t; θ))²
                p_i ← η max_t |δ_t| + (1 − η) mean_t |δ_t|
                if total_step mod C = 0 then
                    θ_targ ← θ   (hard target update)
                Decay ε
            end for
        end if
    end for
end for
"""

import argparse
import csv
import itertools
import json
import os
import random
import time
from collections import deque

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


NAME = "R2D3_MountainCarNoVelocity"
ENV_ID = "MountainCar-v0"
ENV_KWARGS = {}
# 하이퍼파라미터 (total_steps = 환경 step 예산, warm-up 포함)
CFG = dict(
    total_steps=500000, warmup=5000, hidden=64, lr=0.0005,
    gamma=0.99, batch_size=32, seq_len=16, buffer_size=200000,
    target_update=500, eps_start=1.0, eps_end=0.05, eps_decay_steps=100000,
    train_freq=4, eval_interval=10000, eval_episodes=5, burn_in=8,
    n_step=3, eta=0.9, per_alpha=0.6, demo_episodes=20,
    demo_ratio=0.25,
)
OBS_KEEP = [0]          # 남기는 관측 차원 (속도 제외)
STACK = 1                 # 최근 관측을 쌓는 개수


# ======================================================================
# 공통 도구 (의사코드 밖): 환경, 시드, 장치, 성공 판정, 관측 인코더, 기록·판정
# ======================================================================
class MaskVelocity(gym.ObservationWrapper):
    """관측에서 OBS_KEEP 차원만 남긴다 (속도를 가려 부분 관측 MDP로)."""

    def __init__(self, env, keep):
        super().__init__(env)
        self.keep = list(keep)
        sp = env.observation_space
        self.observation_space = gym.spaces.Box(sp.low[self.keep], sp.high[self.keep], dtype=np.float32)

    def observation(self, obs):
        return np.asarray(obs, dtype=np.float32)[self.keep]


class StackObs(gym.Wrapper):
    """최근 k개 관측을 이어 붙인다 (reset 때는 첫 관측을 k번)."""

    def __init__(self, env, k):
        super().__init__(env)
        self.k, self.frames = k, deque(maxlen=k)
        sp = env.observation_space
        self.observation_space = gym.spaces.Box(np.tile(sp.low, k), np.tile(sp.high, k), dtype=np.float32)

    def reset(self, **kw):
        o, info = self.env.reset(**kw)
        for _ in range(self.k):
            self.frames.append(o)
        return np.concatenate(self.frames), info

    def step(self, a):
        o, r, terminated, truncated, info = self.env.step(a)
        self.frames.append(o)
        return np.concatenate(self.frames), r, terminated, truncated, info


def make_env():
    env = MaskVelocity(gym.make(ENV_ID, **ENV_KWARGS), OBS_KEEP)
    return StackObs(env, STACK) if STACK > 1 else env


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pick_device(prefer):
    """cuda를 요청했는데 없으면 조용히 CPU로 바꾸지 않고 멈춘다."""
    if prefer == "auto":
        prefer = "cuda" if torch.cuda.is_available() else "cpu"
    if prefer.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("device=cuda was requested but CUDA is not available")
    return torch.device(prefer)


def is_success(terminated, reward):
    """MountainCar·Acrobot·Taxi: 목표 도달 = terminated."""
    return bool(terminated)


class ObsEncoder(nn.Module):
    """연속 관측 → observation_space의 low/high로 [-1, 1] 정규화. 범위가 ±∞인 차원은 그대로 둔다."""

    def __init__(self, space):
        super().__init__()
        low = torch.as_tensor(space.low, dtype=torch.float32)
        high = torch.as_tensor(space.high, dtype=torch.float32)
        finite = torch.isfinite(low) & torch.isfinite(high)
        self.register_buffer("center", torch.where(finite, (high + low) / 2, torch.zeros_like(low)))
        self.register_buffer("scale", torch.where(finite, (high - low) / 2, torch.ones_like(low)))
        self.out_dim = int(space.shape[0])

    def forward(self, x):
        return (x.float() - self.center) / self.scale


def to_t(x, device, dtype=torch.float32):
    return torch.as_tensor(np.asarray(x), dtype=dtype, device=device)


class Recorder:
    """train.csv / eval.csv / summary.json / curve.png. 판정은 학습 episode 이동 평균."""

    def __init__(self, out_dir, name, seed, window=100):
        os.makedirs(out_dir, exist_ok=True)
        self.out_dir, self.name, self.seed, self.window = out_dir, name, seed, window
        self.threshold = gym.spec(ENV_ID).reward_threshold
        self.returns, self.evals = [], []
        self.solved_episode = self.solved_step = self.first_success_step = None
        self.t0 = time.time()
        self.f_train = open(os.path.join(out_dir, "train.csv"), "w", newline="", encoding="utf-8")
        self.w_train = csv.writer(self.f_train)
        self.w_train.writerow(["step", "episode", "return", "length", "success", "ma"])
        print(f"[run] {name} env={ENV_ID} {ENV_KWARGS} seed={seed} threshold={self.threshold} out={out_dir}", flush=True)

    def episode(self, step, ret, length, success):
        self.returns.append(ret)
        ep = len(self.returns) - 1
        if success and self.first_success_step is None:
            self.first_success_step = step
        ma = float(np.mean(self.returns[-self.window:])) if len(self.returns) >= self.window else None
        if ma is not None and self.threshold is not None and self.solved_episode is None and ma >= self.threshold:
            self.solved_episode, self.solved_step = ep, step
        self.w_train.writerow([step, ep, round(ret, 4), length, int(success), "" if ma is None else round(ma, 4)])
        if ep % 100 == 0:
            self.f_train.flush()
            print(f"[ep {ep}] step={step} return={ret:.2f} ma={ma} solved={self.solved_episode}", flush=True)

    def evaluate(self, act_greedy, step, n_episodes):
        env = make_env()
        rets, succ = [], 0
        for k in range(n_episodes):
            s, _ = env.reset(seed=self.seed + 10_000 + k)
            ret = 0.0
            while True:
                s, r, terminated, truncated, _ = env.step(act_greedy(s))
                ret += float(r)
                if terminated or truncated:
                    succ += int(is_success(terminated, r))
                    break
            rets.append(ret)
        self.evals.append((step, float(np.mean(rets)), succ / n_episodes))
        env.close()

    def close(self):
        self.f_train.close()
        with open(os.path.join(self.out_dir, "eval.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["step", "eval_return_mean", "eval_success_rate"])
            w.writerows(self.evals)
        r = np.asarray(self.returns, dtype=float)
        last = r[-self.window:] if len(r) else np.zeros(1)
        summary = dict(name=self.name, env=ENV_ID, env_kwargs=ENV_KWARGS, seed=self.seed, threshold=self.threshold,
                       episodes=len(r), solved=self.solved_episode is not None, solved_episode=self.solved_episode,
                       solved_step=self.solved_step, first_success_step=self.first_success_step,
                       final_mean=float(last.mean()), final_std=float(last.std()),
                       eval_last=self.evals[-1] if self.evals else None, wall_sec=round(time.time() - self.t0, 1))
        with open(os.path.join(self.out_dir, "summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(1, 2, figsize=(12, 4))
            ax[0].plot(r, alpha=0.3, label="return")
            if len(r) >= self.window:
                ax[0].plot(np.arange(self.window - 1, len(r)), np.convolve(r, np.ones(self.window) / self.window, "valid"), label="ma100")
            if self.threshold is not None:
                ax[0].axhline(self.threshold, color="k", ls="--", lw=0.8)
            ax[0].set_title(f"{self.name} seed{self.seed}")
            ax[0].legend()
            if self.evals:
                e = np.asarray(self.evals)
                ax[1].plot(e[:, 0], e[:, 1], label="greedy eval return")
                ax[1].legend()
            fig.tight_layout()
            fig.savefig(os.path.join(self.out_dir, "curve.png"), dpi=100)
            plt.close(fig)
        except Exception as ex:
            print(f"[plot] skipped: {ex}")
        print(f"[done] solved={summary['solved']} solved_episode={self.solved_episode} "
              f"final_mean={summary['final_mean']:.3f} wall={summary['wall_sec']}s", flush=True)
        print("RL_RUN_END status=ok", flush=True)


# ======================================================================
# 순환 Q-network와 순차 replay (의사코드 Input · memory)
# ======================================================================
class RecurrentQNet(nn.Module):
    """Q(o_t, h_{t−1}): 관측 → 특징 → LSTM → 행동별 Q."""

    def __init__(self, obs_space, n_actions, hidden):
        super().__init__()
        self.enc = ObsEncoder(obs_space)
        self.feature = nn.Sequential(nn.Linear(self.enc.out_dim, hidden), nn.ReLU())
        self.lstm = nn.LSTM(hidden, hidden, batch_first=True)
        self.head = nn.Linear(hidden, n_actions)
        self.hidden = hidden

    def forward(self, x, hc):
        """x (B, T, obs) → Q (B, T, A), (h, c)."""
        B, T = x.shape[:2]
        f = self.feature(self.enc(x.reshape(B * T, -1))).view(B, T, -1)
        out, hc = self.lstm(f, hc)
        return self.head(out), hc

    def zeros(self, B, device):
        z = torch.zeros(1, B, self.hidden, device=device)
        return z, z.clone()


class SequenceReplay:
    """한 step씩 저장하고 길이 T의 연속 구간을 뽑는다. 저장 상태(h, c)는 그 step에서 행동을 고를 때 쓴 값."""

    def __init__(self, obs_dim, hidden, size, seed, alpha=0.0):
        self.obs = np.zeros((size, obs_dim), np.float32)
        self.next_obs = np.zeros((size, obs_dim), np.float32)
        self.act = np.zeros(size, np.int64)
        self.rew = np.zeros(size, np.float32)
        self.term = np.zeros(size, np.float32)
        self.end = np.zeros(size, np.float32)          # episode 끝 (종료 또는 절단)
        self.h = np.zeros((size, hidden), np.float32)
        self.c = np.zeros((size, hidden), np.float32)
        self.prio = np.zeros(size, np.float64)
        self.size, self.ptr, self.n, self.alpha, self.max_prio = size, 0, 0, alpha, 1.0
        self.rng = np.random.default_rng(seed)

    def store(self, o, a, r, o2, term, end, h, c):
        i = self.ptr
        self.obs[i], self.act[i], self.rew[i], self.next_obs[i] = o, a, r, o2
        self.term[i], self.end[i], self.h[i], self.c[i] = term, end, h, c
        self.prio[i] = self.max_prio
        self.ptr, self.n = (i + 1) % self.size, min(self.n + 1, self.size)

    def starts(self, T):
        """구간이 가장 최근 저장 위치를 넘지 않는 시작 위치들."""
        idx = np.arange(self.n)
        return idx[((self.ptr - idx) % self.size if self.n == self.size else self.ptr - idx) > T]

    def sample(self, B, T, prioritized):
        cand = self.starts(T)
        if prioritized:
            p = self.prio[cand] ** self.alpha
            i0 = self.rng.choice(cand, size=B, p=p / p.sum())
        else:
            i0 = self.rng.choice(cand, size=B)
        idx = (i0[:, None] + np.arange(T)[None, :]) % self.size
        return i0, idx

    def update(self, i0, p):
        self.prio[i0] = p
        self.max_prio = max(self.max_prio, float(p.max()))


# ======================================================================
# train(): 의사코드 순서
# ======================================================================
def train(seed, total_steps, out_dir, device, name):
    cfg = CFG
    seed_everything(seed)
    rng = np.random.default_rng(seed + 5)
    env = make_env()
    env.action_space.seed(seed)
    device = pick_device(device)
    rec = Recorder(out_dir, name, seed)
    n_actions, obs_dim, Hd = env.action_space.n, env.observation_space.shape[0], cfg["hidden"]

    # [PC] Input  : recurrent Q-network Q(o_t, h_{t−1}; θ) with an LSTM state h, velocities hidden
    net = RecurrentQNet(env.observation_space, n_actions, Hd).to(device)
    # [PC] Target : Q(s, a; θ_targ),  θ_targ ← θ
    targ = RecurrentQNet(env.observation_space, n_actions, Hd).to(device)
    targ.load_state_dict(net.state_dict())
    # [PC] Parameters : α, γ, sequence length L, burn-in m, n-step n, priority exponent α_p, mixing η, |B|   (single actor)
    optimizer = optim.Adam(net.parameters(), lr=cfg["lr"])
    gamma, B, L, warmup = cfg["gamma"], cfg["batch_size"], cfg["seq_len"], cfg["warmup"]
    m, n, eta = cfg["burn_in"], cfg["n_step"], cfg["eta"]
    T_seq = m + L + n - 1
    # [PC] Initialize prioritized sequence memories D (agent) and D_demo (expert episodes, velocities hidden)
    memory = SequenceReplay(obs_dim, Hd, cfg["buffer_size"], seed, alpha=cfg["per_alpha"])
    demo_mem = SequenceReplay(obs_dim, Hd, 100_000, seed + 1, alpha=cfg["per_alpha"])
    base = gym.make(ENV_ID, **ENV_KWARGS)          # 전문가 = 전체 상태로 움직이는 규칙 정책, 저장은 가린 관측
    for k in range(cfg["demo_episodes"]):
        s_full, _ = base.reset(seed=seed + 20_000 + k)
        while True:
            x, v = float(s_full[0]), float(s_full[1])
            a = (2 if x < -np.pi / 6 else 0) if v == 0.0 else (2 if v > 0 else 0)
            s2_full, r, terminated, truncated, _ = base.step(a)
            demo_mem.store(np.asarray(s_full, np.float32)[OBS_KEEP], a, float(r), np.asarray(s2_full, np.float32)[OBS_KEEP],
                           float(terminated), float(terminated or truncated), np.zeros(Hd), np.zeros(Hd))
            s_full = s2_full
            if terminated or truncated:
                break
    base.close()
    # [PC] total_step ← 0,  policy_update_freq ← C
    total_step, update_cnt = 0, 0
    policy_update_freq = cfg["target_update"]
    # [PC] trial_step ← T
    T = env.spec.max_episode_steps
    # [PC] Set ε_max, ε_min and the ε decay schedule
    eps_start, eps_end, eps_decay = cfg["eps_start"], cfg["eps_end"], cfg["eps_decay_steps"]
    epsilon = eps_start
    T_ = lambda x, dt=torch.float32: torch.as_tensor(x, dtype=dt, device=device)

    def greedy_episode_policy():
        hc = [net.zeros(1, device)]

        @torch.no_grad()
        def act(o):
            q, hc[0] = net(T_(o)[None, None], hc[0])
            return int(q[0, -1].argmax())
        return act

    next_eval = cfg["eval_interval"]
    # [PC] for episode = 1, M do
    for episode in itertools.count(1):
        if total_step >= total_steps:
            break
        # [PC] done ← False
        done, ep_return, ep_len = False, 0.0, 0
        # [PC] Reset the environment, observe o_1, h_0 ← 0   (seed only at the first episode)
        s, _ = env.reset(seed=seed) if episode == 1 else env.reset()
        hc = net.zeros(1, device)
        # [PC] for t = 1, T do   (or while not done)
        for t in range(1, T + 1):
            # [PC] With probability ε a random action, otherwise a_t ← argmax_a Q(o_t, h_{t−1}; θ);  h_t ← LSTM(o_t, h_{t−1})
            h_prev, c_prev = hc[0][0, 0].cpu().numpy(), hc[1][0, 0].cpu().numpy()
            with torch.no_grad():
                q, hc = net(T_(s)[None, None], hc)
            if total_step < warmup or rng.random() < epsilon:
                a = int(rng.integers(n_actions))
            else:
                a = int(q[0, -1].argmax())
            # [PC] Execute a_t in the environment
            s2, r, terminated, truncated, _ = env.step(a)
            # [PC] Observe r_t, o_{t+1} and d_t   (o = s without velocities: partial observation)
            d = float(terminated)
            done = terminated or truncated
            total_step += 1
            ep_return += float(r)
            ep_len += 1
            # [PC] Store (o_t, a_t, r_t, o_{t+1}, d_t, h_{t−1}) in D   (the recurrent state used to act is stored)
            memory.store(s, a, float(r), s2, d, float(done), h_prev, c_prev)
            # [PC] s_t ← s_{t+1}
            s = s2
            # [PC] if it is time to update then
            if memory.n > T_seq + B and total_step >= warmup and total_step % cfg["train_freq"] == 0:
                # [PC] for j = 1, (number of updates) do
                for _ in range(1):
                    # [PC] Take each sequence from D_demo with probability ρ, otherwise from D (both prioritized);
                    from_demo = rng.random(B) < cfg["demo_ratio"]
                    nd = int(from_demo.sum())
                    parts = []
                    for mem, k in ((demo_mem, nd), (memory, B - nd)):
                        if k > 0:
                            i0, idx = mem.sample(k, T_seq, True)
                            parts.append((mem, i0, idx))
                    cat = lambda f: np.concatenate([f(mem, i0, idx) for mem, i0, idx in parts])
                    x = T_(cat(lambda mem, i0, idx: np.concatenate([mem.obs[idx[:, :1]], mem.next_obs[idx]], 1)))
                    act_b = T_(cat(lambda mem, i0, idx: mem.act[idx]), torch.long)
                    rew_b, term_b, end_b = (T_(cat(lambda mem, i0, idx, k=k: getattr(mem, k)[idx])) for k in ("rew", "term", "end"))
                    h0 = T_(cat(lambda mem, i0, idx: mem.h[i0]))[None]  # h ← stored state
                    c0 = T_(cat(lambda mem, i0, idx: mem.c[i0]))[None]
                    hc0 = (h0, c0.contiguous())
                    with torch.no_grad():
                        if m > 0:                                       # burn-in: 상태만 진행
                            _, hc_on = net(x[:, :m], hc0)
                            _, hc_tg = targ(x[:, :m], hc0)
                        else:
                            hc_on = hc_tg = hc0
                    # [PC] Double n-step targets on the remaining L steps:
                    q_on, _ = net(x[:, m:], hc_on)                      # Q(o_t) for t = m … T_seq
                    with torch.no_grad():
                        q_tg, _ = targ(x[:, m:], hc_tg)
                        a_star = q_on.detach().argmax(-1)               # Double: 선택은 online
                        q_next = q_tg.gather(-1, a_star[..., None]).squeeze(-1)[:, 1:]   # Q(o_{t+1}), t = m …
                        r_, te_, en_ = rew_b[:, m:], term_b[:, m:], end_b[:, m:]
                        y = torch.zeros(x.shape[0], L, device=device)
                        for li in range(L):
                            g, gam, live = torch.zeros_like(y[:, 0]), torch.ones_like(y[:, 0]), torch.ones_like(y[:, 0])
                            for k in range(n):
                                j = li + k
                                g += live * gam * r_[:, j]
                                g += live * (1 - te_[:, j]) * en_[:, j] * gam * gamma * q_next[:, j]   # 절단: bootstrap
                                live = live * (1 - en_[:, j])
                                gam = gam * gamma
                            y[:, li] = g + live * gam * q_next[:, li + n - 1]
                        ended_before = torch.cumsum(torch.cat([torch.zeros_like(en_[:, :1]), en_[:, :L - 1]], 1), 1)
                        mask = (ended_before == 0).float()
                    q_sa = q_on[:, :L].gather(-1, act_b[:, m:m + L, None]).squeeze(-1)
                    td = (q_sa - y) * mask
                    loss = F.smooth_l1_loss(q_sa * mask, y * mask, reduction="sum") / mask.sum().clamp(min=1.0)
                    # [PC] Reset gradient dθ ← 0
                    optimizer.zero_grad()
                    # [PC] Take a gradient descent step on Σ_t mask_t (y_t − Q(o_t, a_t; θ))²
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 10.0)
                    optimizer.step()
                    # [PC] p_i ← η max_t |δ_t| + (1 − η) mean_t |δ_t|
                    a_td = td.detach().abs()
                    p = (eta * a_td.max(1).values + (1 - eta) * a_td.sum(1) / mask.sum(1).clamp(min=1.0)).cpu().numpy() + 1e-6
                    k0 = 0
                    for mem, i0, idx in parts:
                        mem.update(i0, p[k0:k0 + len(i0)])
                        k0 += len(i0)
                    update_cnt += 1
                    # [PC] if total_step mod C = 0 then
                    if update_cnt % policy_update_freq == 0:
                        # [PC] θ_targ ← θ   (hard target update)
                        targ.load_state_dict(net.state_dict())
                    # [PC] Decay ε
                    epsilon = eps_start + min(total_step / eps_decay, 1.0) * (eps_end - eps_start)
            if done or total_step >= total_steps:
                break
        rec.episode(total_step, ep_return, ep_len, is_success(terminated, r))
        if total_step >= next_eval:
            rets = []
            for k in range(cfg["eval_episodes"]):             # greedy 평가 (episode마다 순환 상태를 비움)
                e_env, pol = make_env(), greedy_episode_policy()
                o, _ = e_env.reset(seed=seed + 10_000 + k)
                ret = 0.0
                while True:
                    o, r_e, te_e, tr_e, _ = e_env.step(pol(o))
                    ret += float(r_e)
                    if te_e or tr_e:
                        break
                rets.append(ret)
                e_env.close()
            rec.evals.append((total_step, float(np.mean(rets)), 0.0))
            next_eval += cfg["eval_interval"]
    env.close()
    torch.save(net.state_dict(), os.path.join(out_dir, "model.pt"))
    rec.close()


# ======================================================================
# 실행
# ======================================================================
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=None, help="environment step budget (default: CFG['total_steps'])")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="runs")
    args = ap.parse_args()
    out = os.path.join(args.out, NAME, f"seed{args.seed}")
    if os.path.exists(os.path.join(out, "summary.json")):
        print(f"[skip] already finished: {out}")
        print("RL_RUN_END status=skipped")
    else:
        train(args.seed, args.steps or CFG["total_steps"], out, args.device, NAME)


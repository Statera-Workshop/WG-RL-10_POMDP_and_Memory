# -*- coding: utf-8 -*-
"""L06. Decision Transformer  ·  MountainCarContinuous   (단일 파일: 다른 모듈을 import하지 않음)

계보     : -  →  Decision Transformer
바뀐 것   : 반환 조건부 sequence 모델링 (오프라인)
게임     : MountainCarContinuous-v0 
실행     : python MountainCarContinuous/L06_Decision_Transformer.py --seed 10          (예산 --steps = gradient step 수, 결과: runs/Decision_Transformer_MountainCarContinuous/seed<k>/)
읽는 법  : train() 안의 `# [PC] ...` 주석은 아래 의사코드의 같은 줄이다. 의사코드 순서대로 내려간다.
           train() 앞: 공통 도구 → replay memory → 신경망 정의.
규칙     : 학습 목표에는 terminated만 종료로 쓰고 시간 절단(truncated)은 bootstrap한다.
           학습은 고정 데이터셋 D만 쓰고 환경은 평가에만 쓴다. 판정 = 최종 평가 episode의 평균 반환
           (100개 이상이면 reward_threshold 판정). summary.json에 BC 기준선과 정규화 점수를 함께 저장.
생성     : tools/build_single.py   (이 파일을 직접 고치지 말고 생성기를 고친 뒤 다시 만든다)

Pseudocode — Decision Transformer   (◀ = 기준 알고리즘 대비 바뀐 줄, 들여쓰기 1단계 = 공백 4칸)
D ← fixed dataset collected once: episodes of a random policy, a rule policy and the rule policy with noise   ◀
    (no environment interaction is used for learning after this line)
Input  : causal Transformer over the token sequence (R̂_1, s_1, a_1, …, R̂_t, s_t, a_t), context length K
Parameters : α, |B|, K, return scale, target return R_target
Return-to-go R̂_t ← Σ_{t' ≥ t} r_{t'} for every step of every episode in D
for g = 1, G do   (gradient steps on the fixed dataset)   ◀
    Sample |B| segments of K consecutive steps (R̂, s, a, t) from D   (left-padded and masked at episode starts)
    â_t ← head(Transformer(tokens)_{s_t})   (the action is predicted from the state token)
    Update on cross-entropy(â_t, a_t) (discrete) or ‖â_t − a_t‖² (continuous), padded steps masked
    every K steps: run the greedy policy in the environment (evaluation only, not stored)
end for
Run the final policy for the evaluation episodes with R̂_1 = R_target and R̂_{t+1} = R̂_t − r_t; the judgment uses their mean return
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


NAME = "Decision_Transformer_MountainCarContinuous"
ENV_ID = "MountainCarContinuous-v0"
ENV_KWARGS = {}
# 하이퍼파라미터 (total_steps = 환경 step 예산, warm-up 포함)
CFG = dict(
    total_steps=30000, batch_size=64, gamma=0.99, tau=0.005,
    hidden=256, data_episodes=90, noise_sigma=0.5, eval_interval=5000,
    eval_episodes=5, eval_runs=100, bc_steps=10000, lr=0.0001,
    context=20, d_model=128, n_layer=3, n_head=1,
    return_scale=100.0, target_return=95.0,
)

# ======================================================================
# 공통 도구 (의사코드 밖): 환경, 시드, 장치, 성공 판정, 관측 인코더, 기록·판정
# ======================================================================
def make_env():
    return gym.make(ENV_ID, **ENV_KWARGS)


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
# 고정 데이터셋 D (의사코드 D): 무작위 정책 · 규칙 정책 · 잡음 섞은 규칙 정책의 episode를 1/3씩
# ======================================================================
_env = make_env()
DISCRETE = isinstance(_env.action_space, gym.spaces.Discrete)
_env.close()


def rule_action(env, s, t):
    """MountainCarContinuous: 속도 방향으로 최대 가속 (WG-RL-08 v_gt0 규칙, 평균 약 92)."""
    return np.array([1.0 if float(s[1]) > 0 else -1.0], dtype=np.float32)


def behavior_action(kind, env, s, t, rng, cfg):
    """kind 0 = 무작위, 1 = 규칙, 2 = 잡음 섞은 규칙."""
    if kind == 0:
        return env.action_space.sample()
    a = rule_action(env, s, t)
    if kind == 1:
        return a
    if DISCRETE:
        return env.action_space.sample() if rng.random() < cfg["noise_eps"] else a
    return np.clip(a + cfg["noise_sigma"] * rng.standard_normal(a.shape), -1, 1).astype(np.float32)


def collect_dataset(n_episodes, seed, cfg):
    """의사코드 D. 반환: transition 배열 + episode별 (시작 위치, 길이, 반환, 종류)."""
    env = make_env()
    env.action_space.seed(seed + 30_000)
    rng = np.random.default_rng(seed + 30_000)
    obs, act, rew, nxt, done, eps = [], [], [], [], [], []
    for k in range(n_episodes):
        kind = k % 3
        s, _ = env.reset(seed=seed + 30_000 + k)
        start, ret, t = len(obs), 0.0, 0
        while True:
            a = behavior_action(kind, env, s, t, rng, cfg)
            s2, r, terminated, truncated, _ = env.step(a)
            obs.append(s)
            act.append(a)
            rew.append(float(r))
            nxt.append(s2)
            done.append(float(terminated))
            ret += float(r)
            t += 1
            s = s2
            if terminated or truncated:
                break
        eps.append((start, t, ret, kind))
    env.close()
    data = dict(obs=np.asarray(obs), act=np.asarray(act), rew=np.asarray(rew, dtype=np.float32),
                next_obs=np.asarray(nxt), done=np.asarray(done, dtype=np.float32))
    if not DISCRETE:
        data["act"] = data["act"].astype(np.float32).reshape(len(obs), -1)
    return data, eps


# ======================================================================
# 신경망 정의 (의사코드 Input). 연속 관측은 데이터셋 평균·표준편차로 정규화, 행동은 [-1, 1]
# ======================================================================
class DataEncoder(nn.Module):
    def __init__(self, space, data_obs):
        super().__init__()
        self.discrete_obs = isinstance(space, gym.spaces.Discrete)
        if self.discrete_obs:
            self.n = int(space.n)
            self.out_dim = self.n
        else:
            x = torch.as_tensor(data_obs, dtype=torch.float32)
            self.register_buffer("mean", x.mean(0))
            self.register_buffer("std", x.std(0) + 1e-3)
            self.out_dim = int(space.shape[0])

    def forward(self, x):
        if self.discrete_obs:
            return F.one_hot(x.long().view(-1), self.n).float()
        return (x.float() - self.mean) / self.std


def mlp(i, o, h, n_hidden=2):
    layers, d = [], i
    for _ in range(n_hidden):
        layers += [nn.Linear(d, h), nn.ReLU()]
        d = h
    return nn.Sequential(*layers, nn.Linear(d, o))


class QNet(nn.Module):
    """연속 행동: Q(s, a) 스칼라.  이산 행동: Q(s, ·) 벡터."""

    def __init__(self, enc, act_dim, hidden, discrete=False):
        super().__init__()
        self.enc, self.discrete = enc, discrete
        self.body = mlp(enc.out_dim + (0 if discrete else act_dim), act_dim if discrete else 1, hidden)

    def forward(self, x, a=None):
        if self.discrete:
            return self.body(self.enc(x))
        return self.body(torch.cat([self.enc(x), a], dim=-1)).squeeze(-1)


class DecisionTransformer(nn.Module):
    """토큰 (R̂_t, s_t, a_t)를 차례로 넣는 GPT식 인과 Transformer. 행동은 상태 토큰의 출력에서 예측."""

    def __init__(self, enc, act_dim, d_model, n_layer, n_head, max_len, discrete):
        super().__init__()
        self.enc, self.discrete, self.act_dim, self.n_head = enc, discrete, act_dim, n_head
        self.emb_t = nn.Embedding(max_len + 1, d_model)
        self.emb_r = nn.Linear(1, d_model)
        self.emb_s = nn.Linear(enc.out_dim, d_model)
        self.emb_a = nn.Embedding(act_dim, d_model) if discrete else nn.Linear(act_dim, d_model)
        self.ln = nn.LayerNorm(d_model)
        layer = nn.TransformerEncoderLayer(d_model, n_head, 4 * d_model, dropout=0.1, batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(layer, n_layer, enable_nested_tensor=False)
        self.head = nn.Linear(d_model, act_dim)

    def forward(self, rtg, obs, act, ts, pad):
        """rtg (B,K,1), obs (B,K,...), act (B,K[,A]), ts (B,K), pad (B,K) True = 빈 칸. 반환: (B,K,A)."""
        B, K = ts.shape
        e_t = self.emb_t(ts)
        e_s = self.emb_s(self.enc(obs.reshape(B * K, *obs.shape[2:])).view(B, K, -1)) + e_t
        e_r = self.emb_r(rtg) + e_t
        e_a = (self.emb_a(act.long()) if self.discrete else self.emb_a(act)) + e_t
        x = self.ln(torch.stack([e_r, e_s, e_a], dim=2).reshape(B, 3 * K, -1))
        L = 3 * K
        causal = torch.triu(torch.ones(L, L, dtype=torch.bool, device=x.device), 1)
        blocked = causal[None] | pad.repeat_interleave(3, dim=1)[:, None, :]          # 빈 칸 key는 가림
        blocked = blocked & ~torch.eye(L, dtype=torch.bool, device=x.device)[None]     # 자기 자신은 허용 (NaN 방지)
        h = self.tf(x, mask=blocked.repeat_interleave(self.n_head, dim=0))
        out = self.head(h.reshape(B, K, 3, -1)[:, :, 1])
        return out if self.discrete else torch.tanh(out)


class OfflineRecorder(Recorder):
    """summary.json에 관문 값(데이터 수집 정책·BC 기준선·정규화 점수)을 더한다."""
    extra = {}

    def close(self):
        import contextlib
        import io
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            super().close()
        path = os.path.join(self.out_dir, "summary.json")
        with open(path, encoding="utf-8") as f:
            summary = json.load(f)
        summary.update(self.extra)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        print("[offline] " + ", ".join(f"{k}={v}" for k, v in self.extra.items()), flush=True)
        print(buf.getvalue(), end="", flush=True)


# ======================================================================
# train(): 의사코드 순서 (예산 total_steps = gradient step 수, 환경 step이 아님)
# ======================================================================
def train(seed, total_steps, out_dir, device, name):
    cfg = dict(CFG)
    quick = total_steps <= 5000
    if quick:                                     # 의사코드 밖: smoke 등 짧은 실행은 데이터·평가를 줄인다
        cfg.update(data_episodes=6, eval_runs=2, eval_episodes=1, bc_steps=200, vae_steps=200, eval_interval=1000)
        print("[quick] small budget: dataset, BC baseline and evaluation are reduced", flush=True)
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    env = make_env()
    device = pick_device(device)
    rec = OfflineRecorder(out_dir, name, seed)
    B, gamma, tau = cfg["batch_size"], cfg["gamma"], cfg.get("tau", 0.005)
    act_dim = int(env.action_space.n) if DISCRETE else int(env.action_space.shape[0])

    # [PC] D ← fixed dataset collected once: episodes of a random policy, a rule policy and the rule policy with noise
    data, eps = collect_dataset(cfg["data_episodes"], seed, cfg)
    N = len(data["rew"])
    kind_ret = [float(np.mean([e[2] for e in eps if e[3] == k])) for k in range(3)]
    print(f"[data] transitions={N} episodes={len(eps)} return random={kind_ret[0]:.2f} rule={kind_ret[1]:.2f} "
          f"noisy={kind_ret[2]:.2f} mean={np.mean([e[2] for e in eps]):.2f}", flush=True)
    T = {k: to_t(v, device, torch.long if (k == "act" and DISCRETE) or (k in ("obs", "next_obs") and v.dtype.kind == "i")
                 else torch.float32) for k, v in data.items()}

    def batch(n=B):
        i = torch.as_tensor(rng.integers(0, N, size=n), device=device)
        return T["obs"][i], T["act"][i], T["rew"][i], T["next_obs"][i], T["done"][i]

    def soft(net, targ):
        with torch.no_grad():
            for p, pt in zip(net.parameters(), targ.parameters()):
                pt.mul_(1 - tau).add_(tau * p)

    def copy_of(net):
        import copy
        t = copy.deepcopy(net)
        for p in t.parameters():
            p.requires_grad_(False)
        return t

    enc = DataEncoder(env.observation_space, data["obs"]).to(device)
    H = cfg["hidden"]
    # [PC] Input  : causal Transformer over the token sequence (R̂_1, s_1, a_1, …, R̂_t, s_t, a_t), context length K
    K, scale = cfg["context"], cfg["return_scale"]
    max_len = int(env.spec.max_episode_steps)
    model = DecisionTransformer(enc, act_dim, cfg["d_model"], cfg["n_layer"], cfg["n_head"], max_len, DISCRETE).to(device)
    # [PC] Parameters : α, |B|, K, return scale, target return R_target
    opt = optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    r_target = cfg["target_return"]
    # [PC] Return-to-go R̂_t ← Σ_{t' ≥ t} r_{t'} for every step of every episode in D
    rtg = np.zeros(N, dtype=np.float32)
    ts = np.zeros(N, dtype=np.int64)
    for start, length, _, _ in eps:
        r = data["rew"][start:start + length]
        rtg[start:start + length] = np.cumsum(r[::-1])[::-1]
        ts[start:start + length] = np.arange(length)
    T["rtg"], T["ts"] = to_t(rtg / scale, device), to_t(ts, device, torch.long)
    ep_start = np.concatenate([[e[0]] * e[1] for e in eps]).astype(np.int64)

    def segments(n):
        """끝 위치 j를 뽑아 [j-K+1, j] 구간. episode 시작 앞은 왼쪽 padding."""
        j = rng.integers(0, N, size=n)
        idx = j[:, None] + np.arange(-K + 1, 1)[None, :]
        pad = idx < ep_start[j][:, None]
        idx = torch.as_tensor(np.where(pad, j[:, None], idx), device=device)
        pad = torch.as_tensor(pad, device=device)
        return T["rtg"][idx].unsqueeze(-1), T["obs"][idx], T["act"][idx], T["ts"][idx], pad

    def make_dt_policy():
        """상태를 가진 정책: 최근 K step의 (R̂, s, a, t)를 들고 다닌다."""
        hist = dict(r=[], s=[], a=[], t=[])
        state = dict(R=r_target / scale, last_r=None)

        @torch.no_grad()
        def act(s, r_prev=None):
            if r_prev is not None:
                state["R"] -= r_prev / scale
            hist["r"].append(state["R"])
            hist["s"].append(s)
            hist["a"].append(0 if DISCRETE else np.zeros(act_dim, dtype=np.float32))
            hist["t"].append(min(len(hist["t"]), max_len))
            sl = slice(-K, None)
            r_ = to_t(hist["r"][sl], device).view(1, -1, 1)
            s_ = to_t(np.asarray(hist["s"][sl]), device, torch.long if enc.discrete_obs else torch.float32).unsqueeze(0)
            a_ = to_t(np.asarray(hist["a"][sl]), device, torch.long if DISCRETE else torch.float32).unsqueeze(0)
            t_ = to_t(hist["t"][sl], device, torch.long).unsqueeze(0)
            out = model(r_, s_, a_, t_, torch.zeros_like(t_, dtype=torch.bool))[0, -1]
            a = int(out.argmax()) if DISCRETE else out.cpu().numpy().astype(np.float32)
            hist["a"][-1] = a
            return a
        return act

    def run_episodes(make_policy, n, start_seed, label=False):
        """정책 실행 (평가만, 데이터에 넣지 않음). make_policy()는 episode마다 새 정책(DT는 상태가 있음)."""
        rets, total = [], 0
        for k in range(n):
            pol = make_policy()
            s, _ = env.reset(seed=start_seed + k)
            ret, length, r = 0.0, 0, None
            while True:
                a = pol(s, r) if method_is_dt else pol(s)
                s, r, terminated, truncated, _ = env.step(a)
                ret += float(r)
                length += 1
                total += 1
                if terminated or truncated:
                    break
            rets.append(ret)
            if label:
                rec.episode(total, ret, length, is_success(terminated, r))
        return float(np.mean(rets))
    method_is_dt = True
    make_policy = make_dt_policy

    t0 = time.time()
    # [PC] for g = 1, G do   (gradient steps on the fixed dataset)
    for g in range(1, total_steps + 1):
        # [PC] Sample |B| segments of K consecutive steps (R̂, s, a, t) from D   (left-padded and masked at episode starts)
        r_, s_, a_, t_, pad = segments(B)
        # [PC] â_t ← head(Transformer(tokens)_{s_t})   (the action is predicted from the state token)
        out = model(r_, s_, a_, t_, pad)
        # [PC] Update on cross-entropy(â_t, a_t) (discrete) or ‖â_t − a_t‖² (continuous), padded steps masked
        keep = (~pad).float()
        if DISCRETE:
            loss = (F.cross_entropy(out.reshape(-1, act_dim), a_.reshape(-1), reduction="none") * keep.reshape(-1)).sum() / keep.sum()
        else:
            loss = (((out - a_) ** 2).sum(-1) * keep).sum() / keep.sum()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.25)
        opt.step()
        info = f"loss={loss.detach().item():.4f}"
        if g % cfg["eval_interval"] == 0 or g == total_steps:
            # [PC] every K steps: run the greedy policy in the environment (evaluation only, not stored)
            ev = run_episodes(make_policy, cfg["eval_episodes"], seed + 10_000)
            rec.evals.append((g, ev, 0.0))
            print(f"[g {g}] eval_return={ev:.2f} {info} ({time.time() - t0:.0f}s)", flush=True)

    # [PC] Run the final policy for the evaluation episodes with R̂_1 = R_target and R̂_{t+1} = R̂_t − r_t; the judgment uses their mean return
    final = run_episodes(make_policy, cfg["eval_runs"], seed + 10_000, label=True)

    # 의사코드 밖: 관문용 BC 기준선 (같은 데이터셋 D 전체를 지도 학습, 같은 평가 시드)
    bc = mlp(enc.out_dim, act_dim, H).to(device)
    opt_b = optim.Adam(bc.parameters(), lr=1e-3)
    for _ in range(cfg["bc_steps"]):
        s, a, _, _, _ = batch()
        out = bc(enc(s))
        loss_b = F.cross_entropy(out, a) if DISCRETE else ((torch.tanh(out) - a) ** 2).sum(-1).mean()
        opt_b.zero_grad()
        loss_b.backward()
        opt_b.step()

    @torch.no_grad()
    def bc_policy(s, r_prev=None):
        out = bc(enc(to_t([s], device)))[0]
        return int(out.argmax()) if DISCRETE else torch.tanh(out).cpu().numpy()
    bc_ret = run_episodes(lambda: bc_policy, cfg["eval_runs"], seed + 10_000)
    norm = lambda x: round(100.0 * (x - kind_ret[0]) / (kind_ret[1] - kind_ret[0]), 2) if kind_ret[1] != kind_ret[0] else None
    rec.extra = dict(data_transitions=N, random_return=round(kind_ret[0], 3), rule_return=round(kind_ret[1], 3),
                     noisy_return=round(kind_ret[2], 3), data_return=round(float(np.mean([e[2] for e in eps])), 3),
                     offline_return=round(final, 3), bc_return=round(bc_ret, 3),
                     normalized=norm(final), bc_normalized=norm(bc_ret))
    env.close()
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


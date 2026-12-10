# WG-RL-10 POMDP_and_Memory

> Reinforcement-learning working group (Statera-Workshop) · Book: Vol30 Ch07 · Environments: CartPoleNoVelocity, MountainCar, MountainCarContinuous, MountainCarNoVelocity

POMDP baselines, recurrent value functions, R2D2/R2D3, sequence models.

Model information in this README is generated from the working-group model list (Excel); each pseudocode block is copied from the header of its code file.

## Models

| ID | Algorithm | Parent → change | Code (one file per environment) | Status | WikiDocs | Book |
|---|---|---|---|---|---|---|
| L01 | POMDP DQN | E04 → DQN with velocities hidden (failure baseline) | [CartPoleNoVelocity](CartPoleNoVelocity/L01_POMDP_DQN.py)<br>[MountainCarNoVelocity](MountainCarNoVelocity/L01_POMDP_DQN.py) | Done | L-02 | V30 07_01 |
| L02 | DRQN | L01 → LSTM over the observation history | [CartPoleNoVelocity](CartPoleNoVelocity/L02_DRQN.py)<br>[MountainCarNoVelocity](MountainCarNoVelocity/L02_DRQN.py) | Done | L-03, M-01 | V30 07_01 |
| L03 | DRQN with Frame Stack | L02 → stacked recent frames | [CartPoleNoVelocity](CartPoleNoVelocity/L03_DRQN_Stack.py)<br>[MountainCarNoVelocity](MountainCarNoVelocity/L03_DRQN_Stack.py) | Done | L-04 | V30 07_01 |
| L04 | DRQN with Stored State | L02 → hidden state stored in replay | [CartPoleNoVelocity](CartPoleNoVelocity/L04_DRQN_Stored_State.py)<br>[MountainCarNoVelocity](MountainCarNoVelocity/L04_DRQN_Stored_State.py) | Done | L-05 | V30 07_01 |
| L05 | R2D2 | L04 + M05 → stored state + burn-in + distributed PER | [CartPoleNoVelocity](CartPoleNoVelocity/L05_R2D2.py)<br>[MountainCarNoVelocity](MountainCarNoVelocity/L05_R2D2.py) | Done | L-06, M-06 | V30 07_02 |
| M05 | R2D3 | L05 + H16 → R2D2 + demonstration replay | [MountainCarNoVelocity](MountainCarNoVelocity/M05_R2D3.py) | Done | M-06 | V30 07_02 |
| L06 | Decision Transformer | - → return-conditioned sequence modeling | [MountainCar](MountainCar/L06_Decision_Transformer.py)<br>[MountainCarContinuous](MountainCarContinuous/L06_Decision_Transformer.py) | Planned |  | V30 07_05 |
| L07 | GTrXL | F08 → gated Transformer-XL memory with PPO | planned: MountainCar, CartPole | Planned |  | V30 07_05 |
| L08 | POMCP | M08 → particle-belief MCTS | planned: FrozenLake | Optional |  | V30 07_04 |

7 of 9 models have code.

## Results (report seeds 10-14)

| Run | Seeds | Solved | Mean solved episode | Final 100-episode mean | Other metrics (mean) |
|---|---|---|---|---|---|
| DRQN_CartPoleNoVelocity | 5 | 0/5 | - | 194.894 | - |
| DRQN_MountainCarNoVelocity | 5 | 0/5 | - | -198.232 | - |
| DRQN_Stack_CartPoleNoVelocity | 5 | 1/5 | 737 | 120.980 | - |
| DRQN_Stack_MountainCarNoVelocity | 5 | 0/5 | - | -193.190 | - |
| DRQN_Stored_State_CartPoleNoVelocity | 5 | 0/5 | - | 169.200 | - |
| DRQN_Stored_State_MountainCarNoVelocity | 5 | 0/5 | - | -186.560 | - |
| POMDP_DQN_CartPoleNoVelocity | 5 | 0/5 | - | 41.812 | - |
| POMDP_DQN_MountainCarNoVelocity | 5 | 0/5 | - | -200.000 | - |
| R2D2_CartPoleNoVelocity | 5 | 0/5 | - | 406.580 | - |
| R2D2_MountainCarNoVelocity | 5 | 1/5 | 2176 | -142.714 | - |
| R2D3_MountainCarNoVelocity | 5 | 1/5 | 2253 | -118.920 | - |

Source: results/summary.csv; curves: results/curves/

## How to run (Windows 10, Anaconda Prompt)

```
conda activate rl
cd WG-RL-10_POMDP_and_Memory
python <Environment>\<ID>_<Algorithm>.py --seed 10
```

Each run writes `runs/<Algorithm>_<Environment>/seed<k>/` (`summary.json`, a CSV log, `curve.png`). A finished run is skipped when started again.

## Code conventions

- One file per algorithm and environment; no imports from other project modules.
- `# [PC] ...` comments inside `train()` are the matching pseudocode lines, in pseudocode order.
- Only `terminated` ends the bootstrap target; time-limit truncation (`truncated`) bootstraps. The seed is given at the first reset only.
- Judgment: 100-episode moving average of training returns >= the Gymnasium `reward_threshold` (FrozenLake uses `is_slippery=False`).
- The files are generated from shared blocks by `tools/build_single.py` in WG-RL-13; edit the generator, not the files.

## Pseudocode

One indentation level = 4 spaces; ◀ marks a line changed relative to the parent algorithm.

### L01 POMDP DQN

Parent: E04 · Change: DQN with velocities hidden (failure baseline)

```text
Input  : Q-network Q(o, a; θ) on partial observations o (velocities hidden)   ◀
Target : Q(s, a; θ_targ),  θ_targ ← θ
Parameters : learning rate α, discount γ, batch size |B|
Initialize replay memory D to capacity N
total_step ← 0,  policy_update_freq ← C
trial_step ← T
Set ε_max, ε_min and the ε decay schedule
for episode = 1, M do
    done ← False
    Reset the environment and observe s_1   (seed only at the first episode)
    for t = 1, T do   (or while not done)
        With probability ε select a random action a_t, otherwise a_t ← argmax_a Q(s_t, a; θ)
        Execute a_t in the environment
        Observe r_t, o_{t+1} and d_t   (o = s without velocities: partial observation)   ◀
        Store (s_t, a_t, r_t, s_{t+1}, d_t) in D
        s_t ← s_{t+1}
        if it is time to update then
            for j = 1, (number of updates) do
                Sample a random minibatch B = {(s, a, r, s', d)} from D
                y ← r + γ (1 − d) max_a' Q(s', a'; θ_targ)
                Reset gradient dθ ← 0
                Take a gradient descent step on (y − Q(s, a; θ))²
                if total_step mod C = 0 then
                    θ_targ ← θ   (hard target update)
                Decay ε
            end for
        end if
    end for
end for
```

### L02 DRQN

Parent: L01 · Change: LSTM over the observation history

```text
Input  : recurrent Q-network Q(o_t, h_{t−1}; θ) with an LSTM state h, velocities hidden   ◀
Target : Q(s, a; θ_targ),  θ_targ ← θ
Parameters : α, γ, sequence length L, batch of sequences |B|   ◀
Initialize a sequence replay memory D (consecutive steps of whole episodes)   ◀
total_step ← 0,  policy_update_freq ← C
trial_step ← T
Set ε_max, ε_min and the ε decay schedule
for episode = 1, M do
    done ← False
    Reset the environment, observe o_1, h_0 ← 0   (seed only at the first episode)   ◀
    for t = 1, T do   (or while not done)
        With probability ε a random action, otherwise a_t ← argmax_a Q(o_t, h_{t−1}; θ);  h_t ← LSTM(o_t, h_{t−1})   ◀
        Execute a_t in the environment
        Observe r_t, o_{t+1} and d_t   (o = s without velocities: partial observation)
        Store (o_t, a_t, r_t, o_{t+1}, d_t) in D   ◀
        s_t ← s_{t+1}
        if it is time to update then
            for j = 1, (number of updates) do
                Sample |B| sequences of length L starting at random steps;  h ← 0 at the start of every sequence   ◀
                Unroll both networks over each sequence;  y_t ← r_t + γ (1 − d_t) max_a Q(o_{t+1}, a; θ_targ)   (steps after an episode end are masked)   ◀
                Reset gradient dθ ← 0
                Take a gradient descent step on Σ_t mask_t (y_t − Q(o_t, a_t; θ))²   ◀
                if total_step mod C = 0 then
                    θ_targ ← θ   (hard target update)
                Decay ε
            end for
        end if
    end for
end for
```

### L03 DRQN with Frame Stack

Parent: L02 · Change: stacked recent frames

```text
Input  : Q-network Q(x_t, a; θ) on the stack x_t = (o_{t−k+1}, …, o_t) of the last k observations   ◀
Target : Q(s, a; θ_targ),  θ_targ ← θ
Parameters : learning rate α, discount γ, batch size |B|
Initialize replay memory D to capacity N
total_step ← 0,  policy_update_freq ← C
trial_step ← T
Set ε_max, ε_min and the ε decay schedule
for episode = 1, M do
    done ← False
    Reset the environment and observe s_1   (seed only at the first episode)
    for t = 1, T do   (or while not done)
        With probability ε select a random action a_t, otherwise a_t ← argmax_a Q(s_t, a; θ)
        Execute a_t in the environment
        Observe r_t, o_{t+1} and d_t   (o = s without velocities: partial observation)
        Store (s_t, a_t, r_t, s_{t+1}, d_t) in D
        s_t ← s_{t+1}
        if it is time to update then
            for j = 1, (number of updates) do
                Sample a random minibatch B = {(s, a, r, s', d)} from D
                y ← r + γ (1 − d) max_a' Q(s', a'; θ_targ)
                Reset gradient dθ ← 0
                Take a gradient descent step on (y − Q(s, a; θ))²
                if total_step mod C = 0 then
                    θ_targ ← θ   (hard target update)
                Decay ε
            end for
        end if
    end for
end for
```

### L04 DRQN with Stored State

Parent: L02 · Change: hidden state stored in replay

```text
Input  : recurrent Q-network Q(o_t, h_{t−1}; θ) with an LSTM state h, velocities hidden
Target : Q(s, a; θ_targ),  θ_targ ← θ
Parameters : α, γ, sequence length L, batch of sequences |B|
Initialize a sequence replay memory D (consecutive steps of whole episodes)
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
        Store (o_t, a_t, r_t, o_{t+1}, d_t, h_{t−1}) in D   (the recurrent state used to act is stored)   ◀
        s_t ← s_{t+1}
        if it is time to update then
            for j = 1, (number of updates) do
                Sample |B| sequences of length L;  h ← the stored state of the first step of each sequence   ◀
                Unroll both networks over each sequence;  y_t ← r_t + γ (1 − d_t) max_a Q(o_{t+1}, a; θ_targ)   (steps after an episode end are masked)
                Reset gradient dθ ← 0
                Take a gradient descent step on Σ_t mask_t (y_t − Q(o_t, a_t; θ))²
                if total_step mod C = 0 then
                    θ_targ ← θ   (hard target update)
                Decay ε
            end for
        end if
    end for
end for
```

### L05 R2D2

Parent: L04 + M05 · Change: stored state + burn-in + distributed PER

```text
Input  : recurrent Q-network Q(o_t, h_{t−1}; θ) with an LSTM state h, velocities hidden
Target : Q(s, a; θ_targ),  θ_targ ← θ
Parameters : α, γ, sequence length L, burn-in m, n-step n, priority exponent α_p, mixing η, |B|   (single actor)   ◀
Initialize a prioritized sequence replay memory D   ◀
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
                Sample sequences with P(i) ∝ p_i^α_p;  h ← stored state;  run the first m steps (burn-in) without gradient   ◀
                Double n-step targets on the remaining L steps:   ◀
                    y_t ← Σ_{k<n} γ^k r_{t+k} + γ^n Q(o_{t+n}, argmax_a Q(o_{t+n}, a; θ); θ_targ)   (cut at episode ends)
                Reset gradient dθ ← 0
                Take a gradient descent step on Σ_t mask_t (y_t − Q(o_t, a_t; θ))²
                p_i ← η max_t |δ_t| + (1 − η) mean_t |δ_t|   ◀
                if total_step mod C = 0 then
                    θ_targ ← θ   (hard target update)
                Decay ε
            end for
        end if
    end for
end for
```

### M05 R2D3

Parent: L05 + H16 · Change: R2D2 + demonstration replay

```text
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
```

### L06 Decision Transformer

Parent: - · Change: return-conditioned sequence modeling

```text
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
```

## Sources

- Table of contents: WikiDocs 7888 (Deep Learning Bible, reinforcement learning)
- Model list: RL_Model_List.xlsx

## License

MIT (see LICENSE).

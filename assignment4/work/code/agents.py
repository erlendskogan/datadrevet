"""Tabular Q-learning and PPO (actor-critic, clipped objective) for MiniMsPacMan.

Both agents expose
    act(obs, info, explore: bool) -> action
    action_scores(obs, info) -> np.ndarray (Q-values for Q-learning, action probabilities for PPO)
    observe(obs, info, action, reward, next_obs, next_info, terminated, truncated)   # learning step
    freeze() / unfreeze()   # evaluation never calls observe(); freeze() additionally guards against it
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn

from mazeenv import N_ACTIONS, N_FEATURES

torch.set_num_threads(1)


# ---------------------------------------------------------------- Q-learning
class EpsilonSchedule:
    """kind: 'linear' (start -> end over frac*budget), 'exp' (end + (start-end)*exp(-t/tau), tau=frac*budget/5),
    'const' (always `end`)."""

    def __init__(self, kind="linear", start=1.0, end=0.05, frac=0.5, budget=100_000):
        self.kind, self.start, self.end, self.frac, self.budget = kind, start, end, frac, budget

    def __call__(self, t):
        if self.kind == "const":
            return self.end
        horizon = max(1.0, self.frac * self.budget)
        if self.kind == "linear":
            return self.end + (self.start - self.end) * max(0.0, 1.0 - t / horizon)
        if self.kind == "exp":
            return self.end + (self.start - self.end) * math.exp(-5.0 * t / horizon)
        raise ValueError(self.kind)


class QLearningAgent:
    name = "qlearning"

    def __init__(self, n_states, gamma=0.99, alpha=0.1, eps_kind="linear", eps_start=1.0, eps_end=0.05,
                 eps_frac=0.5, budget=100_000, q_init=0.0, state_key="state_id", double=False, seed=0):
        self.gamma, self.alpha = gamma, alpha
        self.eps = EpsilonSchedule(eps_kind, eps_start, eps_end, eps_frac, budget)
        self.state_key = state_key            # 'state_id' (table index) or 'features' (hash of the feature vector)
        self.double = double                  # Double Q-learning (van Hasselt 2010): two tables, decoupled max
        if double:
            assert state_key == "state_id"
            self.QA = np.full((n_states, N_ACTIONS), q_init, dtype=np.float64)
            self.QB = np.full((n_states, N_ACTIONS), q_init, dtype=np.float64)
        self.q_init = q_init
        if state_key == "state_id":
            self.Q = np.full((n_states, N_ACTIONS), q_init, dtype=np.float64)
            self.N = np.zeros((n_states, N_ACTIONS), dtype=np.int64)   # update counts per state-action
        else:
            self.Q = {}
        self.visits = 0
        self.t = 0
        self.rng = np.random.default_rng(seed)
        self.frozen = False

    def _key(self, obs, info):
        return info["state_id"] if self.state_key == "state_id" else obs.tobytes()

    def _row(self, key, create=False):
        if self.state_key == "state_id":
            return self.Q[key]
        row = self.Q.get(key)
        if row is None:
            row = np.full(N_ACTIONS, self.q_init, dtype=np.float64)
            if create:
                self.Q[key] = row
        return row

    def action_scores(self, obs, info):
        if self.double:
            k = self._key(obs, info)
            return 0.5 * (self.QA[k] + self.QB[k])
        return self._row(self._key(obs, info)).copy()

    def greedy(self, q, rng):
        best = np.flatnonzero(q == q.max())
        return int(best[rng.integers(len(best))]) if len(best) > 1 else int(best[0])

    def act(self, obs, info, explore=True, rng=None):
        rng = self.rng if rng is None else rng
        if explore and rng.random() < self.eps(self.t):
            return int(rng.integers(N_ACTIONS))
        return self.greedy(self.action_scores(obs, info), rng)

    def observe(self, obs, info, a, r, obs2, info2, terminated, truncated):
        assert not self.frozen
        k, k2 = self._key(obs, info), self._key(obs2, info2)
        if self.double:
            U, E = (self.QA, self.QB) if self.rng.random() < 0.5 else (self.QB, self.QA)
            target = r if terminated else r + self.gamma * E[k2][int(np.argmax(U[k2]))]
            U[k, a] += self.alpha * (target - U[k, a])
            self.Q[k] = 0.5 * (self.QA[k] + self.QB[k])
            self.N[k, a] += 1
            self.t += 1
            return
        row = self._row(k, create=True)
        target = r if terminated else r + self.gamma * self._row(k2).max()
        row[a] += self.alpha * (target - row[a])
        if self.state_key == "state_id":
            self.N[k, a] += 1
        self.t += 1

    def freeze(self):
        self.frozen = True

    def unfreeze(self):
        self.frozen = False

    def state_dict(self):
        if self.state_key == "state_id":
            return {"Q": self.Q, "N": self.N}
        return {"Q_keys": list(self.Q.keys()), "Q_vals": np.array(list(self.Q.values()))}


# ---------------------------------------------------------------- PPO
class ActorCritic(nn.Module):
    def __init__(self, n_in, hidden=64):
        super().__init__()

        def mlp(n_out, gain):
            layers = [nn.Linear(n_in, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, n_out)]
            for m in layers:
                if isinstance(m, nn.Linear):
                    nn.init.orthogonal_(m.weight, math.sqrt(2))
                    nn.init.zeros_(m.bias)
            nn.init.orthogonal_(layers[-1].weight, gain)
            return nn.Sequential(*layers)

        self.pi = mlp(N_ACTIONS, 0.01)
        self.v = mlp(1, 1.0)

    def forward(self, x):
        return self.pi(x), self.v(x).squeeze(-1)


class PPOAgent:
    name = "ppo"

    def __init__(self, n_states, gamma=0.99, lr=3e-4, ent_coef=0.01, n_epochs=10, n_steps=1024,
                 batch_size=64, clip=0.2, gae_lambda=0.95, vf_coef=0.5, max_grad_norm=0.5, hidden=64,
                 obs_kind="features", budget=100_000, ent_off_at=None, seed=0):
        self.gamma, self.lam, self.clip = gamma, gae_lambda, clip
        self.ent_coef, self.vf_coef, self.max_grad_norm = ent_coef, vf_coef, max_grad_norm
        self.ent_off_at = ent_off_at          # optional: entropy bonus switched off after this many interactions
        self.n_epochs, self.n_steps, self.batch_size = n_epochs, n_steps, batch_size
        self.obs_kind, self.n_states = obs_kind, n_states
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        n_in = N_FEATURES if obs_kind == "features" else n_states
        self.net = ActorCritic(n_in, hidden)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr, eps=1e-5)
        self.buf = []
        self.t = 0
        self.n_updates = 0
        self.frozen = False
        self.last_update_stats = {}

    def _x(self, obs, info):
        if self.obs_kind == "features":
            return torch.as_tensor(obs, dtype=torch.float32)
        x = torch.zeros(self.n_states)
        x[info["state_id"]] = 1.0
        return x

    @torch.no_grad()
    def action_scores(self, obs, info):
        logits, _ = self.net(self._x(obs, info))
        return torch.softmax(logits, -1).numpy().astype(np.float64)

    @torch.no_grad()
    def value(self, obs, info):
        return float(self.net(self._x(obs, info))[1])

    def act(self, obs, info, explore=True, rng=None):
        """explore=True: sample from the policy (training, or 'sampled' evaluation). False: highest probability."""
        rng = self.rng if rng is None else rng
        p = self.action_scores(obs, info)
        if explore:
            return int(rng.choice(N_ACTIONS, p=p / p.sum()))
        return int(np.argmax(p))

    def observe(self, obs, info, a, r, obs2, info2, terminated, truncated):
        assert not self.frozen
        x = self._x(obs, info)
        with torch.no_grad():
            logits, v = self.net(x)
            logp = torch.log_softmax(logits, -1)[a].item()
        if truncated and not terminated:          # time limit: bootstrap from the final state
            r = r + self.gamma * self.value(obs2, info2)
        self.buf.append((x, a, logp, float(v), r, terminated or truncated, obs2, info2))
        self.t += 1
        if len(self.buf) >= self.n_steps:
            self._update()

    def _update(self):
        xs = torch.stack([b[0] for b in self.buf])
        acts = torch.tensor([b[1] for b in self.buf])
        old_logp = torch.tensor([b[2] for b in self.buf])
        vals = np.array([b[3] for b in self.buf])
        rews = np.array([b[4] for b in self.buf])
        dones = np.array([b[5] for b in self.buf])
        last_v = 0.0 if dones[-1] else self.value(self.buf[-1][6], self.buf[-1][7])
        adv = np.zeros(len(self.buf))
        gae = 0.0
        for t in reversed(range(len(self.buf))):
            nv = last_v if t == len(self.buf) - 1 else vals[t + 1]
            nonterm = 0.0 if dones[t] else 1.0
            delta = rews[t] + self.gamma * nv * nonterm - vals[t]
            gae = delta + self.gamma * self.lam * nonterm * gae
            adv[t] = gae
        ret = torch.tensor(adv + vals, dtype=torch.float32)
        adv = torch.tensor(adv, dtype=torch.float32)
        n = len(self.buf)
        clipfracs, kls, ents = [], [], []
        ent_coef = 0.0 if (self.ent_off_at is not None and self.t >= self.ent_off_at) else self.ent_coef
        for _ in range(self.n_epochs):
            perm = torch.from_numpy(self.rng.permutation(n))
            for i in range(0, n, self.batch_size):
                idx = perm[i:i + self.batch_size]
                logits, v = self.net(xs[idx])
                logp_all = torch.log_softmax(logits, -1)
                logp = logp_all.gather(1, acts[idx, None]).squeeze(1)
                ratio = torch.exp(logp - old_logp[idx])
                a = adv[idx]
                a = (a - a.mean()) / (a.std() + 1e-8) if len(idx) > 1 else a
                pg = -torch.min(ratio * a, torch.clamp(ratio, 1 - self.clip, 1 + self.clip) * a).mean()
                vloss = 0.5 * ((v - ret[idx]) ** 2).mean()
                ent = -(logp_all.exp() * logp_all).sum(-1).mean()
                loss = pg + self.vf_coef * vloss - ent_coef * ent
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), self.max_grad_norm)
                self.opt.step()
                with torch.no_grad():
                    clipfracs.append(((ratio - 1).abs() > self.clip).float().mean().item())
                    kls.append((old_logp[idx] - logp).mean().item())
                    ents.append(ent.item())
        self.buf = []
        self.n_updates += 1
        self.last_update_stats = {"clipfrac": float(np.mean(clipfracs)), "approx_kl": float(np.mean(kls)),
                                  "entropy": float(np.mean(ents))}

    def freeze(self):
        self.frozen = True

    def unfreeze(self):
        self.frozen = False

    def state_dict(self):
        return {k: v.numpy() for k, v in self.net.state_dict().items()}


def make_agent(algo, n_states, budget, seed, **cfg):
    if algo == "qlearning":
        return QLearningAgent(n_states, budget=budget, seed=seed, **cfg)
    if algo == "ppo":
        return PPOAgent(n_states, budget=budget, seed=seed, **cfg)
    raise ValueError(algo)

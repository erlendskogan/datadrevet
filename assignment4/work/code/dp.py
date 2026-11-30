"""Value iteration on the known MiniMsPacMan model.

Used only to calibrate the environment and to give an optimal reference line; no agent uses it.
The episode time limit is ignored here (it almost never binds for good policies).
"""
from __future__ import annotations

import numpy as np

from mazeenv import N_ACTIONS, MazeEnv


def transition_table(env: MazeEnv):
    """For every non-terminal (pos, phase) and action: list of (prob, reward, next_key or None, outcome)."""
    free = [(r, c) for r in range(env.H) for c in range(env.W) if not env.wall[r, c] and (r, c) != env.goal]
    keys = [(p, ph) for p in free for ph in range(env.period) if p not in env.ghost_cells(ph)]
    table = {}
    for (p, ph) in keys:
        rows = []
        for a in range(N_ACTIONS):
            outs = []
            for e in range(N_ACTIONS):
                pr = (1 - env.slip) if e == a else env.slip / (N_ACTIONS - 1)
                if pr == 0:
                    continue
                np_, nph, o = env.transition(p, ph, e)
                r = env.step_penalty + (1.0 if o == "success" else 0.0)
                outs.append((pr, r, None if o else (np_, nph), o))
            rows.append(outs)
        table[(p, ph)] = rows
    return table


def value_iteration(env: MazeEnv, gamma: float = 0.99, tol: float = 1e-10):
    table = transition_table(env)
    V = {k: 0.0 for k in table}

    def qvals(k):
        return [sum(pr * (r + (gamma * V[nk] if nk is not None else 0.0)) for pr, r, nk, _ in outs)
                for outs in table[k]]

    while True:
        delta = 0.0
        for k in table:
            v = max(qvals(k))
            delta = max(delta, abs(v - V[k]))
            V[k] = v
        if delta < tol:
            break
    Q = {k: np.array(qvals(k)) for k in table}
    return V, Q


def success_probability(env: MazeEnv, policy: dict, tol: float = 1e-12):
    """Exact probability of eventually reaching the goal (no time limit) under a deterministic policy."""
    table = transition_table(env)
    P = {k: 0.0 for k in table}
    while True:
        delta = 0.0
        for k in table:
            outs = table[k][policy[k]]
            v = sum(pr * (1.0 if o == "success" else (P[nk] if nk is not None else 0.0)) for pr, _, nk, o in outs)
            delta = max(delta, abs(v - P[k]))
            P[k] = v
        if delta < tol:
            break
    return P


def policy_outcomes(env: MazeEnv, policy, max_steps: int | None = None):
    """Exact finite-horizon outcome probabilities of a fixed (possibly stochastic) policy.

    policy(pos, phase) -> length-5 probability vector (time-independent).
    Returns dict with
      'P'  : P[k][(pos, phase)] = probability of success when k steps remain, following the policy
      'Fail': same for capture
      'Qs' : Qs[k][(pos, phase)] = per-action success probability (take action a now, then follow the policy)
      'Qf' : per-action capture probability
    """
    max_steps = env.max_steps if max_steps is None else max_steps
    table = transition_table(env)
    pi = {k: np.asarray(policy(*k), float) for k in table}
    P = [{k: 0.0 for k in table}]
    F = [{k: 0.0 for k in table}]
    Qs, Qf = [None], [None]
    for k in range(1, max_steps + 1):
        Pk, Fk, Qsk, Qfk = {}, {}, {}, {}
        for s in table:
            qs, qf = np.zeros(N_ACTIONS), np.zeros(N_ACTIONS)
            for a, outs in enumerate(table[s]):
                for pr, _, nk, o in outs:
                    if o == "success":
                        qs[a] += pr
                    elif o == "caught":
                        qf[a] += pr
                    else:
                        qs[a] += pr * P[k - 1][nk]
                        qf[a] += pr * F[k - 1][nk]
            Qsk[s], Qfk[s] = qs, qf
            Pk[s], Fk[s] = float(pi[s] @ qs), float(pi[s] @ qf)
        P.append(Pk); F.append(Fk); Qs.append(Qsk); Qf.append(Qfk)
    return {"P": P, "Fail": F, "Qs": Qs, "Qf": Qf}


def policy_q_values(env: MazeEnv, policy, gamma: float = 0.99, tol: float = 1e-10):
    """Discounted action values Q^pi(s, a) of a fixed policy (no time limit). policy(pos, phase) -> probabilities."""
    table = transition_table(env)
    pi = {k: np.asarray(policy(*k), float) for k in table}
    V = {k: 0.0 for k in table}

    def q(k):
        return np.array([sum(pr * (r + (gamma * V[nk] if nk is not None else 0.0)) for pr, r, nk, _ in outs)
                         for outs in table[k]])

    while True:
        delta = 0.0
        for k in table:
            v = float(pi[k] @ q(k))
            delta = max(delta, abs(v - V[k]))
            V[k] = v
        if delta < tol:
            break
    return {k: q(k) for k in table}

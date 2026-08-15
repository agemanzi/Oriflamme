"""Exact best response + exploitability (2p constant-sum, micro-sized games).

Full game-tree walk: chance in expectation, opponent plays the fixed average
policy, best-responder maximises. NashConv = BR0 + BR1; exploitability is
NashConv / 2. Ground truth for M2 — feasible on 2p_micro only.
"""
from __future__ import annotations

from ..core import engine as E
from ..core.state import CHANCE, State


def best_response_value(s: State, br: int, policy) -> float:
    if E.is_terminal(s):
        return E.returns(s)[br]
    if s.to_act == CHANCE:
        outs = E.chance_outcomes(s)
        v = 0.0
        for a, p in outs:
            c = s.clone()
            E.apply(c, a)
            v += p * best_response_value(c, br, policy)
        return v
    acts = E.legal_actions(s)
    if s.to_act == br:
        best = None
        for a in acts:
            c = s.clone()
            E.apply(c, a)
            u = best_response_value(c, br, policy)
            if best is None or u > best:
                best = u
        return best
    I = E.info_string(s, s.to_act)
    pol = policy(I, acts)
    v = 0.0
    for a in acts:
        if pol[a] <= 0.0:
            continue
        c = s.clone()
        E.apply(c, a)
        v += pol[a] * best_response_value(c, br, policy)
    return v


def exploitability(cfg, policy) -> tuple[float, float, float]:
    """Returns (br0, br1, exploitability). policy(I, acts) -> {a: prob}."""
    br0 = best_response_value(E.new_game(cfg), 0, policy)
    br1 = best_response_value(E.new_game(cfg), 1, policy)
    return br0, br1, (br0 + br1) / 2.0

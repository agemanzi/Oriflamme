"""Agent interface + baselines.

RandomAgent is information-honest. GreedyAgent PEEKS at the full state (a
deliberately cheating floor baseline — a stronger sanity bar than random).
"""
from __future__ import annotations

import random

from ..core import engine as E
from ..core.state import State


class Agent:
    def act(self, s: State, rng: random.Random) -> int:
        raise NotImplementedError


class RandomAgent(Agent):
    def act(self, s: State, rng: random.Random) -> int:
        return rng.choice(E.legal_actions(s))


class GreedyAgent(Agent):
    """One-ply lookahead on the TRUE state: apply each legal action, auto-play
    nothing further, score the immediate position. Cheats (sees hidden cards
    implicitly through the engine's deterministic advance) — documented floor."""

    def act(self, s: State, rng: random.Random) -> int:
        p = s.to_act
        acts = E.legal_actions(s)
        best, best_v = [], None
        for a in acts:
            c = s.clone()
            E.apply(c, a)
            v = self._value(c, p)
            if best_v is None or v > best_v + 1e-9:
                best, best_v = [a], v
            elif abs(v - best_v) <= 1e-9:
                best.append(a)
        return rng.choice(best)

    @staticmethod
    def _value(s: State, p: int) -> float:
        others = [s.influence[q] for q in range(s.cfg.n_players) if q != p]
        v = s.influence[p] - max(others)
        v += 0.25 * s.queue_cards(p)  # board presence + tiebreak
        v += 0.15 * sum(
            sl.top.tokens for sl in s.queue if sl.owner == p and not sl.top.face_up
        )
        return v

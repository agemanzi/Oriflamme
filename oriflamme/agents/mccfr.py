"""External-sampling MCCFR (2-player constant-sum) on the scalar engine.

Tabular; infosets keyed by engine.info_string (perfect recall by construction).
"""
from __future__ import annotations

import pickle
import random
from collections import defaultdict

from ..core import engine as E
from ..core.state import CHANCE, State


class MCCFR:
    def __init__(self, cfg, seed: int = 0):
        assert cfg.n_players == 2, "external-sampling MCCFR here is 2p only"
        self.cfg = cfg
        self.rng = random.Random(seed)
        self.regret: dict[str, dict[int, float]] = defaultdict(dict)
        self.strat_sum: dict[str, dict[int, float]] = defaultdict(dict)
        self.iterations = 0

    # -- strategy ---------------------------------------------------------
    def _sigma(self, I: str, acts: list[int]) -> dict[int, float]:
        r = self.regret[I]
        pos = {a: max(r.get(a, 0.0), 0.0) for a in acts}
        tot = sum(pos.values())
        if tot <= 0:
            u = 1.0 / len(acts)
            return {a: u for a in acts}
        return {a: v / tot for a, v in pos.items()}

    def avg_policy(self, I: str, acts: list[int]) -> dict[int, float]:
        ss = self.strat_sum.get(I)
        if not ss:
            u = 1.0 / len(acts)
            return {a: u for a in acts}
        tot = sum(ss.get(a, 0.0) for a in acts)
        if tot <= 0:
            u = 1.0 / len(acts)
            return {a: u for a in acts}
        return {a: ss.get(a, 0.0) / tot for a in acts}

    # -- training ---------------------------------------------------------
    def run(self, iterations: int) -> None:
        for _ in range(iterations):
            for i in (0, 1):
                self._traverse(E.new_game(self.cfg), i)
            self.iterations += 1

    def _traverse(self, s: State, i: int) -> float:
        while True:  # iterative skip of chance + terminal checks
            if E.is_terminal(s):
                return E.returns(s)[i]
            if s.to_act == CHANCE:
                outs = E.chance_outcomes(s)
                E.apply(s, self.rng.choice(outs)[0])
                continue
            break
        p = s.to_act
        acts = E.legal_actions(s)
        I = E.info_string(s, p)
        sigma = self._sigma(I, acts)
        if p == i:  # traverser: explore all actions
            utils = {}
            v = 0.0
            for a in acts:
                c = s.clone()
                E.apply(c, a)
                utils[a] = self._traverse(c, i)
                v += sigma[a] * utils[a]
            r = self.regret[I]
            for a in acts:
                r[a] = r.get(a, 0.0) + (utils[a] - v)
            return v
        # opponent: sample one action, accumulate average strategy
        ss = self.strat_sum[I]
        for a in acts:
            ss[a] = ss.get(a, 0.0) + sigma[a]
        a = self.rng.choices(acts, weights=[sigma[a] for a in acts])[0]
        E.apply(s, a)
        return self._traverse(s, i)

    # -- persistence ------------------------------------------------------
    def save(self, path: str) -> None:
        with open(path, "wb") as f:
            pickle.dump(
                {"strat_sum": dict(self.strat_sum), "iterations": self.iterations,
                 "variant": self.cfg.name}, f)


class PolicyAgent:
    """Plays the MCCFR average policy (uniform at unseen infosets)."""

    def __init__(self, solver: MCCFR):
        self.solver = solver

    def act(self, s: State, rng: random.Random) -> int:
        acts = E.legal_actions(s)
        pol = self.solver.avg_policy(E.info_string(s, s.to_act), acts)
        return rng.choices(acts, weights=[pol[a] for a in acts])[0]

"""Duplicate-scored head-to-head evaluation (PLAN.md §9).

Chance is root-only, so each match replays the IDENTICAL removal sets with the
agents rotated through every seat — kills most of the variance for free.
"""
from __future__ import annotations

import random

from ..core import engine as E
from ..core.state import CHANCE


def play_game(cfg, seat_agents, rng, forced_chance=None):
    s = E.new_game(cfg)
    ci = 0
    while not E.is_terminal(s):
        if s.to_act == CHANCE:
            if forced_chance is not None:
                a = forced_chance[ci]
                ci += 1
            else:
                a = rng.choice([o for o, _ in E.chance_outcomes(s)])
            E.apply(s, a)
        else:
            E.apply(s, seat_agents[s.to_act].act(s, rng))
    return s


def duplicate_match(cfg, agents, n_games: int, seed: int = 0):
    """agents: list of n agent objects. Returns mean payoff per AGENT (not seat),
    averaged over n_games x n rotations."""
    n = cfg.n_players
    assert len(agents) == n
    rng = random.Random(seed)
    n_outcomes = len(E.chance_outcomes(E.new_game(cfg)))
    totals = [0.0] * n
    for _ in range(n_games):
        chance = [rng.randrange(n_outcomes) for _ in range(n)]  # one per seat
        for r in range(n):
            seat_agents = [agents[(seat - r) % n] for seat in range(n)]
            s = play_game(cfg, seat_agents, rng, forced_chance=chance)
            ret = E.returns(s)
            for seat in range(n):
                totals[(seat - r) % n] += ret[seat]
    games = n_games * n
    return [t / games for t in totals]

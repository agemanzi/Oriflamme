"""Game logs: actions + variant only (PLAN.md §10). Replaying the log through
the engine IS the expansion — and a free consistency check."""
from __future__ import annotations

import json
from pathlib import Path

from ..core import engine as E
from ..core.config import load_variant
from ..core.state import CHANCE


def record(cfg, seat_agents, rng, forced_chance=None):
    """Play one game, returning (final_state, log_dict)."""
    s = E.new_game(cfg)
    acts: list[list[int]] = []
    ci = 0
    while not E.is_terminal(s):
        if s.to_act == CHANCE:
            if forced_chance is not None:
                a = forced_chance[ci]
                ci += 1
            else:
                a = rng.choice([o for o, _ in E.chance_outcomes(s)])
        else:
            a = seat_agents[s.to_act].act(s, rng)
        acts.append([s.to_act, a])
        E.apply(s, a)
    return s, {"variant": cfg.name, "actions": acts,
               "scores": E.scores(s), "returns": E.returns(s)}


def save(log: dict, path: str | Path) -> None:
    Path(path).write_text(json.dumps(log))


def replay(path: str | Path):
    """Yield (state, actor, action) BEFORE each action is applied, then the
    final state as (state, None, None)."""
    log = json.loads(Path(path).read_text())
    cfg = load_variant(log["variant"])
    s = E.new_game(cfg)
    for actor, a in log["actions"]:
        assert actor == s.to_act, "log/engine divergence"
        yield s, actor, a
        E.apply(s, a)
    yield s, None, None

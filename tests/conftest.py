"""Test helper: build mid-resolution states by hand."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from oriflamme.core import engine as E
from oriflamme.core.config import load_variant
from oriflamme.core.state import PH_RESOLVE, QCard, Slot, State


def make_state(variant="3p_full", queue=None, cursor=0, influence=None,
               hands=None, phase=PH_RESOLVE):
    """queue: list of (owner, [(card, face_up, tokens), ...]) with top LAST."""
    cfg = load_variant(variant)
    s = State.new(cfg)
    s.phase = phase
    s.cursor = cursor
    s.setup_done = cfg.n_players
    if influence:
        s.influence = list(influence)
    if hands:
        s.hand = [sorted(h) for h in hands]
    for owner, stack in (queue or []):
        s.queue.append(Slot(owner, [QCard(c, f, t) for (c, f, t) in stack]))
    return s


def drive(s):
    """Enter the resolution loop from a hand-built state."""
    E._resolve_loop(s)
    return s

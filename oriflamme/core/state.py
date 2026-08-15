"""Game state: plain data, no rules logic (that lives in engine.py)."""
from __future__ import annotations

from dataclasses import dataclass, field

from .config import Variant

CHANCE = -1

# Phases
PH_SETUP = 0
PH_PLACE = 1
PH_RESOLVE = 2
PH_DONE = 3


@dataclass
class QCard:
    card: int
    face_up: bool = False
    tokens: int = 0

    def clone(self) -> "QCard":
        return QCard(self.card, self.face_up, self.tokens)


@dataclass
class Slot:
    """One queue position. A position is a STACK, not a card: removing the top
    of a multi-card stack leaves the slot in place (no index shift); only
    emptying a slot shifts indices (PLAN.md §4). All cards in a stack belong to
    the same family, so owner is a slot property."""

    owner: int
    stack: list[QCard]  # top = last

    @property
    def top(self) -> QCard:
        return self.stack[-1]

    def clone(self) -> "Slot":
        return Slot(self.owner, [q.clone() for q in self.stack])


@dataclass
class State:
    cfg: Variant
    phase: int = PH_SETUP
    round: int = 0
    first_player: int = 0
    to_act: int = CHANCE
    setup_done: int = 0          # players whose removal set has been drawn
    place_done: int = 0          # players who placed this round
    cursor: int = 0              # resolution cursor (PLAN.md §4)
    influence: list[int] = field(default_factory=list)
    hand: list[list[int]] = field(default_factory=list)      # sorted card ids
    removed: list[list[int]] = field(default_factory=list)   # private, self-known
    queue: list[Slot] = field(default_factory=list)
    discard: list[list[int]] = field(default_factory=list)   # public, per player
    pending: list[dict] = field(default_factory=list)        # decision frames
    obs: list[list[str]] = field(default_factory=list)       # per-player observed events
    events: list[dict] = field(default_factory=list)         # ground truth (replay only)
    track_events: bool = True

    @classmethod
    def new(cls, cfg: Variant) -> "State":
        n = cfg.n_players
        return cls(
            cfg=cfg,
            influence=[1] * n,  # each player starts with 1 influence
            hand=[[] for _ in range(n)],
            removed=[[] for _ in range(n)],
            discard=[[] for _ in range(n)],
            obs=[[] for _ in range(n)],
        )

    def clone(self, with_events: bool = False) -> "State":
        s = State(
            cfg=self.cfg,
            phase=self.phase,
            round=self.round,
            first_player=self.first_player,
            to_act=self.to_act,
            setup_done=self.setup_done,
            place_done=self.place_done,
            cursor=self.cursor,
            influence=list(self.influence),
            hand=[list(h) for h in self.hand],
            removed=[list(r) for r in self.removed],
            queue=[sl.clone() for sl in self.queue],
            discard=[list(d) for d in self.discard],
            pending=[dict(f) for f in self.pending],
            obs=[list(o) for o in self.obs],
            events=[dict(e) for e in self.events] if with_events else [],
            track_events=with_events and self.track_events,
        )
        # pending frames hold references to the resolving QCard; repoint them
        # at the cloned object (it is always the top of the cursor slot).
        for f in s.pending:
            if "qc" in f:
                f["qc"] = s.queue[s.cursor].top
            if "moved" in f:  # decree: card in transit, lives only in the frame
                f["moved"] = f["moved"].clone()
        return s

    # -- helpers ---------------------------------------------------------
    def queue_cards(self, p: int) -> int:
        return sum(len(sl.stack) for sl in self.queue if sl.owner == p)

    def is_terminal(self) -> bool:
        return self.phase == PH_DONE

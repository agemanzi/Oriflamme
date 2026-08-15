"""Flat action-id space, masked per state (PLAN.md §3).

Chance outcomes (removal-set combination index, 0..C(deck,remove)-1) live in
their own space: the actor context (CHANCE) disambiguates them.
"""
from __future__ import annotations

MAX_CARDS = 10
MAX_SLOTS = 30  # 5 players x 6 rounds

# Placement: card * 32 + pos, pos: 0=FRONT, 1=BACK, 2+j = stack on slot j
POS_FRONT = 0
POS_BACK = 1
POS_STACK_BASE = 2
_POS_SPAN = 2 + MAX_SLOTS  # 32

PLACE_END = MAX_CARDS * _POS_SPAN          # 320
HIDE = PLACE_END                           # 320
REVEAL = PLACE_END + 1                     # 321
TSLOT_BASE = PLACE_END + 2                 # 322..351: target slot j
ARCHER_FIRST = TSLOT_BASE + MAX_SLOTS      # 352
ARCHER_LAST = ARCHER_FIRST + 1             # 353
GAP_BASE = ARCHER_LAST + 1                 # 354..384: decree destination gap k
N_ACTIONS = GAP_BASE + MAX_SLOTS + 1       # 385


def place(card: int, pos: int) -> int:
    return card * _POS_SPAN + pos


def place_decode(a: int) -> tuple[int, int]:
    return divmod(a, _POS_SPAN)


def tslot(j: int) -> int:
    return TSLOT_BASE + j


def tslot_decode(a: int) -> int:
    return a - TSLOT_BASE


def gap(k: int) -> int:
    return GAP_BASE + k


def gap_decode(a: int) -> int:
    return a - GAP_BASE


def action_name(a: int) -> str:
    from .cards import key

    if a < PLACE_END:
        card, pos = place_decode(a)
        p = {POS_FRONT: "FRONT", POS_BACK: "BACK"}.get(pos, f"STACK@{pos - POS_STACK_BASE}")
        return f"place {key(card)} {p}"
    if a == HIDE:
        return "hide (+1 token)"
    if a == REVEAL:
        return "reveal"
    if a < ARCHER_FIRST:
        return f"target slot {tslot_decode(a)}"
    if a == ARCHER_FIRST:
        return "target FIRST"
    if a == ARCHER_LAST:
        return "target LAST"
    return f"move to gap {gap_decode(a)}"

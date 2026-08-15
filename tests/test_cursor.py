"""Cursor spec (PLAN.md §4): the two Royal Decree rulebook cases verbatim,
stack-uncover cascade, and elimination index shifts."""
from oriflamme.core import cards as C
from oriflamme.core import engine as E
from oriflamme.core import actions as A
from oriflamme.core.state import PH_PLACE, PH_RESOLVE

from conftest import make_state, drive


def _hands3():
    return [[C.CONSPIRACY], [C.CONSPIRACY], [C.CONSPIRACY]]


def test_decree_prevents_resolution():
    # [A, RD, B], cursor=1: move B to front -> B never resolves this round.
    s = make_state(queue=[
        (0, [(C.LORD, True, 0)]),
        (1, [(C.ROYAL_DECREE, False, 0)]),
        (2, [(C.HEIR, False, 0)]),
    ], cursor=1, influence=[0, 0, 0], hands=_hands3())
    drive(s)
    E.apply(s, A.REVEAL)                    # decree
    assert s.pending[-1]["mode"] == "move_src" and s.pending[-1]["targets"] == [0, 2]
    E.apply(s, A.tslot(2))                  # pick B
    E.apply(s, A.gap(0))                    # to the front
    # Round ended: B (HEIR) still face down, unresolved, no heir payout.
    assert s.phase == PH_PLACE and s.round == 1
    assert [sl.top.card for sl in s.queue] == [C.HEIR, C.LORD]
    assert not s.queue[0].top.face_up and s.queue[0].top.tokens == 0
    assert s.influence == [0, 0, 0]
    assert s.discard[1] == [C.ROYAL_DECREE]


def test_decree_double_resolution():
    # [A, RD, B] with A already resolved: move A behind RD -> B resolves,
    # then A resolves again.
    s = make_state(queue=[
        (0, [(C.LORD, True, 0)]),
        (1, [(C.ROYAL_DECREE, False, 0)]),
        (2, [(C.LORD, True, 0)]),
    ], cursor=1, influence=[0, 0, 0], hands=_hands3())
    drive(s)
    E.apply(s, A.REVEAL)
    E.apply(s, A.tslot(0))                  # pick A (p0's Lord)
    assert s.cursor == 0                    # removed slot before cursor
    E.apply(s, A.gap(2))                    # behind the decree
    # Decree discarded, then B (+1, no own-family adj) and A (+1) resolved.
    assert s.phase == PH_PLACE and s.round == 1
    assert s.influence == [1, 0, 1]
    assert [sl.top.card for sl in s.queue] == [C.LORD, C.LORD]


def test_uncover_cascade_assassination_on_spy():
    # Rulebook: Assassination on top of face-up Spy; after the discard the Spy
    # immediately becomes active again.
    s = make_state(queue=[
        (0, [(C.SPY, True, 0), (C.ASSASSINATION, False, 0)]),
        (1, [(C.HEIR, False, 0), (C.LORD, True, 0)]),
    ], cursor=0, influence=[0, 5, 0], hands=_hands3())
    drive(s)
    E.apply(s, A.REVEAL)                    # assassination
    E.apply(s, A.tslot(1))                  # eliminate p1's Lord (top of stack)
    # Cascade: assassination discarded -> Spy exposed at cursor -> steals.
    assert s.pending[-1]["mode"] == "steal"
    E.apply(s, A.tslot(1))
    assert s.influence[0] == 2              # +1 eliminate, +1 steal
    assert s.influence[1] == 4
    # p1's slot survived (stack), exposed HEIR gets its turn this round.
    assert s.pending[-1]["k"] == "hr" and s.to_act == 1 and s.cursor == 1


def test_eliminate_before_cursor_shifts_left():
    s = make_state(queue=[
        (1, [(C.HEIR, False, 0)]),
        (0, [(C.SOLDIER, True, 0)]),
        (1, [(C.SPY, False, 0)]),
    ], cursor=1, influence=[0, 0, 0], hands=_hands3())
    drive(s)                                # soldier must eliminate
    E.apply(s, A.tslot(0))                  # target before the cursor
    assert len(s.queue) == 2 and s.cursor == 1
    assert s.pending[-1]["k"] == "hr" and s.to_act == 1  # SPY's turn


def test_placement_front_back_only_and_stack_own():
    s = make_state(variant="3p_full", phase=PH_PLACE,
                   queue=[(0, [(C.LORD, False, 2)])],
                   hands=[[C.SPY, C.HEIR], [C.SOLDIER], [C.ARCHER]])
    s.to_act = 0
    acts = E.legal_actions(s)
    # own slot 0 stackable; front/back; two cards in hand
    assert set(acts) == {A.place(c, p) for c in (C.SPY, C.HEIR)
                         for p in (A.POS_FRONT, A.POS_BACK, A.POS_STACK_BASE + 0)}
    E.apply(s, A.place(C.SPY, A.POS_STACK_BASE + 0))
    assert len(s.queue) == 1 and len(s.queue[0].stack) == 2
    assert s.queue[0].top.card == C.SPY and not s.queue[0].top.face_up
    assert s.queue[0].stack[0].tokens == 2  # covered card keeps its tokens
    s.to_act = 1
    assert all(a in {A.place(C.SOLDIER, A.POS_FRONT), A.place(C.SOLDIER, A.POS_BACK)}
               for a in E.legal_actions(s))  # cannot stack on opponent

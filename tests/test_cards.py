"""Per-card ability semantics, including the Ambush trap and name-vs-ability."""
from oriflamme.core import actions as A
from oriflamme.core import cards as C
from oriflamme.core import engine as E

from conftest import make_state, drive

H = [[C.CONSPIRACY], [C.CONSPIRACY], [C.CONSPIRACY]]


def test_ambush_trap_opponent_soldier():
    # Rulebook ex. 1: Soldier's owner gains 1, Ambush owner 4, Soldier discarded.
    s = make_state(queue=[
        (0, [(C.SOLDIER, True, 0)]),
        (1, [(C.AMBUSH, False, 3)]),
    ], cursor=0, influence=[1, 1, 0], hands=H)
    drive(s)
    E.apply(s, A.tslot(1))
    assert s.influence == [2, 5, 0]         # +1 elim / +4 trap (bait tokens lost)
    assert not s.queue                      # both cards gone
    assert s.discard[0] == [C.SOLDIER] and s.discard[1] == [C.AMBUSH]
    assert s.round == 1                     # round ended cleanly


def test_ambush_own_family_no_trap():
    # Rulebook ex. 2: your own Archer eliminates your Ambush; Archer remains.
    s = make_state(queue=[
        (0, [(C.ARCHER, True, 0)]),
        (1, [(C.HEIR, False, 0)]),
        (0, [(C.AMBUSH, False, 2)]),
    ], cursor=0, influence=[1, 1, 0], hands=H)
    drive(s)
    E.apply(s, A.ARCHER_LAST)
    assert s.influence[0] == 2 and s.discard[0] == [C.AMBUSH]
    assert s.queue[0].top.card == C.ARCHER  # still there
    assert s.pending[-1]["k"] == "hr" and s.to_act == 1


def test_ambush_voluntary_reveal_consolation_only():
    s = make_state(queue=[(0, [(C.AMBUSH, False, 3)])], cursor=0,
                   influence=[0, 0, 0], hands=H)
    drive(s)
    E.apply(s, A.REVEAL)
    assert s.influence[0] == 1              # bait tokens lost, +1 only
    assert s.discard[0] == [C.AMBUSH]


def test_conspiracy_doubles():
    s = make_state(queue=[(0, [(C.CONSPIRACY, False, 3)])], cursor=0,
                   influence=[1, 0, 0], hands=H)
    drive(s)
    E.apply(s, A.REVEAL)
    assert s.influence[0] == 7              # 1 + 2*3


def test_heir_blocked_by_revealed_namesake_but_not_covered():
    # p1's revealed HEIR blocks p0's -> no gain.
    s = make_state(queue=[
        (1, [(C.HEIR, True, 0)]),
        (0, [(C.HEIR, False, 0)]),
    ], cursor=1, influence=[0, 0, 0], hands=H)
    drive(s)
    E.apply(s, A.REVEAL)
    assert s.influence[0] == 0
    # Covered namesake does NOT block (only revealed & uncovered count).
    s = make_state(queue=[
        (1, [(C.HEIR, True, 0), (C.SOLDIER, False, 0)]),  # heir covered
        (0, [(C.HEIR, False, 0)]),
    ], cursor=1, influence=[0, 0, 0], hands=H)
    drive(s)
    E.apply(s, A.REVEAL)
    assert s.influence[0] == 2


def test_shapeshifter_keeps_own_name_copying_heir():
    # Copying Heir pays out even with a revealed HEIR adjacent: the check is
    # against other SHAPESHIFTERs (name), not Heirs (ability).
    s = make_state(queue=[
        (1, [(C.HEIR, True, 0)]),
        (0, [(C.SHAPESHIFTER, False, 0)]),
    ], cursor=1, influence=[0, 0, 0], hands=H)
    drive(s)
    E.apply(s, A.REVEAL)
    assert s.pending[-1]["mode"] == "copy" and s.pending[-1]["targets"] == [0]
    E.apply(s, A.tslot(0))
    assert s.influence[0] == 2


def test_shapeshifter_copies_soldier_relative_to_self():
    s = make_state(queue=[
        (1, [(C.SOLDIER, True, 0)]),
        (0, [(C.SHAPESHIFTER, True, 0)]),
        (1, [(C.SPY, False, 0)]),
    ], cursor=1, influence=[0, 0, 0], hands=H)
    drive(s)                                # mandatory copy, targets: [0]
    E.apply(s, A.tslot(0))                  # copy the Soldier
    assert s.pending[-1]["mode"] == "elim" and s.pending[-1]["targets"] == [0, 2]
    E.apply(s, A.tslot(2))                  # eliminate p1's face-down SPY
    assert s.influence[0] == 1 and s.discard[1] == [C.SPY]


def test_lord_counts_adjacent_family():
    s = make_state(queue=[
        (0, [(C.SPY, False, 0)]),
        (0, [(C.LORD, True, 0)]),
        (1, [(C.HEIR, False, 0)]),
    ], cursor=1, influence=[0, 0, 0], hands=H)
    drive(s)
    assert s.influence[0] == 2              # 1 + left own, right is enemy


def test_spy_steal_floors_at_zero():
    s = make_state(queue=[
        (0, [(C.SPY, True, 0)]),
        (1, [(C.HEIR, False, 0)]),
    ], cursor=0, influence=[3, 0, 0], hands=H)
    drive(s)
    E.apply(s, A.tslot(1))                  # victim has 0 influence
    assert s.influence == [3, 0, 0]


def test_archer_alone_first_only_and_self_elimination():
    s = make_state(queue=[(0, [(C.ARCHER, True, 0)])], cursor=0,
                   influence=[1, 0, 0], hands=H)
    drive(s)
    assert E.legal_actions(s) == [A.ARCHER_FIRST]
    E.apply(s, A.ARCHER_FIRST)              # forced suicide
    assert s.influence[0] == 2 and s.discard[0] == [C.ARCHER] and not s.queue


def test_decree_no_source_noop_still_discarded():
    s = make_state(queue=[(0, [(C.ROYAL_DECREE, False, 2)])], cursor=0,
                   influence=[0, 0, 0], hands=H)
    drive(s)
    E.apply(s, A.REVEAL)
    assert s.influence[0] == 2              # reveal collects the tokens
    assert s.discard[0] == [C.ROYAL_DECREE] and not s.queue


def test_soldier_forced_to_hit_own_family():
    s = make_state(queue=[
        (0, [(C.SOLDIER, True, 0)]),
        (0, [(C.HEIR, False, 0)]),
    ], cursor=0, influence=[1, 0, 0], hands=H)
    drive(s)
    assert s.pending[-1]["targets"] == [1]  # only own card adjacent: forced
    E.apply(s, A.tslot(1))
    assert s.influence[0] == 2 and s.discard[0] == [C.HEIR]
